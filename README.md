# arrow-arith

Vectorized Apache Arrow arithmetic, bitwise, decimal, three-valued Kleene boolean, and aggregate (`sum`, `min`, `max`, `mean`) compute kernels for Crystal.

## Features

- **Primitive Arithmetic Kernels:** Auto-vectorized array-array and array-scalar operations (`add`, `add_checked`, `add_scalar`, `sub`, `sub_checked`, `sub_scalar`, `sub_scalar_left`, `mul`, `mul_checked`, `mul_scalar`, `neg`, `neg_checked`, `div`, `div_scalar`, `div_scalar_left`, `rem`, `mod`, `rem_scalar`) with `Arrow::ArithmeticError` on checked overflow or integer division by zero.
- **Bitwise Integer Kernels:** Element-wise `bit_and`, `bit_or`, `bit_xor`, `shl`, and `shr` across signed and unsigned integer arrays.
- **Decimal Arithmetic Kernels:** Precision- and scale-checked `add`, `sub`, `neg`, `mul`, and `div` over decimals of 32 to 256 bits, with [documented result types](#decimal-results). An `Int32Array` or `Int64Array` of decimal type is calculated as the decimal it is, not as an integer; the same holds for the types of dates and times.
- **Runtime-Typed Arithmetic (`Kernels.arithmetic`):** `+ - * / %` on any two columns, including `Float16`, decimals of any width with each other, with integers and with floats (as `Float64`), and [dates, times, timestamps and durations](#date-and-time-results); `Kernels.arithmetic_result_type` tells the result type in advance. Constant, dictionary, and run-end encoded columns count as columns of their values.
- **SQL Three-Valued Kleene Boolean Kernels:** Branchless 64-bit word-wise `and_kleene`, `or_kleene`, and `not_bool` over `Arrow::BooleanArray` (e.g., `false AND null => false`, `true OR null => true`).
- **Vectorized Aggregate Reductions:** Selection-vector-aware `sum`, `min`, and `max` over numbers and decimals with SQL NULL-skipping semantics. `sum` returns `Int64` for signed integers, `UInt64` for unsigned ones and `Float64` for floats (pairwise summation), so narrow columns do not overflow; a total beyond 64 bits (38 digits for decimals) raises `Arrow::ArithmeticError`.
- **Runtime-Typed Aggregates (`Kernels.aggregate`):** `Sum`, `Min`, `Max` and `Mean` of a column of any type, encoded ones included, as a column of one row with the right type.

## Installation

Add this to your application's `shard.yml`:

```yaml
dependencies:
  arrow-arith:
    github: arrow-cr/arrow-arith
    version: ~> 1.0.0
```

## Quick Example

```crystal
require "arrow-arith"

pool = Arrow::MemoryPool.new
a = Arrow::Int64Array.from_values([10_i64, 20_i64, 30_i64], pool: pool)
b = Arrow::Int64Array.from_nullable([1_i64, nil, 3_i64], pool: pool)

summed = Arrow::Kernels.add_checked(a, b, pool: pool)
puts summed.to_a                # => [11_i64, nil, 33_i64]
puts Arrow::Kernels.sum(summed) # => 44_i64

# SQL three-valued Kleene logic
x = Arrow::BooleanArray.from_nullable([false, true, nil], pool: pool)
y = Arrow::BooleanArray.from_nullable([nil, nil, true], pool: pool)
anded = Arrow::Kernels.and_kleene(x, y, pool: pool)
puts anded.to_a # => [false, nil, nil]

anded.release
y.release
x.release
summed.release
b.release
a.release
pool.trim_cache
```

## Date and Time Results

| Operation | Result |
| --- | --- |
| `Timestamp - Timestamp`, `Timestamp - Date`, `Date - Timestamp` | `Duration` in the finer unit |
| `Date - Date` | `Duration(Second)`, or `Duration(Millisecond)` with a `Date64` |
| `Timestamp ± Duration`, `Duration + Timestamp` | `Timestamp` in the finer unit, keeping the time zone |
| `Date ± Duration`, `Duration + Date` | `Timestamp`, at least in seconds (milliseconds for `Date64`) |
| `Time - Time` | `Duration` in the finer unit |
| `Time ± Duration`, `Duration + Time` | `Time` in the finer unit; a result outside the day raises |
| `Duration ± Duration`, `Duration % Duration` | `Duration` in the finer unit |
| `Duration * Integer`, `Integer * Duration`, `Duration / Integer` | `Duration` |
| `Duration / Duration` | `Float64` |

Units are converted exactly; a conversion or result beyond 64 bits raises `Arrow::ArithmeticError`. Anything else, such as `Timestamp + Timestamp` or mixing timestamps with and without a time zone, raises `Arrow::TypeError`.

## Decimal Results

The result is a `Decimal128` of at most 38 digits, or a `Decimal256` of at most 76 if an operand is one; read 76 for 38 below then. Integers count as decimals of scale 0. For operands with precisions and scales `(p1, s1)` and `(p2, s2)`:

| Operation | Scale | Precision | Beyond 38 digits |
| --- | --- | --- | --- |
| `add`, `sub` | `max(s1, s2)` | `max(p1 - s1, p2 - s2) + scale + 1` | capped; a result that does not fit raises |
| `mul` | `s1 + s2` | `p1 + p2` | capped; a scale above 38 is then reduced, to no less than 6, and products are rounded half away from zero |
| `div(a, b, Kernels.decimal_div_type(...))`, `arithmetic(Div)` | `max(4, s1 + p2 - s2 + 1)` | `p1 - s1 + s2 + scale` | capped; the scale is reduced, to no less than 6 |
| `div(a, b)` | `s1` | `max(p1, p2)` | a result that does not fit raises |

`add`, `sub`, `mul`, `neg` and `div(a, b)` of two arrays of the same class keep that class: `add` of two `Decimal32` columns is a `Decimal32`, and raises if a sum needs more digits than it has. `arithmetic` widens instead.

Quotients are truncated toward zero unless `DecimalRounding::HalfAwayFromZero` is passed. `mul` and `div` also take the result type explicitly, a decimal of any storage width, and return a `ColumnArray` of it. `sum` of a decimal column is the unscaled total, at the scale of the column.

## Testing

```bash
crystal tool format --check src spec
crystal spec
crystal spec -Dexecution_context
crystal spec --release -Darrow_gc_stress # finds buffers used after they were garbage-collected
```

## License

MIT
