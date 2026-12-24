# arrow-arith

Vectorized Apache Arrow arithmetic, bitwise, `Decimal128`, three-valued Kleene boolean, and aggregate (`sum`, `min`, `max`) compute kernels for Crystal.

## Features

- **Primitive Arithmetic Kernels:** Auto-vectorized array-array and array-scalar operations (`add`, `add_checked`, `add_scalar`, `sub`, `sub_checked`, `sub_scalar`, `sub_scalar_left`, `mul`, `mul_checked`, `mul_scalar`, `neg`, `neg_checked`, `div`, `div_scalar`, `div_scalar_left`, `rem`, `mod`, `rem_scalar`) with `Arrow::ArithmeticError` on checked overflow or integer division by zero.
- **Bitwise Integer Kernels:** Element-wise `bit_and`, `bit_or`, `bit_xor`, `shl`, and `shr` across signed and unsigned integer arrays.
- **Decimal128 Arithmetic Kernels:** Precision- and scale-checked `add`, `sub`, `neg`, `mul`, and `div` over `Arrow::Decimal128Array`.
- **SQL Three-Valued Kleene Boolean Kernels:** Branchless 64-bit word-wise `and_kleene`, `or_kleene`, and `not_bool` over `Arrow::BooleanArray` (e.g., `false AND null => false`, `true OR null => true`).
- **Vectorized Aggregate Reductions:** Selection-vector-aware `sum`, `min`, and `max` with widened overflow-checked integer accumulation and SQL NULL-skipping semantics.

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

## Testing

```bash
crystal tool format --check src spec
crystal spec
crystal spec -Dexecution_context
```

## License

MIT
