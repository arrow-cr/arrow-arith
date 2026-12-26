require "arrow-array"

module Arrow
  {% unless flag?(:msvc) %}
    @[Link("m")]
  {% end %}
  private lib ArrowLibM
    fun fmod(x : Float64, y : Float64) : Float64
    fun fmodf(x : Float32, y : Float32) : Float32
  end

  # Vectorized arithmetic, bitwise, decimal, three-valued Kleene boolean, and
  # aggregate (`sum`, `min`, `max`) compute kernels over Arrow arrays.
  #
  # The typed kernels (`add(left : PrimitiveArray(T), right : PrimitiveArray(T))` ...)
  # return the physical type of their operands and follow their logical type:
  #
  # - Decimals (`Decimal32`, `Decimal64` and `Decimal256` arrive as `Int32Array`,
  #   `Int64Array` and `Int256Array`) are aligned by scale. The result has the scale
  #   of `.decimal_add_type` or `.decimal_mul_type`, and as many digits as the storage
  #   allows; a value with more raises. A plain integer operand counts as scale 0.
  # - Timestamps, durations, dates and times give the type of `.arithmetic_result_type`
  #   (for example `Timestamp - Timestamp` gives `Duration`), and differing units are
  #   converted exactly or raise. A plain integer operand counts as ticks (or days) of
  #   the other side.
  # - `Float16` values are computed as `Float32` and rounded once.
  #
  # A result that needs another physical type raises `Arrow::TypeError`; `arithmetic`
  # takes arrays of any type and returns whatever type fits.
  #
  # The scalar of `add_scalar`, `sub_scalar` and `sub_scalar_left` is a raw value of the
  # array's own type (unscaled for decimals, ticks for temporal types). Scaling a decimal
  # or a duration takes a plain integer factor or divisor.
  #
  # ```
  # pool = Arrow::MemoryPool.new
  # a = Arrow::Int64Array.from_values([2_i64, 4_i64, 6_i64], pool: pool)
  # scaled = Arrow::Kernels.mul_scalar(a, 10_i64, pool: pool)
  # Arrow::Kernels.sum(scaled) # => 120_i64
  # scaled.release
  # a.release
  # ```
  module Kernels
    extend self

    # Vectorized element-wise addition of two same-type arrays. Integers wrap around.
    def add(
      left : PrimitiveArray(T),
      right : PrimitiveArray(T),
      pool : MemoryPool = MemoryPool.default,
    ) : PrimitiveArray(T) forall T
      array_arithmetic(ArithmeticOp::Add, left, right, false, pool)
    end

    # Like `#add`, but raises `Arrow::ArithmeticError` on integer overflow in any valid row.
    def add_checked(
      left : PrimitiveArray(T),
      right : PrimitiveArray(T),
      pool : MemoryPool = MemoryPool.default,
    ) : PrimitiveArray(T) forall T
      array_arithmetic(ArithmeticOp::Add, left, right, true, pool)
    end

    # Vectorized array + scalar addition. Integers wrap around.
    def add_scalar(
      left : PrimitiveArray(T),
      scalar : T,
      pool : MemoryPool = MemoryPool.default,
    ) : PrimitiveArray(T) forall T
      scalar_arithmetic(ArithmeticOp::Add, left, scalar, false, pool)
    end

    # Vectorized element-wise subtraction. Integers wrap around.
    def sub(
      left : PrimitiveArray(T),
      right : PrimitiveArray(T),
      pool : MemoryPool = MemoryPool.default,
    ) : PrimitiveArray(T) forall T
      array_arithmetic(ArithmeticOp::Sub, left, right, false, pool)
    end

    # Like `#sub`, but raises `Arrow::ArithmeticError` on integer overflow in any valid row.
    def sub_checked(
      left : PrimitiveArray(T),
      right : PrimitiveArray(T),
      pool : MemoryPool = MemoryPool.default,
    ) : PrimitiveArray(T) forall T
      array_arithmetic(ArithmeticOp::Sub, left, right, true, pool)
    end

    # Vectorized array - scalar subtraction. Integers wrap around.
    def sub_scalar(
      left : PrimitiveArray(T),
      scalar : T,
      pool : MemoryPool = MemoryPool.default,
    ) : PrimitiveArray(T) forall T
      scalar_arithmetic(ArithmeticOp::Sub, left, scalar, false, pool)
    end

    # Vectorized scalar - array subtraction. Integers wrap around.
    def sub_scalar_left(
      scalar : T,
      right : PrimitiveArray(T),
      pool : MemoryPool = MemoryPool.default,
    ) : PrimitiveArray(T) forall T
      scalar_arithmetic(ArithmeticOp::Sub, right, scalar, true, pool)
    end

    # Vectorized element-wise multiplication. Integers wrap around.
    def mul(
      left : PrimitiveArray(T),
      right : PrimitiveArray(T),
      pool : MemoryPool = MemoryPool.default,
    ) : PrimitiveArray(T) forall T
      array_arithmetic(ArithmeticOp::Mul, left, right, false, pool)
    end

    # Like `#mul`, but raises `Arrow::ArithmeticError` on integer overflow in any valid row.
    def mul_checked(
      left : PrimitiveArray(T),
      right : PrimitiveArray(T),
      pool : MemoryPool = MemoryPool.default,
    ) : PrimitiveArray(T) forall T
      array_arithmetic(ArithmeticOp::Mul, left, right, true, pool)
    end

    # Vectorized array * scalar multiplication. Integers wrap around.
    def mul_scalar(
      left : PrimitiveArray(T),
      scalar : T,
      pool : MemoryPool = MemoryPool.default,
    ) : PrimitiveArray(T) forall T
      scalar_arithmetic(ArithmeticOp::Mul, left, scalar, false, pool)
    end

    # Vectorized element-wise division.
    # For integer types, raises `Arrow::ArithmeticError` if any valid row
    # divides by zero (or overflows `MIN / -1`). Null rows with zero divisors are skipped.
    # Decimal quotients keep the scale of `left` and are truncated toward zero.
    def div(
      left : PrimitiveArray(T),
      right : PrimitiveArray(T),
      pool : MemoryPool = MemoryPool.default,
    ) : PrimitiveArray(T) forall T
      array_arithmetic(ArithmeticOp::Div, left, right, false, pool)
    end

    # Vectorized array / scalar division, raising like `#div`.
    def div_scalar(
      left : PrimitiveArray(T),
      scalar : T,
      pool : MemoryPool = MemoryPool.default,
    ) : PrimitiveArray(T) forall T
      scalar_arithmetic(ArithmeticOp::Div, left, scalar, false, pool)
    end

    # Vectorized scalar / array division, raising like `#div`.
    def div_scalar_left(
      scalar : T,
      right : PrimitiveArray(T),
      pool : MemoryPool = MemoryPool.default,
    ) : PrimitiveArray(T) forall T
      scalar_arithmetic(ArithmeticOp::Div, right, scalar, true, pool)
    end

    # Vectorized element-wise truncated remainder (`a % b`, matching SQL/Arrow-RS `rem`).
    # For floating-point types, uses IEEE-754 `fmod`/`fmodf` (produces `NaN` on `0.0`
    # without raising, and never crashes on NULL rows containing `0.0`).
    def rem(
      left : PrimitiveArray(T),
      right : PrimitiveArray(T),
      pool : MemoryPool = MemoryPool.default,
    ) : PrimitiveArray(T) forall T
      array_arithmetic(ArithmeticOp::Rem, left, right, false, pool)
    end

    # Alias for `rem` (SQL `MOD`).
    def mod(
      left : PrimitiveArray(T),
      right : PrimitiveArray(T),
      pool : MemoryPool = MemoryPool.default,
    ) : PrimitiveArray(T) forall T
      rem(left, right, pool)
    end

    # Vectorized array % scalar remainder.
    def rem_scalar(
      left : PrimitiveArray(T),
      scalar : T,
      pool : MemoryPool = MemoryPool.default,
    ) : PrimitiveArray(T) forall T
      scalar_arithmetic(ArithmeticOp::Rem, left, scalar, false, pool)
    end

    # Vectorized unary negation (`-x`) of numbers, decimals and durations. Integers wrap around.
    def neg(
      input : PrimitiveArray(T),
      pool : MemoryPool = MemoryPool.default,
    ) : PrimitiveArray(T) forall T
      negate(input, false, pool)
    end

    # Like `#neg`, but raises `Arrow::ArithmeticError` on `T::MIN` in any valid row.
    def neg_checked(
      input : PrimitiveArray(T),
      pool : MemoryPool = MemoryPool.default,
    ) : PrimitiveArray(T) forall T
      negate(input, true, pool)
    end

    private def negate(input : PrimitiveArray(T), checked : Bool, pool : MemoryPool) : PrimitiveArray(T) forall T
      type = input.data_type
      if type.temporal? && !type.kind.duration?
        raise TypeError.new("Unary negation is not defined for #{type}")
      end
      {% if T == UInt8 || T == UInt16 || T == UInt32 || T == UInt64 %}
        raise TypeError.new("Unary negation not supported for unsigned type #{T}")
      {% else %}
        validity = input.validity.try(&.retain)
        primitive_result(T, type, input.length, validity, pool) do |target|
          source = input.values_ptr
          len = input.length
          {% if T == Float16 || T == Float32 || T == Float64 %}
            i = 0
            while i < len
              target[i] = -source[i]
              i &+= 1
            end
          {% else %}
            # Decimals are always checked: their width is no reason to wrap.
            checked ||= type.decimal?
            zero = T.zero
            least = T::MIN
            found = false
            i = 0
            while i < len
              value = source[i]
              found |= value == least
              target[i] = zero &- value
              i &+= 1
            end
            if checked && found
              row = (0...len).find { |j| source[j] == least && (validity.nil? || validity.valid?(j)) }
              raise ArithmeticError.new("Arithmetic overflow in neg_checked at row #{row}") if row
            end
          {% end %}
        end
      {% end %}
    ensure
      Arrow.keep_alive(input)
    end

    # The typed kernel behind every array-array operator.
    private def array_arithmetic(
      op : ArithmeticOp, left : PrimitiveArray(T), right : PrimitiveArray(T), checked : Bool, pool : MemoryPool,
    ) : PrimitiveArray(T) forall T
      check_same_length!(left, right)
      {% if T == Float16 %}
        on_float32(left, right, pool) { |l, r| plain_arithmetic(op, l, r, false, pool) }
      {% elsif T == Int256 %}
        decimal_arithmetic(op, left, right, pool).as(PrimitiveArray(T))
      {% else %}
        {% if T == Int32 || T == Int64 %}
          if left.data_type.decimal? || right.data_type.decimal?
            return decimal_arithmetic(op, left, right, pool).as(PrimitiveArray(T))
          end
          if left.data_type.temporal? || right.data_type.temporal?
            return on_ticks(op, left, right, pool) { |l, r| plain_arithmetic(op, l, r, checked, pool) }
          end
        {% end %}
        plain_arithmetic(op, left, right, checked, pool)
      {% end %}
    end

    # Arithmetic on the values alone, without regard to the logical type.
    private def plain_arithmetic(
      op : ArithmeticOp, left : PrimitiveArray(T), right : PrimitiveArray(T), checked : Bool, pool : MemoryPool,
    ) : PrimitiveArray(T) forall T
      len = left.length
      validity = ValidityBitmap.combine(left.validity, right.validity, pool)
      primitive_result(T, left.data_type, len, validity, pool) do |target|
        l = left.to_slice.to_unsafe
        r = right.to_slice.to_unsafe
        {% if T == Float32 || T == Float64 %}
          case op
          in .add? then each_row(len) { |i| target[i] = l[i] + r[i] }
          in .sub? then each_row(len) { |i| target[i] = l[i] - r[i] }
          in .mul? then each_row(len) { |i| target[i] = l[i] * r[i] }
          in .div? then each_row(len) { |i| target[i] = l[i] / r[i] }
          in .rem? then each_row(len) { |i| target[i] = float_rem(l[i], r[i]) }
          end
        {% else %}
          if checked && !op.div? && !op.rem?
            begin
              case op
              when .add? then each_valid_row(target, len, validity) { |i| l[i] + r[i] }
              when .sub? then each_valid_row(target, len, validity) { |i| l[i] - r[i] }
              else            each_valid_row(target, len, validity) { |i| l[i] * r[i] }
              end
            rescue ex : OverflowError
              raise ArithmeticError.new("Arithmetic overflow in #{op.to_s.downcase}_checked: #{ex.message}")
            end
          else
            # Tight contiguous loops: LLVM auto-vectorizes them to NEON/AVX2.
            case op
            in .add? then each_row(len) { |i| target[i] = l[i] &+ r[i] }
            in .sub? then each_row(len) { |i| target[i] = l[i] &- r[i] }
            in .mul? then each_row(len) { |i| target[i] = l[i] &* r[i] }
            in .div? then integer_div(target, l, r, len, validity)
            in .rem? then each_valid_row(target, len, validity) { |i| integer_rem(l[i], r[i], i) }
            end
          end
        {% end %}
      end
    ensure
      Arrow.keep_alive(left, right)
    end

    # The typed kernel behind every array-scalar operator.
    private def scalar_arithmetic(
      op : ArithmeticOp, array : PrimitiveArray(T), scalar : T, scalar_left : Bool, pool : MemoryPool,
    ) : PrimitiveArray(T) forall T
      {% if T == Float16 %}
        on_float32(array, nil, pool) { |values, _| scalar_arithmetic(op, values, scalar.to_f32, scalar_left, pool) }
      {% elsif T == Int256 %}
        decimal_scalar_arithmetic(op, array, scalar, scalar_left, pool)
      {% else %}
        type = array.data_type
        result = type
        {% if T == Int32 || T == Int64 %}
          return decimal_scalar_arithmetic(op, array, scalar, scalar_left, pool) if type.decimal?
          result = temporal_scalar_type(op, type, scalar_left) if type.temporal?
        {% end %}
        len = array.length
        validity = array.validity.try(&.retain)
        output = primitive_result(T, result, len, validity, pool) do |target|
          source = array.to_slice.to_unsafe
          {% if T == Float32 || T == Float64 %}
            case op
            in .add? then each_row(len) { |i| target[i] = source[i] + scalar }
            in .sub?
              scalar_left ? each_row(len) { |i| target[i] = scalar - source[i] } : each_row(len) { |i| target[i] = source[i] - scalar }
            in .mul? then each_row(len) { |i| target[i] = source[i] * scalar }
            in .div?
              scalar_left ? each_row(len) { |i| target[i] = scalar / source[i] } : each_row(len) { |i| target[i] = source[i] / scalar }
            in .rem? then each_row(len) { |i| target[i] = float_rem(source[i], scalar) }
            end
          {% else %}
            case op
            in .add? then each_row(len) { |i| target[i] = source[i] &+ scalar }
            in .sub?
              scalar_left ? each_row(len) { |i| target[i] = scalar &- source[i] } : each_row(len) { |i| target[i] = source[i] &- scalar }
            in .mul? then each_row(len) { |i| target[i] = source[i] &* scalar }
            in .div?
              if scalar_left
                each_valid_row(target, len, validity) { |i| integer_quotient(scalar, source[i], i) }
              else
                check_scalar_divisor(scalar, len, validity, "Division")
                each_valid_row(target, len, validity) { |i| integer_quotient(source[i], scalar, i) }
              end
            in .rem?
              check_scalar_divisor(scalar, len, validity, "Modulo")
              each_valid_row(target, len, validity) { |i| integer_rem(source[i], scalar, i) }
            end
          {% end %}
        end
        check_time_of_day(output) if result.time?
        output
      {% end %}
    ensure
      Arrow.keep_alive(array)
    end

    # Allocates the values of a result with *validity*, which it takes over, and yields
    # them to be filled. Releases both if that raises.
    private def primitive_result(
      type : T.class, data_type : DataType, length : Int32, validity : ValidityBitmap?, pool : MemoryPool, & : Pointer(T) ->
    ) : PrimitiveArray(T) forall T
      buffer : AlignedBuffer? = nil
      begin
        buffer = AlignedBuffer.allocate(length.to_i64 * sizeof(T), pool: pool, zero: false)
        yield buffer.as_ptr(T)
        PrimitiveArray(T).new(buffer, length, validity, data_type)
      rescue ex
        buffer.try(&.release)
        validity.try(&.release)
        raise ex
      end
    end

    @[AlwaysInline]
    private def each_row(length : Int32, & : Int32 ->) : Nil
      i = 0
      while i < length
        yield i
        i &+= 1
      end
    end

    # Stores what the block returns for every valid row and zero for null ones.
    @[AlwaysInline]
    private def each_valid_row(target : Pointer(T), length : Int32, validity : ValidityBitmap?, & : Int32 -> T) : Nil forall T
      if validity
        each_row(length) { |i| target[i] = validity.valid?(i) ? yield(i) : T.zero }
      else
        each_row(length) { |i| target[i] = yield i }
      end
    end

    @[AlwaysInline]
    private def float_rem(a : Float32, b : Float32) : Float32
      ArrowLibM.fmodf(a, b)
    end

    @[AlwaysInline]
    private def float_rem(a : Float64, b : Float64) : Float64
      ArrowLibM.fmod(a, b)
    end

    # Whether `a / b` overflows: only `MIN / -1` of a signed type does.
    @[AlwaysInline]
    private def quotient_overflow?(a : T, b : T) : Bool forall T
      {% if T == Int8 || T == Int16 || T == Int32 || T == Int64 %}
        a == T::MIN && b == T.new(-1)
      {% else %}
        false
      {% end %}
    end

    @[AlwaysInline]
    private def integer_quotient(a : T, b : T, row : Int32) : T forall T
      raise ArithmeticError.new("Division by zero at row #{row}") if b == 0
      raise ArithmeticError.new("Integer division overflow at row #{row}") if quotient_overflow?(a, b)
      a.unsafe_div(b)
    end

    @[AlwaysInline]
    private def integer_rem(a : T, b : T, row : Int32) : T forall T
      raise ArithmeticError.new("Modulo by zero at row #{row}") if b == 0
      quotient_overflow?(a, b) ? T.zero : a.unsafe_mod(b)
    end

    private def check_scalar_divisor(scalar : T, length : Int32, validity : ValidityBitmap?, what : String) : Nil forall T
      return unless scalar == 0 && length > 0
      raise ArithmeticError.new("#{what} by zero scalar") if validity.nil? || validity.valid_count > 0
    end

    # Divides without branching on bad rows: they divide zero by one and are looked up
    # afterwards, if there was one at all.
    private def integer_div(target : Pointer(T), l : Pointer(T), r : Pointer(T), len : Int32, validity : ValidityBitmap?) : Nil forall T
      bad = false
      if validity
        bits = validity.buffer.data_ptr
        byte_length = validity.buffer.byte_length
        offset = validity.bit_offset.to_i64
        base = 0
        while base < len
          count = Math.min(64, len - base)
          word = ValidityBitmap.read_word_at(bits, byte_length, offset + base)
          if word == 0
            (target + base).clear(count)
          else
            all = word == UInt64::MAX
            bit = 0
            while bit < count
              i = base &+ bit
              valid = all || (word >> bit) & 1_u64 != 0_u64
              wrong = r[i] == T.zero || quotient_overflow?(l[i], r[i])
              bad |= valid && wrong
              divide = valid && !wrong
              target[i] = (divide ? l[i] : T.zero).unsafe_div(divide ? r[i] : T.new(1))
              bit &+= 1
            end
          end
          base &+= count
        end
      else
        each_row(len) do |i|
          wrong = r[i] == T.zero || quotient_overflow?(l[i], r[i])
          bad |= wrong
          target[i] = (wrong ? T.zero : l[i]).unsafe_div(wrong ? T.new(1) : r[i])
        end
      end
      return unless bad
      each_row(len) { |i| integer_quotient(l[i], r[i], i) if validity.nil? || validity.valid?(i) }
    ensure
      Arrow.keep_alive(validity)
    end

    # Runs a `Float32` kernel on `Float16` columns. `Float32` has more than twice the
    # significant bits, so rounding its result again gives the correctly rounded one.
    private def on_float32(
      left : Float16Array, right : Float16Array?, pool : MemoryPool, & : Float32Array, Float32Array -> Float32Array
    ) : Float16Array
      wide_left = widen_float16(left, pool)
      wide_right : Float32Array? = nil
      result : Float32Array? = nil
      begin
        wide_right = widen_float16(right, pool) if right
        result = yield wide_left, wide_right || wide_left
        primitive_result(Float16, DataType.float16, result.length, result.validity.try(&.retain), pool) do |target|
          source = result.values_ptr
          each_row(result.length) { |i| target[i] = Float16.new(source[i]) }
        end
      ensure
        result.try(&.release)
        wide_right.try(&.release)
        wide_left.release
      end
    ensure
      Arrow.keep_alive(result)
    end

    private def widen_float16(array : Float16Array, pool : MemoryPool) : Float32Array
      primitive_result(Float32, DataType.float32, array.length, array.validity.try(&.retain), pool) do |target|
        source = array.values_ptr
        each_row(array.length) { |i| target[i] = source[i].to_f32 }
      end
    ensure
      Arrow.keep_alive(array)
    end

    # ------------------------------------------------------------------
    # Bitwise Integer Kernels
    # ------------------------------------------------------------------

    # Vectorized element-wise bitwise AND (`left & right`) for integer arrays.
    def bit_and(
      left : PrimitiveArray(T),
      right : PrimitiveArray(T),
      pool : MemoryPool = MemoryPool.default,
    ) : PrimitiveArray(T) forall T
      check_bitwise_operands!("AND", left, right)
      {% if T.has_method?(:popcount) %}
        bitwise(left, right, pool) { |a, b| a & b }
      {% else %}
        raise TypeError.new("Bitwise AND not supported for #{T}")
      {% end %}
    end

    # Vectorized element-wise bitwise OR (`left | right`) for integer arrays.
    def bit_or(
      left : PrimitiveArray(T),
      right : PrimitiveArray(T),
      pool : MemoryPool = MemoryPool.default,
    ) : PrimitiveArray(T) forall T
      check_bitwise_operands!("OR", left, right)
      {% if T.has_method?(:popcount) %}
        bitwise(left, right, pool) { |a, b| a | b }
      {% else %}
        raise TypeError.new("Bitwise OR not supported for #{T}")
      {% end %}
    end

    # Vectorized element-wise bitwise XOR (`left ^ right`) for integer arrays.
    def bit_xor(
      left : PrimitiveArray(T),
      right : PrimitiveArray(T),
      pool : MemoryPool = MemoryPool.default,
    ) : PrimitiveArray(T) forall T
      check_bitwise_operands!("XOR", left, right)
      {% if T.has_method?(:popcount) %}
        bitwise(left, right, pool) { |a, b| a ^ b }
      {% else %}
        raise TypeError.new("Bitwise XOR not supported for #{T}")
      {% end %}
    end

    # Vectorized element-wise bitwise left shift (`left << right`) for integer arrays.
    # Raises `Arrow::ArithmeticError` on negative shift counts.
    def shl(
      left : PrimitiveArray(T),
      right : PrimitiveArray(T),
      pool : MemoryPool = MemoryPool.default,
    ) : PrimitiveArray(T) forall T
      check_bitwise_operands!("SHL", left, right)
      {% if T.has_method?(:popcount) %}
        shift(left, right, pool) do |value, count|
          count >= sizeof(T) * 8 ? (T.zero) : value.unsafe_shl(count)
        end
      {% else %}
        raise TypeError.new("Bitwise SHL not supported for #{T}")
      {% end %}
    end

    # Vectorized element-wise bitwise right shift (`left >> right`) for integer arrays
    # (arithmetic shift for signed integers, logical shift for unsigned integers).
    # Raises `Arrow::ArithmeticError` on negative shift counts.
    def shr(
      left : PrimitiveArray(T),
      right : PrimitiveArray(T),
      pool : MemoryPool = MemoryPool.default,
    ) : PrimitiveArray(T) forall T
      check_bitwise_operands!("SHR", left, right)
      {% if T.has_method?(:popcount) %}
        shift(left, right, pool) do |value, count|
          count >= sizeof(T) * 8 ? (value < 0 ? T.zero &- T.new(1) : T.zero) : value.unsafe_shr(count)
        end
      {% else %}
        raise TypeError.new("Bitwise SHR not supported for #{T}")
      {% end %}
    end

    private def bitwise(left : PrimitiveArray(T), right : PrimitiveArray(T), pool : MemoryPool, & : T, T -> T) : PrimitiveArray(T) forall T
      validity = ValidityBitmap.combine(left.validity, right.validity, pool)
      primitive_result(T, left.data_type, left.length, validity, pool) do |target|
        l = left.to_slice.to_unsafe
        r = right.to_slice.to_unsafe
        each_row(left.length) { |i| target[i] = yield l[i], r[i] }
      end
    ensure
      Arrow.keep_alive(left, right)
    end

    private def shift(left : PrimitiveArray(T), right : PrimitiveArray(T), pool : MemoryPool, & : T, T -> T) : PrimitiveArray(T) forall T
      validity = ValidityBitmap.combine(left.validity, right.validity, pool)
      primitive_result(T, left.data_type, left.length, validity, pool) do |target|
        l = left.to_slice.to_unsafe
        r = right.to_slice.to_unsafe
        each_valid_row(target, left.length, validity) do |i|
          raise ArithmeticError.new("Negative shift count #{r[i]} at row #{i}") if r[i] < 0
          yield l[i], r[i]
        end
      end
    ensure
      Arrow.keep_alive(right, left)
    end

    # The bits of a decimal, a timestamp or a float are no integer to work on.
    private def check_bitwise_operands!(name : String, left : ColumnArray, right : ColumnArray) : Nil
      {left, right}.each do |array|
        raise TypeError.new("Bitwise #{name} not supported for #{array.data_type}") unless array.data_type.integer?
      end
      check_same_length!(left, right)
    end

    private def check_same_length!(a : ColumnArray, b : ColumnArray) : Nil
      unless a.length == b.length
        raise ArgumentError.new("Array length mismatch: #{a.length} vs #{b.length}")
      end
    end
  end
end
