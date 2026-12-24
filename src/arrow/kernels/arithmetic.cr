require "arrow-array"

module Arrow
  {% unless flag?(:msvc) %}
    @[Link("m")]
  {% end %}
  private lib ArrowLibM
    fun fmod(x : Float64, y : Float64) : Float64
    fun fmodf(x : Float32, y : Float32) : Float32
  end

  # Vectorized arithmetic, bitwise, `Decimal128`, three-valued Kleene boolean,
  # and aggregate (`sum`, `min`, `max`) compute kernels over Arrow arrays.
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

    # Vectorized element-wise addition of two same-type primitive arrays.
    def add(
      left : PrimitiveArray(T),
      right : PrimitiveArray(T),
      pool : MemoryPool = MemoryPool.default,
    ) : PrimitiveArray(T) forall T
      check_same_length!(left, right)
      len = left.length
      out_buf = AlignedBuffer.allocate(len.to_i64 * sizeof(T).to_i64, pool: pool, zero: false)
      out_valid : ValidityBitmap? = nil
      begin
        out_ptr = out_buf.as_slice(T, len).to_unsafe
        l_ptr = left.to_slice.to_unsafe
        r_ptr = right.to_slice.to_unsafe

        # Tight contiguous loop: LLVM auto-vectorizes to NEON/AVX2.
        i = 0
        while i < len
          {% if T == Float32 || T == Float64 %}
            out_ptr[i] = l_ptr[i] + r_ptr[i]
          {% else %}
            out_ptr[i] = l_ptr[i] &+ r_ptr[i]
          {% end %}
          i += 1
        end

        out_valid = ValidityBitmap.combine(left.validity, right.validity, pool)
        PrimitiveArray(T).new(out_buf, len, out_valid, left.data_type)
      rescue ex
        out_valid.try(&.release)
        out_buf.release
        raise ex
      end
    end

    # Checked element-wise addition for primitive integer arrays.
    # Raises `Arrow::ArithmeticError` on overflow for any valid row.
    def add_checked(
      left : PrimitiveArray(T),
      right : PrimitiveArray(T),
      pool : MemoryPool = MemoryPool.default,
    ) : PrimitiveArray(T) forall T
      check_same_length!(left, right)
      len = left.length
      out_valid = ValidityBitmap.combine(left.validity, right.validity, pool)
      out_buf = begin
        AlignedBuffer.allocate(len.to_i64 * sizeof(T).to_i64, pool: pool, zero: false)
      rescue ex
        out_valid.try(&.release)
        raise ex
      end

      begin
        out_ptr = out_buf.as_slice(T, len).to_unsafe
        l_ptr = left.to_slice.to_unsafe
        r_ptr = right.to_slice.to_unsafe

        if valid = out_valid
          i = 0
          while i < len
            if valid.valid?(i)
              out_ptr[i] = l_ptr[i] + r_ptr[i]
            else
              out_ptr[i] = T.zero
            end
            i += 1
          end
        else
          i = 0
          while i < len
            out_ptr[i] = l_ptr[i] + r_ptr[i]
            i += 1
          end
        end

        PrimitiveArray(T).new(out_buf, len, out_valid, left.data_type)
      rescue ex : OverflowError
        out_buf.release
        out_valid.try(&.release)
        raise ArithmeticError.new("Arithmetic overflow in add_checked: #{ex.message}")
      rescue ex
        out_buf.release
        out_valid.try(&.release)
        raise ex
      end
    end

    # Vectorized array + scalar addition.
    def add_scalar(
      left : PrimitiveArray(T),
      scalar : T,
      pool : MemoryPool = MemoryPool.default,
    ) : PrimitiveArray(T) forall T
      len = left.length
      out_buf = AlignedBuffer.allocate(len.to_i64 * sizeof(T).to_i64, pool: pool, zero: false)
      out_valid : ValidityBitmap? = nil
      begin
        out_ptr = out_buf.as_slice(T, len).to_unsafe
        l_ptr = left.to_slice.to_unsafe

        i = 0
        while i < len
          {% if T == Float32 || T == Float64 %}
            out_ptr[i] = l_ptr[i] + scalar
          {% else %}
            out_ptr[i] = l_ptr[i] &+ scalar
          {% end %}
          i += 1
        end

        out_valid = left.validity.try(&.retain)
        PrimitiveArray(T).new(out_buf, len, out_valid, left.data_type)
      rescue ex
        out_valid.try(&.release)
        out_buf.release
        raise ex
      end
    end

    # Vectorized element-wise subtraction.
    def sub(
      left : PrimitiveArray(T),
      right : PrimitiveArray(T),
      pool : MemoryPool = MemoryPool.default,
    ) : PrimitiveArray(T) forall T
      check_same_length!(left, right)
      len = left.length
      out_buf = AlignedBuffer.allocate(len.to_i64 * sizeof(T).to_i64, pool: pool, zero: false)
      out_valid : ValidityBitmap? = nil
      begin
        out_ptr = out_buf.as_slice(T, len).to_unsafe
        l_ptr = left.to_slice.to_unsafe
        r_ptr = right.to_slice.to_unsafe

        i = 0
        while i < len
          {% if T == Float32 || T == Float64 %}
            out_ptr[i] = l_ptr[i] - r_ptr[i]
          {% else %}
            out_ptr[i] = l_ptr[i] &- r_ptr[i]
          {% end %}
          i += 1
        end

        out_valid = ValidityBitmap.combine(left.validity, right.validity, pool)
        PrimitiveArray(T).new(out_buf, len, out_valid, left.data_type)
      rescue ex
        out_valid.try(&.release)
        out_buf.release
        raise ex
      end
    end

    # Checked element-wise subtraction for primitive integer arrays.
    # Raises `Arrow::ArithmeticError` on overflow/underflow for any valid row.
    def sub_checked(
      left : PrimitiveArray(T),
      right : PrimitiveArray(T),
      pool : MemoryPool = MemoryPool.default,
    ) : PrimitiveArray(T) forall T
      check_same_length!(left, right)
      len = left.length
      out_valid = ValidityBitmap.combine(left.validity, right.validity, pool)
      out_buf = begin
        AlignedBuffer.allocate(len.to_i64 * sizeof(T).to_i64, pool: pool, zero: false)
      rescue ex
        out_valid.try(&.release)
        raise ex
      end

      begin
        out_ptr = out_buf.as_slice(T, len).to_unsafe
        l_ptr = left.to_slice.to_unsafe
        r_ptr = right.to_slice.to_unsafe

        if valid = out_valid
          i = 0
          while i < len
            if valid.valid?(i)
              out_ptr[i] = l_ptr[i] - r_ptr[i]
            else
              out_ptr[i] = T.zero
            end
            i += 1
          end
        else
          i = 0
          while i < len
            out_ptr[i] = l_ptr[i] - r_ptr[i]
            i += 1
          end
        end

        PrimitiveArray(T).new(out_buf, len, out_valid, left.data_type)
      rescue ex : OverflowError
        out_buf.release
        out_valid.try(&.release)
        raise ArithmeticError.new("Arithmetic overflow in sub_checked: #{ex.message}")
      rescue ex
        out_buf.release
        out_valid.try(&.release)
        raise ex
      end
    end

    # Vectorized array - scalar subtraction.
    def sub_scalar(
      left : PrimitiveArray(T),
      scalar : T,
      pool : MemoryPool = MemoryPool.default,
    ) : PrimitiveArray(T) forall T
      len = left.length
      out_buf = AlignedBuffer.allocate(len.to_i64 * sizeof(T).to_i64, pool: pool, zero: false)
      out_valid : ValidityBitmap? = nil
      begin
        out_ptr = out_buf.as_slice(T, len).to_unsafe
        l_ptr = left.to_slice.to_unsafe

        i = 0
        while i < len
          {% if T == Float32 || T == Float64 %}
            out_ptr[i] = l_ptr[i] - scalar
          {% else %}
            out_ptr[i] = l_ptr[i] &- scalar
          {% end %}
          i += 1
        end

        out_valid = left.validity.try(&.retain)
        PrimitiveArray(T).new(out_buf, len, out_valid, left.data_type)
      rescue ex
        out_valid.try(&.release)
        out_buf.release
        raise ex
      end
    end

    # Vectorized scalar - array subtraction.
    def sub_scalar_left(
      scalar : T,
      right : PrimitiveArray(T),
      pool : MemoryPool = MemoryPool.default,
    ) : PrimitiveArray(T) forall T
      len = right.length
      out_buf = AlignedBuffer.allocate(len.to_i64 * sizeof(T).to_i64, pool: pool, zero: false)
      out_valid : ValidityBitmap? = nil
      begin
        out_ptr = out_buf.as_slice(T, len).to_unsafe
        r_ptr = right.to_slice.to_unsafe

        i = 0
        while i < len
          {% if T == Float32 || T == Float64 %}
            out_ptr[i] = scalar - r_ptr[i]
          {% else %}
            out_ptr[i] = scalar &- r_ptr[i]
          {% end %}
          i += 1
        end

        out_valid = right.validity.try(&.retain)
        PrimitiveArray(T).new(out_buf, len, out_valid, right.data_type)
      rescue ex
        out_valid.try(&.release)
        out_buf.release
        raise ex
      end
    end

    # Vectorized element-wise multiplication.
    def mul(
      left : PrimitiveArray(T),
      right : PrimitiveArray(T),
      pool : MemoryPool = MemoryPool.default,
    ) : PrimitiveArray(T) forall T
      check_same_length!(left, right)
      len = left.length
      out_buf = AlignedBuffer.allocate(len.to_i64 * sizeof(T).to_i64, pool: pool, zero: false)
      out_valid : ValidityBitmap? = nil
      begin
        out_ptr = out_buf.as_slice(T, len).to_unsafe
        l_ptr = left.to_slice.to_unsafe
        r_ptr = right.to_slice.to_unsafe

        i = 0
        while i < len
          {% if T == Float32 || T == Float64 %}
            out_ptr[i] = l_ptr[i] * r_ptr[i]
          {% else %}
            out_ptr[i] = l_ptr[i] &* r_ptr[i]
          {% end %}
          i += 1
        end

        out_valid = ValidityBitmap.combine(left.validity, right.validity, pool)
        PrimitiveArray(T).new(out_buf, len, out_valid, left.data_type)
      rescue ex
        out_valid.try(&.release)
        out_buf.release
        raise ex
      end
    end

    # Checked element-wise multiplication for primitive integer arrays.
    # Raises `Arrow::ArithmeticError` on overflow for any valid row.
    def mul_checked(
      left : PrimitiveArray(T),
      right : PrimitiveArray(T),
      pool : MemoryPool = MemoryPool.default,
    ) : PrimitiveArray(T) forall T
      check_same_length!(left, right)
      len = left.length
      out_valid = ValidityBitmap.combine(left.validity, right.validity, pool)
      out_buf = begin
        AlignedBuffer.allocate(len.to_i64 * sizeof(T).to_i64, pool: pool, zero: false)
      rescue ex
        out_valid.try(&.release)
        raise ex
      end

      begin
        out_ptr = out_buf.as_slice(T, len).to_unsafe
        l_ptr = left.to_slice.to_unsafe
        r_ptr = right.to_slice.to_unsafe

        if valid = out_valid
          i = 0
          while i < len
            if valid.valid?(i)
              out_ptr[i] = l_ptr[i] * r_ptr[i]
            else
              out_ptr[i] = T.zero
            end
            i += 1
          end
        else
          i = 0
          while i < len
            out_ptr[i] = l_ptr[i] * r_ptr[i]
            i += 1
          end
        end

        PrimitiveArray(T).new(out_buf, len, out_valid, left.data_type)
      rescue ex : OverflowError
        out_buf.release
        out_valid.try(&.release)
        raise ArithmeticError.new("Arithmetic overflow in mul_checked: #{ex.message}")
      rescue ex
        out_buf.release
        out_valid.try(&.release)
        raise ex
      end
    end

    # Vectorized array * scalar multiplication.
    def mul_scalar(
      left : PrimitiveArray(T),
      scalar : T,
      pool : MemoryPool = MemoryPool.default,
    ) : PrimitiveArray(T) forall T
      len = left.length
      out_buf = AlignedBuffer.allocate(len.to_i64 * sizeof(T).to_i64, pool: pool, zero: false)
      out_valid : ValidityBitmap? = nil
      begin
        out_ptr = out_buf.as_slice(T, len).to_unsafe
        l_ptr = left.to_slice.to_unsafe

        i = 0
        while i < len
          {% if T == Float32 || T == Float64 %}
            out_ptr[i] = l_ptr[i] * scalar
          {% else %}
            out_ptr[i] = l_ptr[i] &* scalar
          {% end %}
          i += 1
        end

        out_valid = left.validity.try(&.retain)
        PrimitiveArray(T).new(out_buf, len, out_valid, left.data_type)
      rescue ex
        out_valid.try(&.release)
        out_buf.release
        raise ex
      end
    end

    # Vectorized unary negation (`-x`).
    def neg(
      input : PrimitiveArray(T),
      pool : MemoryPool = MemoryPool.default,
    ) : PrimitiveArray(T) forall T
      {% if T == UInt8 || T == UInt16 || T == UInt32 || T == UInt64 %}
        raise TypeError.new("Unary negation not supported for unsigned type #{T}")
      {% else %}
        len = input.length
        out_buf = AlignedBuffer.allocate(len.to_i64 * sizeof(T).to_i64, pool: pool, zero: false)
        out_valid : ValidityBitmap? = nil
        begin
          out_ptr = out_buf.as_slice(T, len).to_unsafe
          src_ptr = input.to_slice.to_unsafe

          i = 0
          while i < len
            {% if T == Float32 || T == Float64 %}
              out_ptr[i] = -src_ptr[i]
            {% else %}
              out_ptr[i] = T.zero &- src_ptr[i]
            {% end %}
            i += 1
          end

          out_valid = input.validity.try(&.retain)
          PrimitiveArray(T).new(out_buf, len, out_valid, input.data_type)
        rescue ex
          out_valid.try(&.release)
          out_buf.release
          raise ex
        end
      {% end %}
    end

    # Checked unary negation (`-x`).
    # Raises `Arrow::ArithmeticError` on `T::MIN` for any valid signed integer row.
    def neg_checked(
      input : PrimitiveArray(T),
      pool : MemoryPool = MemoryPool.default,
    ) : PrimitiveArray(T) forall T
      {% if T == UInt8 || T == UInt16 || T == UInt32 || T == UInt64 %}
        raise TypeError.new("Unary negation not supported for unsigned type #{T}")
      {% else %}
        len = input.length
        out_buf = AlignedBuffer.allocate(len.to_i64 * sizeof(T).to_i64, pool: pool, zero: false)
        out_valid : ValidityBitmap? = nil
        begin
          out_ptr = out_buf.as_slice(T, len).to_unsafe
          src_ptr = input.to_slice.to_unsafe
          src_valid = input.validity

          {% if T == Float32 || T == Float64 %}
            i = 0
            while i < len
              out_ptr[i] = -src_ptr[i]
              i += 1
            end
          {% else %}
            if src_valid
              i = 0
              while i < len
                if src_valid.valid?(i)
                  v = src_ptr[i]
                  raise ArithmeticError.new("Arithmetic overflow in neg_checked at row #{i}") if v == T::MIN
                  out_ptr[i] = T.zero &- v
                else
                  out_ptr[i] = T.zero
                end
                i += 1
              end
            else
              i = 0
              while i < len
                v = src_ptr[i]
                raise ArithmeticError.new("Arithmetic overflow in neg_checked at row #{i}") if v == T::MIN
                out_ptr[i] = T.zero &- v
                i += 1
              end
            end
          {% end %}

          out_valid = src_valid.try(&.retain)
          PrimitiveArray(T).new(out_buf, len, out_valid, input.data_type)
        rescue ex
          out_valid.try(&.release)
          out_buf.release
          raise ex
        end
      {% end %}
    end

    # Vectorized element-wise division.
    # For integer types, raises `Arrow::ArithmeticError` if any valid row
    # divides by zero (or overflows `MIN / -1`). Null rows with zero divisors are skipped.
    def div(
      left : PrimitiveArray(T),
      right : PrimitiveArray(T),
      pool : MemoryPool = MemoryPool.default,
    ) : PrimitiveArray(T) forall T
      check_same_length!(left, right)
      len = left.length
      out_valid = ValidityBitmap.combine(left.validity, right.validity, pool)
      out_buf = begin
        AlignedBuffer.allocate(len.to_i64 * sizeof(T).to_i64, pool: pool, zero: false)
      rescue ex
        out_valid.try(&.release)
        raise ex
      end

      begin
        out_ptr = out_buf.as_slice(T, len).to_unsafe
        l_ptr = left.to_slice.to_unsafe
        r_ptr = right.to_slice.to_unsafe

        {% if T == Float32 || T == Float64 %}
          i = 0
          while i < len
            out_ptr[i] = l_ptr[i] / r_ptr[i]
            i += 1
          end
        {% else %}
          one = T.new(1)
          zero = T.zero
          bad = 0_u32
          if valid = out_valid
            full_words = len >> 6
            rem = len & 63
            v_buf = valid.buffer
            v_ptr = v_buf.data_ptr
            v_len = v_buf.byte_length
            v_off = valid.bit_offset.to_i64
            aligned_v = v_off == 0_i64 && v_len >= full_words.to_i64 * 8_i64 && (v_ptr.address & 7_u64) == 0_u64
            v_words = aligned_v ? v_buf.as_ptr(UInt64) : Pointer(UInt64).null

            full_words.times do |w|
              word = aligned_v ? v_words[w] : ValidityBitmap.read_word_at(v_ptr, v_len, v_off + (w.to_i64 << 6))
              base = w << 6
              if word == 0_u64
                AlignedLibC.memset((out_ptr + base).as(Void*), 0, (64_i64 * sizeof(T).to_i64).to_u64)
              elsif word == UInt64::MAX
                64.times do |bit|
                  idx = base + bit
                  num = l_ptr[idx]
                  den = r_ptr[idx]
                  {% if T == Int8 || T == Int16 || T == Int32 || T == Int64 %}
                    is_bad = (den == zero) || (num == T::MIN && den == T.new(-1))
                  {% else %}
                    is_bad = (den == zero)
                  {% end %}
                  bad |= is_bad ? 1_u32 : 0_u32
                  safe_den = is_bad ? one : den
                  safe_num = is_bad ? zero : num
                  out_ptr[idx] = safe_num.unsafe_div(safe_den)
                end
              else
                64.times do |bit|
                  idx = base + bit
                  is_v = ((word >> bit) & 1_u64) != 0_u64
                  num = l_ptr[idx]
                  den = r_ptr[idx]
                  {% if T == Int8 || T == Int16 || T == Int32 || T == Int64 %}
                    is_err = (den == zero) || (num == T::MIN && den == T.new(-1))
                  {% else %}
                    is_err = (den == zero)
                  {% end %}
                  bad |= (is_v && is_err) ? 1_u32 : 0_u32
                  ok = is_v && !is_err
                  safe_den = ok ? den : one
                  safe_num = ok ? num : zero
                  out_ptr[idx] = safe_num.unsafe_div(safe_den)
                end
              end
            end
            if rem > 0
              base = full_words << 6
              word = ValidityBitmap.read_word_at(v_ptr, v_len, v_off + base.to_i64) & ((1_u64 << rem) - 1_u64)
              rem.times do |bit|
                idx = base + bit
                is_v = ((word >> bit) & 1_u64) != 0_u64
                num = l_ptr[idx]
                den = r_ptr[idx]
                {% if T == Int8 || T == Int16 || T == Int32 || T == Int64 %}
                  is_err = (den == zero) || (num == T::MIN && den == T.new(-1))
                {% else %}
                  is_err = (den == zero)
                {% end %}
                bad |= (is_v && is_err) ? 1_u32 : 0_u32
                ok = is_v && !is_err
                safe_den = ok ? den : one
                safe_num = ok ? num : zero
                out_ptr[idx] = safe_num.unsafe_div(safe_den)
              end
            end
            if bad != 0_u32
              len.times do |i|
                next unless valid.valid?(i)
                denom = r_ptr[i]
                raise ArithmeticError.new("Division by zero at row #{i}") if denom == 0
                {% if T == Int8 || T == Int16 || T == Int32 || T == Int64 %}
                  raise ArithmeticError.new("Integer division overflow at row #{i}") if l_ptr[i] == T::MIN && denom == -1
                {% end %}
              end
            end
          else
            i = 0
            while i < len
              num = l_ptr[i]
              den = r_ptr[i]
              {% if T == Int8 || T == Int16 || T == Int32 || T == Int64 %}
                is_bad = (den == zero) || (num == T::MIN && den == T.new(-1))
              {% else %}
                is_bad = (den == zero)
              {% end %}
              bad |= is_bad ? 1_u32 : 0_u32
              safe_den = is_bad ? one : den
              safe_num = is_bad ? zero : num
              out_ptr[i] = safe_num.unsafe_div(safe_den)
              i += 1
            end
            if bad != 0_u32
              len.times do |i|
                denom = r_ptr[i]
                raise ArithmeticError.new("Division by zero at row #{i}") if denom == 0
                {% if T == Int8 || T == Int16 || T == Int32 || T == Int64 %}
                  raise ArithmeticError.new("Integer division overflow at row #{i}") if l_ptr[i] == T::MIN && denom == -1
                {% end %}
              end
            end
          end
        {% end %}

        PrimitiveArray(T).new(out_buf, len, out_valid, left.data_type)
      rescue ex
        out_buf.release
        out_valid.try(&.release)
        raise ex
      end
    end

    # Vectorized array / scalar division.
    def div_scalar(
      left : PrimitiveArray(T),
      scalar : T,
      pool : MemoryPool = MemoryPool.default,
    ) : PrimitiveArray(T) forall T
      len = left.length
      out_buf = AlignedBuffer.allocate(len.to_i64 * sizeof(T).to_i64, pool: pool, zero: false)
      out_valid : ValidityBitmap? = nil

      begin
        out_ptr = out_buf.as_slice(T, len).to_unsafe
        l_ptr = left.to_slice.to_unsafe
        src_valid = left.validity

        {% if T == Float32 || T == Float64 %}
          i = 0
          while i < len
            out_ptr[i] = l_ptr[i] / scalar
            i += 1
          end
        {% else %}
          if scalar == 0
            if src_valid.nil? ? (len > 0) : (src_valid.valid_count > 0)
              raise ArithmeticError.new("Division by zero scalar")
            end
            i = 0
            while i < len
              out_ptr[i] = T.zero
              i += 1
            end
          elsif src_valid
            i = 0
            while i < len
              if src_valid.valid?(i)
                {% if T == Int8 || T == Int16 || T == Int32 || T == Int64 %}
                  raise ArithmeticError.new("Integer division overflow at row #{i}") if l_ptr[i] == T::MIN && scalar == -1
                {% end %}
                out_ptr[i] = l_ptr[i].unsafe_div(scalar)
              else
                out_ptr[i] = T.zero
              end
              i += 1
            end
          else
            i = 0
            while i < len
              {% if T == Int8 || T == Int16 || T == Int32 || T == Int64 %}
                raise ArithmeticError.new("Integer division overflow at row #{i}") if l_ptr[i] == T::MIN && scalar == -1
              {% end %}
              out_ptr[i] = l_ptr[i].unsafe_div(scalar)
              i += 1
            end
          end
        {% end %}

        out_valid = src_valid.try(&.retain)
        PrimitiveArray(T).new(out_buf, len, out_valid, left.data_type)
      rescue ex
        out_valid.try(&.release)
        out_buf.release
        raise ex
      end
    end

    # Vectorized scalar / array division.
    def div_scalar_left(
      scalar : T,
      right : PrimitiveArray(T),
      pool : MemoryPool = MemoryPool.default,
    ) : PrimitiveArray(T) forall T
      len = right.length
      out_buf = AlignedBuffer.allocate(len.to_i64 * sizeof(T).to_i64, pool: pool, zero: false)
      out_valid : ValidityBitmap? = nil

      begin
        out_ptr = out_buf.as_slice(T, len).to_unsafe
        r_ptr = right.to_slice.to_unsafe
        src_valid = right.validity

        {% if T == Float32 || T == Float64 %}
          i = 0
          while i < len
            out_ptr[i] = scalar / r_ptr[i]
            i += 1
          end
        {% else %}
          if src_valid
            i = 0
            while i < len
              if src_valid.valid?(i)
                denom = r_ptr[i]
                raise ArithmeticError.new("Division by zero at row #{i}") if denom == 0
                {% if T == Int8 || T == Int16 || T == Int32 || T == Int64 %}
                  raise ArithmeticError.new("Integer division overflow at row #{i}") if scalar == T::MIN && denom == -1
                {% end %}
                out_ptr[i] = scalar.unsafe_div(denom)
              else
                out_ptr[i] = T.zero
              end
              i += 1
            end
          else
            i = 0
            while i < len
              denom = r_ptr[i]
              raise ArithmeticError.new("Division by zero at row #{i}") if denom == 0
              {% if T == Int8 || T == Int16 || T == Int32 || T == Int64 %}
                raise ArithmeticError.new("Integer division overflow at row #{i}") if scalar == T::MIN && denom == -1
              {% end %}
              out_ptr[i] = scalar.unsafe_div(denom)
              i += 1
            end
          end
        {% end %}

        out_valid = src_valid.try(&.retain)
        PrimitiveArray(T).new(out_buf, len, out_valid, right.data_type)
      rescue ex
        out_valid.try(&.release)
        out_buf.release
        raise ex
      end
    end

    # Vectorized element-wise truncated remainder (`a % b`, matching SQL/Arrow-RS `rem`).
    # For floating-point types, uses IEEE-754 `fmod`/`fmodf` (produces `NaN` on `0.0`
    # without raising, and never crashes on NULL rows containing `0.0`).
    def rem(
      left : PrimitiveArray(T),
      right : PrimitiveArray(T),
      pool : MemoryPool = MemoryPool.default,
    ) : PrimitiveArray(T) forall T
      check_same_length!(left, right)
      len = left.length
      out_valid = ValidityBitmap.combine(left.validity, right.validity, pool)
      out_buf = begin
        AlignedBuffer.allocate(len.to_i64 * sizeof(T).to_i64, pool: pool, zero: false)
      rescue ex
        out_valid.try(&.release)
        raise ex
      end

      begin
        out_ptr = out_buf.as_slice(T, len).to_unsafe
        l_ptr = left.to_slice.to_unsafe
        r_ptr = right.to_slice.to_unsafe

        {% if T == Float32 %}
          i = 0
          while i < len
            out_ptr[i] = ArrowLibM.fmodf(l_ptr[i], r_ptr[i])
            i += 1
          end
        {% elsif T == Float64 %}
          i = 0
          while i < len
            out_ptr[i] = ArrowLibM.fmod(l_ptr[i], r_ptr[i])
            i += 1
          end
        {% else %}
          if valid = out_valid
            i = 0
            while i < len
              if valid.valid?(i)
                denom = r_ptr[i]
                raise ArithmeticError.new("Modulo by zero at row #{i}") if denom == 0
                {% if T == Int8 || T == Int16 || T == Int32 || T == Int64 %}
                  out_ptr[i] = (l_ptr[i] == T::MIN && denom == -1) ? T.zero : l_ptr[i].unsafe_mod(denom)
                {% else %}
                  out_ptr[i] = l_ptr[i].unsafe_mod(denom)
                {% end %}
              else
                out_ptr[i] = T.zero
              end
              i += 1
            end
          else
            i = 0
            while i < len
              denom = r_ptr[i]
              raise ArithmeticError.new("Modulo by zero at row #{i}") if denom == 0
              {% if T == Int8 || T == Int16 || T == Int32 || T == Int64 %}
                out_ptr[i] = (l_ptr[i] == T::MIN && denom == -1) ? T.zero : l_ptr[i].unsafe_mod(denom)
              {% else %}
                out_ptr[i] = l_ptr[i].unsafe_mod(denom)
              {% end %}
              i += 1
            end
          end
        {% end %}

        PrimitiveArray(T).new(out_buf, len, out_valid, left.data_type)
      rescue ex
        out_buf.release
        out_valid.try(&.release)
        raise ex
      end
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
      len = left.length
      out_buf = AlignedBuffer.allocate(len.to_i64 * sizeof(T).to_i64, pool: pool, zero: false)
      out_valid : ValidityBitmap? = nil

      begin
        out_ptr = out_buf.as_slice(T, len).to_unsafe
        l_ptr = left.to_slice.to_unsafe
        src_valid = left.validity

        {% if T == Float32 %}
          i = 0
          while i < len
            out_ptr[i] = ArrowLibM.fmodf(l_ptr[i], scalar)
            i += 1
          end
        {% elsif T == Float64 %}
          i = 0
          while i < len
            out_ptr[i] = ArrowLibM.fmod(l_ptr[i], scalar)
            i += 1
          end
        {% else %}
          if scalar == 0
            if src_valid.nil? ? (len > 0) : (src_valid.valid_count > 0)
              raise ArithmeticError.new("Modulo by zero scalar")
            end
            i = 0
            while i < len
              out_ptr[i] = T.zero
              i += 1
            end
          elsif src_valid
            i = 0
            while i < len
              if src_valid.valid?(i)
                {% if T == Int8 || T == Int16 || T == Int32 || T == Int64 %}
                  out_ptr[i] = (l_ptr[i] == T::MIN && scalar == -1) ? T.zero : l_ptr[i].unsafe_mod(scalar)
                {% else %}
                  out_ptr[i] = l_ptr[i].unsafe_mod(scalar)
                {% end %}
              else
                out_ptr[i] = T.zero
              end
              i += 1
            end
          else
            i = 0
            while i < len
              {% if T == Int8 || T == Int16 || T == Int32 || T == Int64 %}
                out_ptr[i] = (l_ptr[i] == T::MIN && scalar == -1) ? T.zero : l_ptr[i].unsafe_mod(scalar)
              {% else %}
                out_ptr[i] = l_ptr[i].unsafe_mod(scalar)
              {% end %}
              i += 1
            end
          end
        {% end %}

        out_valid = src_valid.try(&.retain)
        PrimitiveArray(T).new(out_buf, len, out_valid, left.data_type)
      rescue ex
        out_valid.try(&.release)
        out_buf.release
        raise ex
      end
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
      {% if T == Float32 || T == Float64 %}
        raise TypeError.new("Bitwise AND not supported for floating-point type #{T}")
      {% else %}
        check_same_length!(left, right)
        len = left.length
        out_buf = AlignedBuffer.allocate(len.to_i64 * sizeof(T).to_i64, pool: pool, zero: false)
        out_valid : ValidityBitmap? = nil
        begin
          out_ptr = out_buf.as_slice(T, len).to_unsafe
          l_ptr = left.to_slice.to_unsafe
          r_ptr = right.to_slice.to_unsafe
          i = 0
          while i < len
            out_ptr[i] = l_ptr[i] & r_ptr[i]
            i += 1
          end
          out_valid = ValidityBitmap.combine(left.validity, right.validity, pool)
          PrimitiveArray(T).new(out_buf, len, out_valid, left.data_type)
        rescue ex
          out_valid.try(&.release)
          out_buf.release
          raise ex
        end
      {% end %}
    end

    # Vectorized element-wise bitwise OR (`left | right`) for integer arrays.
    def bit_or(
      left : PrimitiveArray(T),
      right : PrimitiveArray(T),
      pool : MemoryPool = MemoryPool.default,
    ) : PrimitiveArray(T) forall T
      {% if T == Float32 || T == Float64 %}
        raise TypeError.new("Bitwise OR not supported for floating-point type #{T}")
      {% else %}
        check_same_length!(left, right)
        len = left.length
        out_buf = AlignedBuffer.allocate(len.to_i64 * sizeof(T).to_i64, pool: pool, zero: false)
        out_valid : ValidityBitmap? = nil
        begin
          out_ptr = out_buf.as_slice(T, len).to_unsafe
          l_ptr = left.to_slice.to_unsafe
          r_ptr = right.to_slice.to_unsafe
          i = 0
          while i < len
            out_ptr[i] = l_ptr[i] | r_ptr[i]
            i += 1
          end
          out_valid = ValidityBitmap.combine(left.validity, right.validity, pool)
          PrimitiveArray(T).new(out_buf, len, out_valid, left.data_type)
        rescue ex
          out_valid.try(&.release)
          out_buf.release
          raise ex
        end
      {% end %}
    end

    # Vectorized element-wise bitwise XOR (`left ^ right`) for integer arrays.
    def bit_xor(
      left : PrimitiveArray(T),
      right : PrimitiveArray(T),
      pool : MemoryPool = MemoryPool.default,
    ) : PrimitiveArray(T) forall T
      {% if T == Float32 || T == Float64 %}
        raise TypeError.new("Bitwise XOR not supported for floating-point type #{T}")
      {% else %}
        check_same_length!(left, right)
        len = left.length
        out_buf = AlignedBuffer.allocate(len.to_i64 * sizeof(T).to_i64, pool: pool, zero: false)
        out_valid : ValidityBitmap? = nil
        begin
          out_ptr = out_buf.as_slice(T, len).to_unsafe
          l_ptr = left.to_slice.to_unsafe
          r_ptr = right.to_slice.to_unsafe
          i = 0
          while i < len
            out_ptr[i] = l_ptr[i] ^ r_ptr[i]
            i += 1
          end
          out_valid = ValidityBitmap.combine(left.validity, right.validity, pool)
          PrimitiveArray(T).new(out_buf, len, out_valid, left.data_type)
        rescue ex
          out_valid.try(&.release)
          out_buf.release
          raise ex
        end
      {% end %}
    end

    # Vectorized element-wise bitwise left shift (`left << right`) for integer arrays.
    # Raises `Arrow::ArithmeticError` on negative shift counts.
    def shl(
      left : PrimitiveArray(T),
      right : PrimitiveArray(T),
      pool : MemoryPool = MemoryPool.default,
    ) : PrimitiveArray(T) forall T
      {% if T == Float32 || T == Float64 %}
        raise TypeError.new("Bitwise SHL not supported for floating-point type #{T}")
      {% else %}
        check_same_length!(left, right)
        len = left.length
        bits = sizeof(T) * 8
        out_valid = ValidityBitmap.combine(left.validity, right.validity, pool)
        out_buf = begin
          AlignedBuffer.allocate(len.to_i64 * sizeof(T).to_i64, pool: pool, zero: false)
        rescue ex
          out_valid.try(&.release)
          raise ex
        end

        begin
          out_ptr = out_buf.as_slice(T, len).to_unsafe
          l_ptr = left.to_slice.to_unsafe
          r_ptr = right.to_slice.to_unsafe

          if valid = out_valid
            i = 0
            while i < len
              if valid.valid?(i)
                shift = r_ptr[i]
                {% if T == Int8 || T == Int16 || T == Int32 || T == Int64 %}
                  raise ArithmeticError.new("Negative shift count #{shift} at row #{i}") if shift < 0
                {% end %}
                out_ptr[i] = shift >= bits ? T.zero : l_ptr[i].unsafe_shl(shift)
              else
                out_ptr[i] = T.zero
              end
              i += 1
            end
          else
            i = 0
            while i < len
              shift = r_ptr[i]
              {% if T == Int8 || T == Int16 || T == Int32 || T == Int64 %}
                raise ArithmeticError.new("Negative shift count #{shift} at row #{i}") if shift < 0
              {% end %}
              out_ptr[i] = shift >= bits ? T.zero : l_ptr[i].unsafe_shl(shift)
              i += 1
            end
          end

          PrimitiveArray(T).new(out_buf, len, out_valid, left.data_type)
        rescue ex
          out_buf.release
          out_valid.try(&.release)
          raise ex
        end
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
      {% if T == Float32 || T == Float64 %}
        raise TypeError.new("Bitwise SHR not supported for floating-point type #{T}")
      {% else %}
        check_same_length!(left, right)
        len = left.length
        bits = sizeof(T) * 8
        out_valid = ValidityBitmap.combine(left.validity, right.validity, pool)
        out_buf = begin
          AlignedBuffer.allocate(len.to_i64 * sizeof(T).to_i64, pool: pool, zero: false)
        rescue ex
          out_valid.try(&.release)
          raise ex
        end

        begin
          out_ptr = out_buf.as_slice(T, len).to_unsafe
          l_ptr = left.to_slice.to_unsafe
          r_ptr = right.to_slice.to_unsafe

          if valid = out_valid
            i = 0
            while i < len
              if valid.valid?(i)
                shift = r_ptr[i]
                {% if T == Int8 || T == Int16 || T == Int32 || T == Int64 %}
                  raise ArithmeticError.new("Negative shift count #{shift} at row #{i}") if shift < 0
                  out_ptr[i] = shift >= bits ? (l_ptr[i] < 0 ? T.new(-1) : T.zero) : l_ptr[i].unsafe_shr(shift)
                {% else %}
                  out_ptr[i] = shift >= bits ? T.zero : l_ptr[i].unsafe_shr(shift)
                {% end %}
              else
                out_ptr[i] = T.zero
              end
              i += 1
            end
          else
            i = 0
            while i < len
              shift = r_ptr[i]
              {% if T == Int8 || T == Int16 || T == Int32 || T == Int64 %}
                raise ArithmeticError.new("Negative shift count #{shift} at row #{i}") if shift < 0
                out_ptr[i] = shift >= bits ? (l_ptr[i] < 0 ? T.new(-1) : T.zero) : l_ptr[i].unsafe_shr(shift)
              {% else %}
                out_ptr[i] = shift >= bits ? T.zero : l_ptr[i].unsafe_shr(shift)
              {% end %}
              i += 1
            end
          end

          PrimitiveArray(T).new(out_buf, len, out_valid, left.data_type)
        rescue ex
          out_buf.release
          out_valid.try(&.release)
          raise ex
        end
      {% end %}
    end

    # ------------------------------------------------------------------
    # Decimal128 Arithmetic Kernels
    # ------------------------------------------------------------------

    # Element-wise checked `Decimal128` addition (aligning differing scales automatically).
    def add(
      left : Decimal128Array,
      right : Decimal128Array,
      pool : MemoryPool = MemoryPool.default,
    ) : Decimal128Array
      decimal128_add_sub(left, right, subtract: false, pool: pool)
    end

    # Element-wise checked `Decimal128` subtraction (aligning differing scales automatically).
    def sub(
      left : Decimal128Array,
      right : Decimal128Array,
      pool : MemoryPool = MemoryPool.default,
    ) : Decimal128Array
      decimal128_add_sub(left, right, subtract: true, pool: pool)
    end

    # Element-wise checked `Decimal128` unary negation.
    def neg(
      input : Decimal128Array,
      pool : MemoryPool = MemoryPool.default,
    ) : Decimal128Array
      len = input.length
      out_buf = AlignedBuffer.allocate(len.to_i64 * Decimal128Array::BYTE_WIDTH, pool: pool, zero: false)
      out_valid : ValidityBitmap? = nil

      begin
        out_ptr = out_buf.as_slice(Int128, len).to_unsafe
        src_ptr = input.to_slice.to_unsafe
        src_valid = input.validity

        if src_valid
          i = 0
          while i < len
            if src_valid.valid?(i)
              out_ptr[i] = -src_ptr[i]
            else
              out_ptr[i] = 0_i128
            end
            i += 1
          end
        else
          i = 0
          while i < len
            out_ptr[i] = -src_ptr[i]
            i += 1
          end
        end

        out_valid = src_valid.try(&.retain)
        Decimal128Array.new(out_buf, len, out_valid, input.data_type)
      rescue ex : OverflowError
        out_valid.try(&.release)
        out_buf.release
        raise ArithmeticError.new("Decimal128 negation overflow: #{ex.message}")
      rescue ex
        out_valid.try(&.release)
        out_buf.release
        raise ex
      end
    end

    # Element-wise checked `Decimal128` multiplication.
    def mul(
      left : Decimal128Array,
      right : Decimal128Array,
      pool : MemoryPool = MemoryPool.default,
    ) : Decimal128Array
      check_same_length!(left, right)
      out_scale = left.scale.to_i32 + right.scale.to_i32
      if out_scale < -38 || out_scale > 38
        raise ArithmeticError.new("Decimal128 multiplication scale #{out_scale} out of range -38..38")
      end
      out_prec = Math.min(38, Math.max(left.precision.to_i32 + right.precision.to_i32, Math.max(1, out_scale)))
      out_dt = DataType.decimal128(out_prec, out_scale)
      max_mag = Decimal128Array::POW10_U128[out_prec]

      len = left.length
      out_valid = ValidityBitmap.combine(left.validity, right.validity, pool)
      out_buf = begin
        AlignedBuffer.allocate(len.to_i64 * Decimal128Array::BYTE_WIDTH, pool: pool, zero: false)
      rescue ex
        out_valid.try(&.release)
        raise ex
      end

      begin
        out_ptr = out_buf.as_slice(Int128, len).to_unsafe
        l_ptr = left.to_slice.to_unsafe
        r_ptr = right.to_slice.to_unsafe

        if valid = out_valid
          i = 0
          while i < len
            if valid.valid?(i)
              prod = l_ptr[i] * r_ptr[i]
              mag = prod < 0 ? (0_u128 &- prod.to_u128!) : prod.to_u128!
              raise ArithmeticError.new("Decimal128 multiplication overflow at row #{i}") if mag >= max_mag
              out_ptr[i] = prod
            else
              out_ptr[i] = 0_i128
            end
            i += 1
          end
        else
          i = 0
          while i < len
            prod = l_ptr[i] * r_ptr[i]
            mag = prod < 0 ? (0_u128 &- prod.to_u128!) : prod.to_u128!
            raise ArithmeticError.new("Decimal128 multiplication overflow at row #{i}") if mag >= max_mag
            out_ptr[i] = prod
            i += 1
          end
        end

        Decimal128Array.new(out_buf, len, out_valid, out_dt)
      rescue ex : OverflowError
        out_buf.release
        out_valid.try(&.release)
        raise ArithmeticError.new("Decimal128 multiplication overflow: #{ex.message}")
      rescue ex
        out_buf.release
        out_valid.try(&.release)
        raise ex
      end
    end

    # Element-wise checked `Decimal128` division (raises `ArithmeticError` on division by zero or overflow).
    def div(
      left : Decimal128Array,
      right : Decimal128Array,
      pool : MemoryPool = MemoryPool.default,
    ) : Decimal128Array
      check_same_length!(left, right)
      out_scale = left.scale.to_i32
      out_prec = Math.max(left.precision.to_i32, right.precision.to_i32)
      out_dt = DataType.decimal128(out_prec, out_scale)
      max_mag = Decimal128Array::POW10_U128[out_prec]
      r_scale = right.scale.to_i32

      len = left.length
      out_valid = ValidityBitmap.combine(left.validity, right.validity, pool)
      out_buf = begin
        AlignedBuffer.allocate(len.to_i64 * Decimal128Array::BYTE_WIDTH, pool: pool, zero: false)
      rescue ex
        out_valid.try(&.release)
        raise ex
      end

      begin
        out_ptr = out_buf.as_slice(Int128, len).to_unsafe
        l_ptr = left.to_slice.to_unsafe
        r_ptr = right.to_slice.to_unsafe

        if valid = out_valid
          i = 0
          while i < len
            if valid.valid?(i)
              denom = r_ptr[i]
              raise ArithmeticError.new("Decimal128 division by zero at row #{i}") if denom == 0_i128
              quot = if r_scale >= 0
                       decimal128_mul_div(l_ptr[i], Decimal128Array::POW10_U128[r_scale], denom)
                     else
                       decimal128_div_scaled(l_ptr[i], denom, Decimal128Array::POW10_U128[-r_scale])
                     end
              mag = quot < 0 ? (0_u128 &- quot.to_u128!) : quot.to_u128!
              raise ArithmeticError.new("Decimal128 division overflow at row #{i}") if mag >= max_mag
              out_ptr[i] = quot
            else
              out_ptr[i] = 0_i128
            end
            i += 1
          end
        else
          i = 0
          while i < len
            denom = r_ptr[i]
            raise ArithmeticError.new("Decimal128 division by zero at row #{i}") if denom == 0_i128
            quot = if r_scale >= 0
                     decimal128_mul_div(l_ptr[i], Decimal128Array::POW10_U128[r_scale], denom)
                   else
                     decimal128_div_scaled(l_ptr[i], denom, Decimal128Array::POW10_U128[-r_scale])
                   end
            mag = quot < 0 ? (0_u128 &- quot.to_u128!) : quot.to_u128!
            raise ArithmeticError.new("Decimal128 division overflow at row #{i}") if mag >= max_mag
            out_ptr[i] = quot
            i += 1
          end
        end

        Decimal128Array.new(out_buf, len, out_valid, out_dt)
      rescue ex : OverflowError
        out_buf.release
        out_valid.try(&.release)
        raise ArithmeticError.new("Decimal128 division overflow: #{ex.message}")
      rescue ex
        out_buf.release
        out_valid.try(&.release)
        raise ex
      end
    end

    private def decimal128_add_sub(
      left : Decimal128Array,
      right : Decimal128Array,
      subtract : Bool,
      pool : MemoryPool,
    ) : Decimal128Array
      check_same_length!(left, right)
      lp = left.precision.to_i32
      rp = right.precision.to_i32
      ls = left.scale.to_i32
      rs = right.scale.to_i32
      out_scale = Math.max(ls, rs)
      int_digits = Math.max(lp - ls, rp - rs)
      out_prec = Math.min(38, Math.max(int_digits + out_scale + 1, Math.max(1, out_scale)))
      out_dt = DataType.decimal128(out_prec, out_scale)
      max_mag = Decimal128Array::POW10_U128[out_prec]

      l_diff = out_scale - ls
      r_diff = out_scale - rs
      l_overflow_scale = l_diff > 38
      r_overflow_scale = r_diff > 38
      l_mult = (!l_overflow_scale && l_diff > 0) ? Decimal128Array::POW10_U128[l_diff].to_i128! : 1_i128
      r_mult = (!r_overflow_scale && r_diff > 0) ? Decimal128Array::POW10_U128[r_diff].to_i128! : 1_i128

      len = left.length
      out_valid = ValidityBitmap.combine(left.validity, right.validity, pool)
      out_buf = begin
        AlignedBuffer.allocate(len.to_i64 * Decimal128Array::BYTE_WIDTH, pool: pool, zero: false)
      rescue ex
        out_valid.try(&.release)
        raise ex
      end

      begin
        out_ptr = out_buf.as_slice(Int128, len).to_unsafe
        l_ptr = left.to_slice.to_unsafe
        r_ptr = right.to_slice.to_unsafe

        if valid = out_valid
          i = 0
          while i < len
            if valid.valid?(i)
              lv = if l_overflow_scale
                     raw_l = l_ptr[i]
                     raise ArithmeticError.new("Decimal128 scale overflow at row #{i}") if raw_l != 0_i128
                     0_i128
                   elsif l_mult == 1_i128
                     l_ptr[i]
                   else
                     l_ptr[i] * l_mult
                   end
              rv = if r_overflow_scale
                     raw_r = r_ptr[i]
                     raise ArithmeticError.new("Decimal128 scale overflow at row #{i}") if raw_r != 0_i128
                     0_i128
                   elsif r_mult == 1_i128
                     r_ptr[i]
                   else
                     r_ptr[i] * r_mult
                   end
              res = subtract ? (lv - rv) : (lv + rv)
              mag = res < 0 ? (0_u128 &- res.to_u128!) : res.to_u128!
              raise ArithmeticError.new("Decimal128 overflow at row #{i}") if mag >= max_mag
              out_ptr[i] = res
            else
              out_ptr[i] = 0_i128
            end
            i += 1
          end
        else
          i = 0
          while i < len
            lv = if l_overflow_scale
                   raw_l = l_ptr[i]
                   raise ArithmeticError.new("Decimal128 scale overflow at row #{i}") if raw_l != 0_i128
                   0_i128
                 elsif l_mult == 1_i128
                   l_ptr[i]
                 else
                   l_ptr[i] * l_mult
                 end
            rv = if r_overflow_scale
                   raw_r = r_ptr[i]
                   raise ArithmeticError.new("Decimal128 scale overflow at row #{i}") if raw_r != 0_i128
                   0_i128
                 elsif r_mult == 1_i128
                   r_ptr[i]
                 else
                   r_ptr[i] * r_mult
                 end
            res = subtract ? (lv - rv) : (lv + rv)
            mag = res < 0 ? (0_u128 &- res.to_u128!) : res.to_u128!
            raise ArithmeticError.new("Decimal128 overflow at row #{i}") if mag >= max_mag
            out_ptr[i] = res
            i += 1
          end
        end

        Decimal128Array.new(out_buf, len, out_valid, out_dt)
      rescue ex : OverflowError
        out_buf.release
        out_valid.try(&.release)
        raise ArithmeticError.new("Decimal128 overflow: #{ex.message}")
      rescue ex
        out_buf.release
        out_valid.try(&.release)
        raise ex
      end
    end

    # Exact `(a * mult) / denom` using fast UInt128 path and 256-bit fallback.
    private def decimal128_mul_div(a : Int128, mult : UInt128, denom : Int128) : Int128
      neg = (a < 0) ^ (denom < 0)
      ua = a < 0 ? (0_u128 &- a.to_u128!) : a.to_u128!
      ub = denom < 0 ? (0_u128 &- denom.to_u128!) : denom.to_u128!

      q = if mult == 1_u128
            ua // ub
          elsif ua <= UInt128::MAX // mult
            (ua * mult) // ub
          else
            # Exact 128x128 -> 256-bit product divided by 128-bit divisor
            hi, lo = u128_mul_wide(ua, mult)
            u256_div_u128(hi, lo, ub)
          end

      if q > Int128::MAX.to_u128
        raise ArithmeticError.new("Decimal128 division quotient exceeds Int128 range")
      end
      neg ? (0_u128 &- q).to_i128! : q.to_i128!
    end

    private def decimal128_div_scaled(a : Int128, denom : Int128, denom_mult : UInt128) : Int128
      neg = (a < 0) ^ (denom < 0)
      ua = a < 0 ? (0_u128 &- a.to_u128!) : a.to_u128!
      ub = denom < 0 ? (0_u128 &- denom.to_u128!) : denom.to_u128!
      q = (ua // ub) // denom_mult
      neg ? (0_u128 &- q).to_i128! : q.to_i128!
    end

    # Exact 128-bit x 128-bit -> (hi : UInt128, lo : UInt128).
    private def u128_mul_wide(a : UInt128, b : UInt128) : {UInt128, UInt128}
      mask = 0xFFFF_FFFF_FFFF_FFFF_u128
      a_lo = a & mask
      a_hi = a >> 64
      b_lo = b & mask
      b_hi = b >> 64

      p0 = a_lo * b_lo
      p1 = a_lo * b_hi
      p2 = a_hi * b_lo
      p3 = a_hi * b_hi

      mid = (p0 >> 64) + (p1 & mask) + (p2 & mask)
      lo = (p0 & mask) | (mid << 64)
      hi = p3 + (p1 >> 64) + (p2 >> 64) + (mid >> 64)
      {hi, lo}
    end

    # Exact 256-bit / 128-bit -> 128-bit quotient (raises ArithmeticError if quotient overflows UInt128).
    private def u256_div_u128(hi : UInt128, lo : UInt128, d : UInt128) : UInt128
      raise ArithmeticError.new("Decimal128 division quotient overflows 128 bits") if hi >= d
      rem = hi
      quot = 0_u128
      128.times do |bit|
        msb = (rem >> 127) != 0_u128
        rem = (rem << 1) | ((lo >> (127 - bit)) & 1_u128)
        quot = quot << 1
        if msb || rem >= d
          rem = rem &- d
          quot |= 1_u128
        end
      end
      quot
    end

    private def check_same_length!(a : ColumnArray, b : ColumnArray) : Nil
      unless a.length == b.length
        raise ArgumentError.new("Array length mismatch: #{a.length} vs #{b.length}")
      end
    end
  end
end
