require "arrow-array"

module Arrow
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
      out_buf = AlignedBuffer.allocate(len.to_i64 * sizeof(T), pool: pool, zero: false)
      out_ptr = out_buf.as_ptr(T)
      l_ptr = left.values_ptr
      r_ptr = right.values_ptr

      # Tight contiguous loop: LLVM 23 auto-vectorizes to NEON/AVX2.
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
        AlignedBuffer.allocate(len.to_i64 * sizeof(T), pool: pool, zero: false)
      rescue ex
        out_valid.try(&.release)
        raise ex
      end
      out_ptr = out_buf.as_ptr(T)
      l_ptr = left.values_ptr
      r_ptr = right.values_ptr

      begin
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
      rescue ex : OverflowError
        out_buf.release
        out_valid.try(&.release)
        raise ArithmeticError.new("Arithmetic overflow in add_checked: #{ex.message}")
      rescue ex
        out_buf.release
        out_valid.try(&.release)
        raise ex
      end

      PrimitiveArray(T).new(out_buf, len, out_valid, left.data_type)
    end

    # Vectorized array + scalar addition.
    def add_scalar(
      left : PrimitiveArray(T),
      scalar : T,
      pool : MemoryPool = MemoryPool.default,
    ) : PrimitiveArray(T) forall T
      len = left.length
      out_buf = AlignedBuffer.allocate(len.to_i64 * sizeof(T), pool: pool, zero: false)
      out_ptr = out_buf.as_ptr(T)
      l_ptr = left.values_ptr

      i = 0
      while i < len
        {% if T == Float32 || T == Float64 %}
          out_ptr[i] = l_ptr[i] + scalar
        {% else %}
          out_ptr[i] = l_ptr[i] &+ scalar
        {% end %}
        i += 1
      end

      PrimitiveArray(T).new(out_buf, len, left.validity.try(&.retain), left.data_type)
    end

    # Vectorized element-wise subtraction.
    def sub(
      left : PrimitiveArray(T),
      right : PrimitiveArray(T),
      pool : MemoryPool = MemoryPool.default,
    ) : PrimitiveArray(T) forall T
      check_same_length!(left, right)
      len = left.length
      out_buf = AlignedBuffer.allocate(len.to_i64 * sizeof(T), pool: pool, zero: false)
      out_ptr = out_buf.as_ptr(T)
      l_ptr = left.values_ptr
      r_ptr = right.values_ptr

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
        AlignedBuffer.allocate(len.to_i64 * sizeof(T), pool: pool, zero: false)
      rescue ex
        out_valid.try(&.release)
        raise ex
      end
      out_ptr = out_buf.as_ptr(T)
      l_ptr = left.values_ptr
      r_ptr = right.values_ptr

      begin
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
      rescue ex : OverflowError
        out_buf.release
        out_valid.try(&.release)
        raise ArithmeticError.new("Arithmetic overflow in sub_checked: #{ex.message}")
      rescue ex
        out_buf.release
        out_valid.try(&.release)
        raise ex
      end

      PrimitiveArray(T).new(out_buf, len, out_valid, left.data_type)
    end

    # Vectorized array - scalar subtraction.
    def sub_scalar(
      left : PrimitiveArray(T),
      scalar : T,
      pool : MemoryPool = MemoryPool.default,
    ) : PrimitiveArray(T) forall T
      len = left.length
      out_buf = AlignedBuffer.allocate(len.to_i64 * sizeof(T), pool: pool, zero: false)
      out_ptr = out_buf.as_ptr(T)
      l_ptr = left.values_ptr

      i = 0
      while i < len
        {% if T == Float32 || T == Float64 %}
          out_ptr[i] = l_ptr[i] - scalar
        {% else %}
          out_ptr[i] = l_ptr[i] &- scalar
        {% end %}
        i += 1
      end

      PrimitiveArray(T).new(out_buf, len, left.validity.try(&.retain), left.data_type)
    end

    # Vectorized scalar - array subtraction.
    def sub_scalar_left(
      scalar : T,
      right : PrimitiveArray(T),
      pool : MemoryPool = MemoryPool.default,
    ) : PrimitiveArray(T) forall T
      len = right.length
      out_buf = AlignedBuffer.allocate(len.to_i64 * sizeof(T), pool: pool, zero: false)
      out_ptr = out_buf.as_ptr(T)
      r_ptr = right.values_ptr

      i = 0
      while i < len
        {% if T == Float32 || T == Float64 %}
          out_ptr[i] = scalar - r_ptr[i]
        {% else %}
          out_ptr[i] = scalar &- r_ptr[i]
        {% end %}
        i += 1
      end

      PrimitiveArray(T).new(out_buf, len, right.validity.try(&.retain), right.data_type)
    end

    # Vectorized element-wise multiplication.
    def mul(
      left : PrimitiveArray(T),
      right : PrimitiveArray(T),
      pool : MemoryPool = MemoryPool.default,
    ) : PrimitiveArray(T) forall T
      check_same_length!(left, right)
      len = left.length
      out_buf = AlignedBuffer.allocate(len.to_i64 * sizeof(T), pool: pool, zero: false)
      out_ptr = out_buf.as_ptr(T)
      l_ptr = left.values_ptr
      r_ptr = right.values_ptr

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
        AlignedBuffer.allocate(len.to_i64 * sizeof(T), pool: pool, zero: false)
      rescue ex
        out_valid.try(&.release)
        raise ex
      end
      out_ptr = out_buf.as_ptr(T)
      l_ptr = left.values_ptr
      r_ptr = right.values_ptr

      begin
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
      rescue ex : OverflowError
        out_buf.release
        out_valid.try(&.release)
        raise ArithmeticError.new("Arithmetic overflow in mul_checked: #{ex.message}")
      rescue ex
        out_buf.release
        out_valid.try(&.release)
        raise ex
      end

      PrimitiveArray(T).new(out_buf, len, out_valid, left.data_type)
    end

    # Vectorized array * scalar multiplication.
    def mul_scalar(
      left : PrimitiveArray(T),
      scalar : T,
      pool : MemoryPool = MemoryPool.default,
    ) : PrimitiveArray(T) forall T
      len = left.length
      out_buf = AlignedBuffer.allocate(len.to_i64 * sizeof(T), pool: pool, zero: false)
      out_ptr = out_buf.as_ptr(T)
      l_ptr = left.values_ptr

      i = 0
      while i < len
        {% if T == Float32 || T == Float64 %}
          out_ptr[i] = l_ptr[i] * scalar
        {% else %}
          out_ptr[i] = l_ptr[i] &* scalar
        {% end %}
        i += 1
      end

      PrimitiveArray(T).new(out_buf, len, left.validity.try(&.retain), left.data_type)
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
        out_buf = AlignedBuffer.allocate(len.to_i64 * sizeof(T), pool: pool, zero: false)
        out_ptr = out_buf.as_ptr(T)
        src_ptr = input.values_ptr

        i = 0
        while i < len
          {% if T == Float32 || T == Float64 %}
            out_ptr[i] = -src_ptr[i]
          {% else %}
            out_ptr[i] = T.zero &- src_ptr[i]
          {% end %}
          i += 1
        end

        PrimitiveArray(T).new(out_buf, len, input.validity.try(&.retain), input.data_type)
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
        AlignedBuffer.allocate(len.to_i64 * sizeof(T), pool: pool, zero: false)
      rescue ex
        out_valid.try(&.release)
        raise ex
      end
      out_ptr = out_buf.as_ptr(T)
      l_ptr = left.values_ptr
      r_ptr = right.values_ptr

      begin
        {% if T == Float32 || T == Float64 %}
          i = 0
          while i < len
            out_ptr[i] = l_ptr[i] / r_ptr[i]
            i += 1
          end
        {% else %}
          if valid = out_valid
            i = 0
            while i < len
              if valid.valid?(i)
                denom = r_ptr[i]
                raise ArithmeticError.new("Division by zero at row #{i}") if denom == 0
                {% if T == Int8 || T == Int16 || T == Int32 || T == Int64 %}
                  raise ArithmeticError.new("Integer division overflow at row #{i}") if l_ptr[i] == T::MIN && denom == -1
                {% end %}
                out_ptr[i] = l_ptr[i].tdiv(denom)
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
                raise ArithmeticError.new("Integer division overflow at row #{i}") if l_ptr[i] == T::MIN && denom == -1
              {% end %}
              out_ptr[i] = l_ptr[i].tdiv(denom)
              i += 1
            end
          end
        {% end %}
      rescue ex
        out_buf.release
        out_valid.try(&.release)
        raise ex
      end

      PrimitiveArray(T).new(out_buf, len, out_valid, left.data_type)
    end

    # Vectorized array / scalar division.
    def div_scalar(
      left : PrimitiveArray(T),
      scalar : T,
      pool : MemoryPool = MemoryPool.default,
    ) : PrimitiveArray(T) forall T
      len = left.length
      out_buf = AlignedBuffer.allocate(len.to_i64 * sizeof(T), pool: pool, zero: false)
      out_ptr = out_buf.as_ptr(T)
      l_ptr = left.values_ptr
      src_valid = left.validity

      begin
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
                out_ptr[i] = l_ptr[i].tdiv(scalar)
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
              out_ptr[i] = l_ptr[i].tdiv(scalar)
              i += 1
            end
          end
        {% end %}
      rescue ex
        out_buf.release
        raise ex
      end

      PrimitiveArray(T).new(out_buf, len, src_valid.try(&.retain), left.data_type)
    end

    # Vectorized scalar / array division.
    def div_scalar_left(
      scalar : T,
      right : PrimitiveArray(T),
      pool : MemoryPool = MemoryPool.default,
    ) : PrimitiveArray(T) forall T
      len = right.length
      out_buf = AlignedBuffer.allocate(len.to_i64 * sizeof(T), pool: pool, zero: false)
      out_ptr = out_buf.as_ptr(T)
      r_ptr = right.values_ptr
      src_valid = right.validity

      begin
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
                out_ptr[i] = scalar.tdiv(denom)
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
              out_ptr[i] = scalar.tdiv(denom)
              i += 1
            end
          end
        {% end %}
      rescue ex
        out_buf.release
        raise ex
      end

      PrimitiveArray(T).new(out_buf, len, src_valid.try(&.retain), right.data_type)
    end

    # Vectorized element-wise truncated remainder (`a % b`, matching SQL/Arrow-RS `rem`).
    def rem(
      left : PrimitiveArray(T),
      right : PrimitiveArray(T),
      pool : MemoryPool = MemoryPool.default,
    ) : PrimitiveArray(T) forall T
      check_same_length!(left, right)
      len = left.length
      out_valid = ValidityBitmap.combine(left.validity, right.validity, pool)
      out_buf = begin
        AlignedBuffer.allocate(len.to_i64 * sizeof(T), pool: pool, zero: false)
      rescue ex
        out_valid.try(&.release)
        raise ex
      end
      out_ptr = out_buf.as_ptr(T)
      l_ptr = left.values_ptr
      r_ptr = right.values_ptr

      begin
        {% if T == Float32 || T == Float64 %}
          i = 0
          while i < len
            out_ptr[i] = l_ptr[i].remainder(r_ptr[i])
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
                  out_ptr[i] = (l_ptr[i] == T::MIN && denom == -1) ? T.zero : l_ptr[i].remainder(denom)
                {% else %}
                  out_ptr[i] = l_ptr[i].remainder(denom)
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
                out_ptr[i] = (l_ptr[i] == T::MIN && denom == -1) ? T.zero : l_ptr[i].remainder(denom)
              {% else %}
                out_ptr[i] = l_ptr[i].remainder(denom)
              {% end %}
              i += 1
            end
          end
        {% end %}
      rescue ex
        out_buf.release
        out_valid.try(&.release)
        raise ex
      end

      PrimitiveArray(T).new(out_buf, len, out_valid, left.data_type)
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
      out_buf = AlignedBuffer.allocate(len.to_i64 * sizeof(T), pool: pool, zero: false)
      out_ptr = out_buf.as_ptr(T)
      l_ptr = left.values_ptr
      src_valid = left.validity

      begin
        {% if T == Float32 || T == Float64 %}
          i = 0
          while i < len
            out_ptr[i] = l_ptr[i].remainder(scalar)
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
                  out_ptr[i] = (l_ptr[i] == T::MIN && scalar == -1) ? T.zero : l_ptr[i].remainder(scalar)
                {% else %}
                  out_ptr[i] = l_ptr[i].remainder(scalar)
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
                out_ptr[i] = (l_ptr[i] == T::MIN && scalar == -1) ? T.zero : l_ptr[i].remainder(scalar)
              {% else %}
                out_ptr[i] = l_ptr[i].remainder(scalar)
              {% end %}
              i += 1
            end
          end
        {% end %}
      rescue ex
        out_buf.release
        raise ex
      end

      PrimitiveArray(T).new(out_buf, len, src_valid.try(&.retain), left.data_type)
    end

    # ------------------------------------------------------------------
    # Bitwise Integer Kernels
    # ------------------------------------------------------------------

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
        out_buf = AlignedBuffer.allocate(len.to_i64 * sizeof(T), pool: pool, zero: false)
        out_ptr = out_buf.as_ptr(T)
        l_ptr = left.values_ptr
        r_ptr = right.values_ptr
        i = 0
        while i < len
          out_ptr[i] = l_ptr[i] & r_ptr[i]
          i += 1
        end
        out_valid = ValidityBitmap.combine(left.validity, right.validity, pool)
        PrimitiveArray(T).new(out_buf, len, out_valid, left.data_type)
      {% end %}
    end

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
        out_buf = AlignedBuffer.allocate(len.to_i64 * sizeof(T), pool: pool, zero: false)
        out_ptr = out_buf.as_ptr(T)
        l_ptr = left.values_ptr
        r_ptr = right.values_ptr
        i = 0
        while i < len
          out_ptr[i] = l_ptr[i] | r_ptr[i]
          i += 1
        end
        out_valid = ValidityBitmap.combine(left.validity, right.validity, pool)
        PrimitiveArray(T).new(out_buf, len, out_valid, left.data_type)
      {% end %}
    end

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
        out_buf = AlignedBuffer.allocate(len.to_i64 * sizeof(T), pool: pool, zero: false)
        out_ptr = out_buf.as_ptr(T)
        l_ptr = left.values_ptr
        r_ptr = right.values_ptr
        i = 0
        while i < len
          out_ptr[i] = l_ptr[i] ^ r_ptr[i]
          i += 1
        end
        out_valid = ValidityBitmap.combine(left.validity, right.validity, pool)
        PrimitiveArray(T).new(out_buf, len, out_valid, left.data_type)
      {% end %}
    end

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
          AlignedBuffer.allocate(len.to_i64 * sizeof(T), pool: pool, zero: false)
        rescue ex
          out_valid.try(&.release)
          raise ex
        end
        out_ptr = out_buf.as_ptr(T)
        l_ptr = left.values_ptr
        r_ptr = right.values_ptr

        begin
          i = 0
          while i < len
            if out_valid.nil? || out_valid.valid?(i)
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
        rescue ex
          out_buf.release
          out_valid.try(&.release)
          raise ex
        end

        PrimitiveArray(T).new(out_buf, len, out_valid, left.data_type)
      {% end %}
    end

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
          AlignedBuffer.allocate(len.to_i64 * sizeof(T), pool: pool, zero: false)
        rescue ex
          out_valid.try(&.release)
          raise ex
        end
        out_ptr = out_buf.as_ptr(T)
        l_ptr = left.values_ptr
        r_ptr = right.values_ptr

        begin
          i = 0
          while i < len
            if out_valid.nil? || out_valid.valid?(i)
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
        rescue ex
          out_buf.release
          out_valid.try(&.release)
          raise ex
        end

        PrimitiveArray(T).new(out_buf, len, out_valid, left.data_type)
      {% end %}
    end

    # ------------------------------------------------------------------
    # Decimal128 Arithmetic Kernels
    # ------------------------------------------------------------------

    def add(
      left : Decimal128Array,
      right : Decimal128Array,
      pool : MemoryPool = MemoryPool.default,
    ) : Decimal128Array
      decimal128_add_sub(left, right, subtract: false, pool: pool)
    end

    def sub(
      left : Decimal128Array,
      right : Decimal128Array,
      pool : MemoryPool = MemoryPool.default,
    ) : Decimal128Array
      decimal128_add_sub(left, right, subtract: true, pool: pool)
    end

    def neg(
      input : Decimal128Array,
      pool : MemoryPool = MemoryPool.default,
    ) : Decimal128Array
      len = input.length
      out_buf = AlignedBuffer.allocate(len.to_i64 * Decimal128Array::BYTE_WIDTH, pool: pool, zero: false)
      out_ptr = out_buf.as_ptr(Int128)
      src_ptr = input.values_ptr
      src_valid = input.validity

      begin
        i = 0
        while i < len
          if src_valid.nil? || src_valid.valid?(i)
            out_ptr[i] = -src_ptr[i]
          else
            out_ptr[i] = 0_i128
          end
          i += 1
        end
      rescue ex : OverflowError
        out_buf.release
        raise ArithmeticError.new("Decimal128 negation overflow: #{ex.message}")
      rescue ex
        out_buf.release
        raise ex
      end

      Decimal128Array.new(out_buf, len, src_valid.try(&.retain), input.data_type)
    end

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
      out_ptr = out_buf.as_ptr(Int128)
      l_ptr = left.values_ptr
      r_ptr = right.values_ptr

      begin
        i = 0
        while i < len
          if out_valid.nil? || out_valid.valid?(i)
            prod = l_ptr[i] * r_ptr[i]
            mag = prod < 0 ? (0_u128 &- prod.to_u128!) : prod.to_u128!
            raise ArithmeticError.new("Decimal128 multiplication overflow at row #{i}") if mag >= max_mag
            out_ptr[i] = prod
          else
            out_ptr[i] = 0_i128
          end
          i += 1
        end
      rescue ex : OverflowError
        out_buf.release
        out_valid.try(&.release)
        raise ArithmeticError.new("Decimal128 multiplication overflow: #{ex.message}")
      rescue ex
        out_buf.release
        out_valid.try(&.release)
        raise ex
      end

      Decimal128Array.new(out_buf, len, out_valid, out_dt)
    end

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
      out_ptr = out_buf.as_ptr(Int128)
      l_ptr = left.values_ptr
      r_ptr = right.values_ptr

      begin
        i = 0
        while i < len
          if out_valid.nil? || out_valid.valid?(i)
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
      rescue ex : OverflowError
        out_buf.release
        out_valid.try(&.release)
        raise ArithmeticError.new("Decimal128 division overflow: #{ex.message}")
      rescue ex
        out_buf.release
        out_valid.try(&.release)
        raise ex
      end

      Decimal128Array.new(out_buf, len, out_valid, out_dt)
    end

    private def decimal128_add_sub(
      left : Decimal128Array,
      right : Decimal128Array,
      subtract : Bool,
      pool : MemoryPool,
    ) : Decimal128Array
      check_same_length!(left, right)
      ls = left.scale.to_i32
      rs = right.scale.to_i32
      out_scale = Math.max(ls, rs)
      out_prec = Math.max(left.precision.to_i32, right.precision.to_i32)
      out_prec = Math.max(out_prec, out_scale) if out_scale > out_prec
      out_dt = DataType.decimal128(out_prec, out_scale)
      max_mag = Decimal128Array::POW10_U128[out_prec]

      l_mult = out_scale > ls ? Decimal128Array::POW10_U128[out_scale - ls].to_i128! : 1_i128
      r_mult = out_scale > rs ? Decimal128Array::POW10_U128[out_scale - rs].to_i128! : 1_i128

      len = left.length
      out_valid = ValidityBitmap.combine(left.validity, right.validity, pool)
      out_buf = begin
        AlignedBuffer.allocate(len.to_i64 * Decimal128Array::BYTE_WIDTH, pool: pool, zero: false)
      rescue ex
        out_valid.try(&.release)
        raise ex
      end
      out_ptr = out_buf.as_ptr(Int128)
      l_ptr = left.values_ptr
      r_ptr = right.values_ptr

      begin
        i = 0
        while i < len
          if out_valid.nil? || out_valid.valid?(i)
            lv = l_mult == 1_i128 ? l_ptr[i] : (l_ptr[i] * l_mult)
            rv = r_mult == 1_i128 ? r_ptr[i] : (r_ptr[i] * r_mult)
            res = subtract ? (lv - rv) : (lv + rv)
            mag = res < 0 ? (0_u128 &- res.to_u128!) : res.to_u128!
            raise ArithmeticError.new("Decimal128 overflow at row #{i}") if mag >= max_mag
            out_ptr[i] = res
          else
            out_ptr[i] = 0_i128
          end
          i += 1
        end
      rescue ex : OverflowError
        out_buf.release
        out_valid.try(&.release)
        raise ArithmeticError.new("Decimal128 overflow: #{ex.message}")
      rescue ex
        out_buf.release
        out_valid.try(&.release)
        raise ex
      end

      Decimal128Array.new(out_buf, len, out_valid, out_dt)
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
