require "arrow-array"

module Arrow
  module Kernels
    extend self

    # What happens to quotient or product digits beyond the result scale.
    enum DecimalRounding : UInt8
      # Drop them (toward zero), like Arrow C++ and integer division.
      Truncate
      # Round to nearest, ties away from zero.
      HalfAwayFromZero
    end

    # Result type of decimal addition and subtraction: the larger scale, and room for the
    # larger integer part plus a carry digit, capped at what the storage holds. Overflow
    # of a capped precision raises per row.
    #
    # This and the other decimal type rules take decimal types of any width and give
    # `Decimal128`, or `Decimal256` if either operand is one. Integer types count as
    # decimals of scale 0.
    def decimal_add_type(left : DataType, right : DataType) : DataType
      left, right, limit = decimal_operands(ArithmeticOp::Add, left, right)
      scale = Math.max(left.decimal_scale.to_i32, right.decimal_scale.to_i32)
      integer_digits = Math.max(integer_digits(left), integer_digits(right))
      wide_decimal_type(limit, integer_digits + scale + 1, scale)
    end

    # Result type of decimal multiplication: precision `p1 + p2`, scale `s1 + s2`,
    # which holds every product exactly.
    #
    # When the precision exceeds 38 (76 for `Decimal256`), it is capped (large products
    # raise). A scale above that limit is then reduced to what the integer digits leave,
    # but not below 6 (the rule of SQL Server and Spark), and products are rounded to it.
    # So are products of a scale above 127, the largest a type can have.
    def decimal_mul_type(left : DataType, right : DataType) : DataType
      left, right, limit = decimal_operands(ArithmeticOp::Mul, left, right)
      precision = left.decimal_precision.to_i32 + right.decimal_precision.to_i32
      scale = left.decimal_scale.to_i32 + right.decimal_scale.to_i32
      if scale < Int8::MIN
        raise ArithmeticError.new("Decimal multiplication scale #{scale} is below #{Int8::MIN}")
      end
      scale = Math.max(limit - (precision - scale), 6).clamp(..limit) if precision > limit && scale > limit
      wide_decimal_type(limit, precision, Math.min(scale, Int8::MAX.to_i32))
    end

    # Result type of decimal division, the rule of Arrow C++, Hive and Redshift:
    # scale `max(4, s1 + p2 - s2 + 1)`, precision `p1 - s1 + s2 + scale`.
    #
    # When that precision exceeds 38 (76 for `Decimal256`) it is capped and the scale
    # gives up digits for the integer part, down to at most 6 fractional digits (the
    # rule of SQL Server and Spark, where Arrow C++ raises).
    def decimal_div_type(left : DataType, right : DataType) : DataType
      left, right, limit = decimal_operands(ArithmeticOp::Div, left, right)
      s1 = left.decimal_scale.to_i32
      s2 = right.decimal_scale.to_i32
      scale = Math.max(4, s1 + right.decimal_precision.to_i32 - s2 + 1).clamp(..Int8::MAX.to_i32)
      integer_digits = left.decimal_precision.to_i32 - s1 + s2
      if integer_digits + scale > limit
        integer_digits = Math.max(integer_digits, 0)
        scale = Math.max(limit - integer_digits, Math.min(scale, 6))
      end
      wide_decimal_type(limit, integer_digits + scale, scale)
    end

    # Both types as decimals, and the digits their common storage holds.
    private def decimal_operands(op : ArithmeticOp, left : DataType, right : DataType) : {DataType, DataType, Int32}
      l = Decimal.type_of(left)
      r = Decimal.type_of(right)
      raise unsupported_operands(op, left, right) unless l && r
      {l, r, l.decimal256? || r.decimal256? ? 76 : 38}
    end

    private def wide_decimal_type(limit : Int32, precision : Int32, scale : Int32) : DataType
      precision = precision.clamp(1, limit)
      limit == 76 ? DataType.decimal256(precision, scale) : DataType.decimal128(precision, scale)
    end

    private def integer_digits(type : DataType) : Int32
      type.decimal_precision.to_i32 - type.decimal_scale.to_i32
    end

    # Element-wise checked `Decimal128` addition (aligning differing scales automatically).
    # The result type is `.decimal_add_type`.
    def add(
      left : Decimal128Array,
      right : Decimal128Array,
      pool : MemoryPool = MemoryPool.default,
    ) : Decimal128Array
      decimal128_add_sub(left, right, decimal_add_type(left.data_type, right.data_type), subtract: false, pool: pool)
    end

    # Element-wise checked `Decimal128` subtraction (aligning differing scales automatically).
    # The result type is `.decimal_add_type`.
    def sub(
      left : Decimal128Array,
      right : Decimal128Array,
      pool : MemoryPool = MemoryPool.default,
    ) : Decimal128Array
      decimal128_add_sub(left, right, decimal_add_type(left.data_type, right.data_type), subtract: true, pool: pool)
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
    ensure
      Arrow.keep_alive(input)
    end

    # Element-wise checked `Decimal128` multiplication into `.decimal_mul_type`.
    # Products are exact, except that a scale beyond 38 digits is reduced, rounding
    # half away from zero.
    def mul(
      left : Decimal128Array,
      right : Decimal128Array,
      pool : MemoryPool = MemoryPool.default,
    ) : Decimal128Array
      decimal128_mul(left, right, decimal_mul_type(left.data_type, right.data_type), DecimalRounding::HalfAwayFromZero, pool)
    end

    # Multiplies into the `Decimal128` type `result`.
    private def decimal128_mul(
      left : Decimal128Array, right : Decimal128Array, result : DataType, rounding : DecimalRounding, pool : MemoryPool,
    ) : Decimal128Array
      drop = left.scale.to_i32 + right.scale.to_i32 - result.decimal_scale.to_i32
      half_up = rounding.half_away_from_zero?
      decimal128_binary(left, right, result, "multiplication", pool, small_products: drop == 0) do |a, b, _|
        if drop == 0
          next a &* b if (a | b) >> 64 == 0
          hi, lo = u128_mul_wide(a, b)
          hi == 0 ? lo : nil
        elsif drop > 0
          hi, lo = u128_mul_wide(a, b)
          decimal128_drop_digits(hi, lo, drop, half_up)
        else
          hi, lo = u128_mul_wide(a, b)
          hi == 0 ? decimal128_add_digits(lo, -drop) : nil
        end
      end
    end

    # Element-wise checked `Decimal128` division (raises `ArithmeticError` on division by zero or overflow).
    # The quotient keeps the scale of `left` and is truncated toward zero; pass a result
    # type such as `.decimal_div_type` for more digits.
    def div(
      left : Decimal128Array,
      right : Decimal128Array,
      pool : MemoryPool = MemoryPool.default,
    ) : Decimal128Array
      precision = Math.max(left.precision.to_i32, right.precision.to_i32)
      decimal128_div(left, right, DataType.decimal128(precision, left.scale.to_i32), DecimalRounding::Truncate, pool)
    end

    # Divides into the `Decimal128` type `result`.
    private def decimal128_div(
      left : Decimal128Array, right : Decimal128Array, result : DataType, rounding : DecimalRounding, pool : MemoryPool,
    ) : Decimal128Array
      shift = result.decimal_scale.to_i32 - left.scale.to_i32 + right.scale.to_i32
      half_up = rounding.half_away_from_zero?
      # Largest dividend that can be scaled up within 128 bits.
      small = 0 <= shift <= 38 ? UInt128::MAX // Decimal128Array::POW10_U128[shift] : 0_u128
      multiplier = Decimal128Array::POW10_U128[shift.clamp(0, 38)]
      decimal128_binary(left, right, result, "division", pool) do |a, b, row|
        raise ArithmeticError.new("Decimal128 division by zero at row #{row}") if b == 0
        if 0 <= shift && a <= small
          scaled = a &* multiplier
          if (scaled | b) >> 64 == 0
            quotient = (scaled.to_u64! // b.to_u64!).to_u128!
          else
            quotient = scaled // b
          end
          half_up && (rest = scaled &- quotient &* b) >= b &- rest ? quotient + 1 : quotient
        else
          decimal128_scaled_div(a, b, shift, half_up)
        end
      end
    end

    # Runs the block on the magnitudes of every valid row; `nil` means overflow.
    @[AlwaysInline]
    private def decimal128_binary(
      left : Decimal128Array,
      right : Decimal128Array,
      result : DataType,
      name : String,
      pool : MemoryPool,
      small_products : Bool = false,
      & : UInt128, UInt128, Int32 -> UInt128?
    ) : Decimal128Array
      check_same_length!(left, right)
      max_mag = Decimal128Array::POW10_U128[result.decimal_precision]
      len = left.length
      out_valid = ValidityBitmap.combine(left.validity, right.validity, pool)
      out_buf : AlignedBuffer? = nil
      begin
        out_buf = AlignedBuffer.allocate(len.to_i64 * Decimal128Array::BYTE_WIDTH, pool: pool, zero: false)
        out_ptr = out_buf.as_ptr(Int128)
        l_ptr = left.to_slice.to_unsafe
        r_ptr = right.to_slice.to_unsafe
        i = 0
        while i < len
          if small_products && i & 1023 == 0 && (n = Math.min(1024, len - i)) &&
             decimal128_small_products(l_ptr + i, r_ptr + i, out_ptr + i, n, max_mag)
            if out_valid
              n.times { |j| out_ptr[i &+ j] = 0_i128 unless out_valid.valid?(i &+ j) }
            end
            i &+= n
            next
          end
          if out_valid.nil? || out_valid.valid?(i)
            l = l_ptr[i]
            r = r_ptr[i]
            magnitude = yield decimal128_magnitude(l), decimal128_magnitude(r), i
            if magnitude.nil? || magnitude >= max_mag
              raise ArithmeticError.new("Decimal128 #{name} overflow at row #{i}: the result does not fit #{result}")
            end
            value = magnitude.to_i128!
            out_ptr[i] = (l < 0) ^ (r < 0) ? 0_i128 &- value : value
          else
            out_ptr[i] = 0_i128
          end
          i &+= 1
        end
        Decimal128Array.new(out_buf, len, out_valid, result)
      rescue ex
        out_buf.try(&.release)
        out_valid.try(&.release)
        raise ex
      end
    ensure
      Arrow.keep_alive(left, right)
    end

    # Multiplies rows whose factors fit 64 bits without branches; returns `false` if
    # any factor (null or not) is larger or any product reaches *max_mag*.
    private def decimal128_small_products(
      left : Pointer(Int128),
      right : Pointer(Int128),
      target : Pointer(Int128),
      len : Int32,
      max_mag : UInt128,
    ) : Bool
      bias = max_mag &- 1
      span = bias &* 2
      bad = 0_u8
      i = 0
      while i < len
        l = left[i]
        r = right[i]
        l64 = l.to_i64!.to_i128!
        r64 = r.to_i64!.to_i128!
        res = l64 &* r64
        target[i] = res
        bad |= ((l ^ l64) | (r ^ r64)) != 0 ? 1_u8 : 0_u8
        bad |= res.to_u128! &+ bias > span ? 1_u8 : 0_u8
        i &+= 1
      end
      bad == 0
    end

    @[AlwaysInline]
    private def decimal128_magnitude(value : Int128) : UInt128
      value < 0 ? 0_u128 &- value.to_u128! : value.to_u128!
    end

    private def decimal128_add_sub(
      left : Decimal128Array,
      right : Decimal128Array,
      result : DataType,
      subtract : Bool,
      pool : MemoryPool,
    ) : Decimal128Array
      check_same_length!(left, right)
      max_mag = Decimal128Array::POW10_U128[result.decimal_precision]
      l_diff = result.decimal_scale.to_i32 - left.scale.to_i32
      r_diff = result.decimal_scale.to_i32 - right.scale.to_i32

      len = left.length
      out_valid = ValidityBitmap.combine(left.validity, right.validity, pool)
      out_buf : AlignedBuffer? = nil
      begin
        out_buf = AlignedBuffer.allocate(len.to_i64 * Decimal128Array::BYTE_WIDTH, pool: pool, zero: false)
        out_ptr = out_buf.as_ptr(Int128)
        l_ptr = left.to_slice.to_unsafe
        r_ptr = right.to_slice.to_unsafe

        if l_diff == 0 && r_diff == 0
          # Compute every row, then look for overflow only if some row reported one.
          ok = subtract ? decimal128_same_scale(l_ptr, r_ptr, out_ptr, len, max_mag, true) : decimal128_same_scale(l_ptr, r_ptr, out_ptr, len, max_mag, false)
        else
          ok = false
        end
        if !ok || out_valid
          i = 0
          while i < len
            if out_valid && out_valid.null?(i)
              out_ptr[i] = 0_i128
            elsif !ok
              l = decimal128_rescale_up(l_ptr[i], l_diff)
              r = decimal128_rescale_up(r_ptr[i], r_diff)
              sum = l && r ? (subtract ? l &- r : l &+ r) : nil
              # Both sides are below 2^127, so a wrapped sum has the wrong sign.
              if sum.nil? || decimal128_wrapped?(l.not_nil!, r.not_nil!, sum, subtract) || decimal128_magnitude(sum) >= max_mag
                raise ArithmeticError.new("Decimal128 overflow at row #{i}: the result does not fit #{result}")
              end
              out_ptr[i] = sum
            end
            i &+= 1
          end
        end
        Decimal128Array.new(out_buf, len, out_valid, result)
      rescue ex
        out_buf.try(&.release)
        out_valid.try(&.release)
        raise ex
      end
    ensure
      Arrow.keep_alive(left, right)
    end

    # Branch-free loop; returns `false` if any row (null or not) left the valid range.
    @[AlwaysInline]
    private def decimal128_same_scale(
      left : Pointer(Int128),
      right : Pointer(Int128),
      target : Pointer(Int128),
      len : Int32,
      max_mag : UInt128,
      subtract : Bool,
    ) : Bool
      bias = max_mag &- 1
      span = bias &* 2
      bad = 0_u8
      i = 0
      while i < len
        l = left[i]
        r = right[i]
        res = subtract ? l &- r : l &+ r
        target[i] = res
        bad |= res.to_u128! &+ bias > span ? 1_u8 : 0_u8
        bad |= decimal128_wrapped?(l, r, res, subtract) ? 1_u8 : 0_u8
        i &+= 1
      end
      bad == 0
    end

    @[AlwaysInline]
    private def decimal128_wrapped?(l : Int128, r : Int128, res : Int128, subtract : Bool) : Bool
      ((l ^ res) & (subtract ? l ^ r : r ^ res)) < 0
    end

    # `value * 10^digits`, or `nil` if that overflows.
    @[AlwaysInline]
    private def decimal128_rescale_up(value : Int128, digits : Int32) : Int128?
      return value if digits == 0 || value == 0
      magnitude = decimal128_add_digits(decimal128_magnitude(value), digits)
      return nil if magnitude.nil? || magnitude > Int128::MAX.to_u128!
      value < 0 ? 0_i128 &- magnitude.to_i128! : magnitude.to_i128!
    end

    @[AlwaysInline]
    private def decimal128_add_digits(magnitude : UInt128, digits : Int32) : UInt128?
      return magnitude if magnitude == 0
      return nil if digits > 38
      hi, lo = u128_mul_wide(magnitude, Decimal128Array::POW10_U128[digits])
      hi == 0 ? lo : nil
    end

    # `(hi:lo) / 10^digits`, or `nil` if the quotient exceeds 128 bits.
    private def decimal128_drop_digits(hi : UInt128, lo : UInt128, digits : Int32, half_up : Bool) : UInt128?
      return 0_u128 if digits > 76 # the product of two Int128 is below 5 * 10^76
      if digits > 38
        # Splitting keeps rounding exact: only the remainder of the last step can
        # reach half of its divisor.
        unit = Decimal128Array::POW10_U128[38]
        q_hi, rest = hi.divmod(unit)
        lo, _ = u256_divmod_u128(rest, lo, unit)
        hi = q_hi
        digits -= 38
      end
      unit = Decimal128Array::POW10_U128[digits]
      return nil if hi >= unit
      quotient, rest = u256_divmod_u128(hi, lo, unit)
      half_up && rest >= unit &- rest ? quotient &+ 1 : quotient
    end

    # `a * 10^shift / b` for any shift, or `nil` if it exceeds 128 bits.
    private def decimal128_scaled_div(a : UInt128, b : UInt128, shift : Int32, half_up : Bool) : UInt128?
      return 0_u128 if a == 0
      if shift < 0
        # A divisor beyond 128 bits is more than twice any dividend.
        divisor = decimal128_add_digits(b, -shift)
        return 0_u128 if divisor.nil?
        quotient, rest = a.divmod(divisor)
        return half_up && rest >= divisor &- rest ? quotient &+ 1 : quotient
      end
      hi, lo = u128_mul_wide(a, Decimal128Array::POW10_U128[Math.min(shift, 38)])
      return nil if hi >= b
      quotient, rest = u256_divmod_u128(hi, lo, b)
      if shift > 38
        # Continue the long division with the remaining digits.
        more = shift - 38
        return nil if more > 38 # the quotient would be at least 10^39
        quotient = decimal128_add_digits(quotient, more) || return nil
        hi, lo = u128_mul_wide(rest, Decimal128Array::POW10_U128[more])
        digits, rest = u256_divmod_u128(hi, lo, b)
        return nil if quotient > UInt128::MAX - digits
        quotient &+= digits
      end
      half_up && rest >= b &- rest ? quotient &+ 1 : quotient
    end

    # Exact 128-bit x 128-bit -> (hi : UInt128, lo : UInt128).
    @[AlwaysInline]
    private def u128_mul_wide(a : UInt128, b : UInt128) : {UInt128, UInt128}
      mask = 0xFFFF_FFFF_FFFF_FFFF_u128
      a_lo = a & mask
      a_hi = a >> 64
      b_lo = b & mask
      b_hi = b >> 64

      p0 = a_lo &* b_lo
      p1 = a_lo &* b_hi
      p2 = a_hi &* b_lo
      p3 = a_hi &* b_hi

      mid = (p0 >> 64) &+ (p1 & mask) &+ (p2 & mask)
      lo = (p0 & mask) | (mid << 64)
      hi = p3 &+ (p1 >> 64) &+ (p2 >> 64) &+ (mid >> 64)
      {hi, lo}
    end

    # Exact 256-bit / 128-bit division; requires `hi < d`, so the quotient fits.
    private def u256_divmod_u128(hi : UInt128, lo : UInt128, d : UInt128) : {UInt128, UInt128}
      return lo.divmod(d) if hi == 0
      # Schoolbook division with two 64-bit quotient digits (Knuth's algorithm D).
      norm = d.leading_zeros_count.to_i32
      d <<= norm
      hi = norm == 0 ? hi : (hi << norm) | (lo >> (128 - norm))
      lo <<= norm
      top, hi = u192_div_digit(hi, lo >> 64, d)
      low, hi = u192_div_digit(hi, lo & UInt64::MAX, d)
      {(top << 64) | low, hi >> norm}
    end

    # One quotient digit of `(rest * 2^64 + digit) / d` for a normalized `d > rest`.
    @[AlwaysInline]
    private def u192_div_digit(rest : UInt128, digit : UInt128, d : UInt128) : {UInt128, UInt128}
      d_hi = d >> 64
      d_lo = d & UInt64::MAX
      q, r = rest.divmod(d_hi)
      while q >> 64 != 0 || q &* d_lo > ((r << 64) | digit)
        q &-= 1
        r &+= d_hi
        break if r >> 64 != 0
      end
      {q, (rest << 64) &+ digit &- q &* d}
    end
  end
end
