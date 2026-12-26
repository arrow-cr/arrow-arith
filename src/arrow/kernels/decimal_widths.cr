require "./decimal"

module Arrow
  module Kernels
    extend self

    # Element-wise multiplication of decimal columns of any width into the decimal type
    # `result`, whose storage the column returned has. Raises `Arrow::ArithmeticError` if a
    # product does not fit its precision.
    def mul(
      left : ColumnArray,
      right : ColumnArray,
      result : DataType,
      rounding : DecimalRounding = DecimalRounding::HalfAwayFromZero,
      pool : MemoryPool = MemoryPool.default,
    ) : ColumnArray
      decimal_kernel(ArithmeticOp::Mul, left, right, result, rounding, pool)
    end

    # Element-wise division of decimal columns of any width into the decimal type
    # `result`, computed exactly before digits beyond its scale are dropped or rounded.
    #
    # ```
    # type = Arrow::Kernels.decimal_div_type(price.data_type, count.data_type)
    # mean = Arrow::Kernels.div(price, count, type, pool: pool).as(Arrow::Decimal128Array)
    # ```
    def div(
      left : ColumnArray,
      right : ColumnArray,
      result : DataType,
      rounding : DecimalRounding = DecimalRounding::Truncate,
      pool : MemoryPool = MemoryPool.default,
    ) : ColumnArray
      decimal_kernel(ArithmeticOp::Div, left, right, result, rounding, pool)
    end

    private def decimal_kernel(
      op : ArithmeticOp, left : ColumnArray, right : ColumnArray, result : DataType, rounding : DecimalRounding, pool : MemoryPool,
    ) : ColumnArray
      check_same_length!(left, right)
      decimal_operands(op, plain_type(left.data_type), plain_type(right.data_type))
      raise TypeError.new("Decimal #{op.to_s.downcase} cannot give #{result}") unless result.decimal?
      with_plain(left, right, pool) { |l, r| decimal_arithmetic(op, l, r, result, rounding, pool) }
    end

    # Decimal arithmetic whose result keeps the storage width of its operands, with as
    # many digits as that holds.
    private def decimal_arithmetic(op : ArithmeticOp, left : ColumnArray, right : ColumnArray, pool : MemoryPool) : ColumnArray
      l = left.data_type
      r = right.data_type
      like = l.decimal? ? l : r
      limit = Decimal.max_precision(like)
      precision, scale = case op
                         in .add?, .sub?
                           type = decimal_add_type(l, r)
                           {type.decimal_precision.to_i32, type.decimal_scale.to_i32}
                         in .mul?
                           type = decimal_mul_type(l, r)
                           {type.decimal_precision.to_i32, type.decimal_scale.to_i32}
                         in .div?
                           l, r, _ = decimal_operands(op, l, r)
                           {Math.max(l.decimal_precision, r.decimal_precision).to_i32, l.decimal_scale.to_i32}
                         in .rem?
                           raise unsupported_operands(op, l, r)
                         end
      result = Decimal.type_like(like, Math.min(precision, limit), scale)
      decimal_arithmetic(op, left, right, result, default_rounding(op), pool)
    end

    private def default_rounding(op : ArithmeticOp) : DecimalRounding
      op.mul? ? DecimalRounding::HalfAwayFromZero : DecimalRounding::Truncate
    end

    # Computes in 128 bits, or in 256 if any side needs them, and stores as `result`.
    private def decimal_arithmetic(
      op : ArithmeticOp, left : ColumnArray, right : ColumnArray, result : DataType, rounding : DecimalRounding, pool : MemoryPool,
    ) : ColumnArray
      wide = {left.data_type, right.data_type, result}.any?(&.decimal256?)
      l : ColumnArray? = nil
      r : ColumnArray? = nil
      output : Decimal128Array | Int256Array | Nil = nil
      begin
        if wide
          l = Decimal.to_decimal256(left, pool)
          r = Decimal.to_decimal256(right, pool)
          type = DataType.decimal256(result.decimal_precision, result.decimal_scale)
          output = decimal256_arithmetic(op, l, r, type, rounding, pool)
        else
          l = Decimal.to_decimal128(left, pool)
          r = Decimal.to_decimal128(right, pool)
          type = DataType.decimal128(result.decimal_precision, result.decimal_scale)
          output = case op
                   in .add? then decimal128_add_sub(l, r, type, subtract: false, pool: pool)
                   in .sub? then decimal128_add_sub(l, r, type, subtract: true, pool: pool)
                   in .mul? then decimal128_mul(l, r, type, rounding, pool)
                   in .div? then decimal128_div(l, r, type, rounding, pool)
                   in .rem? then raise unsupported_operands(op, left.data_type, right.data_type)
                   end
        end
        return output.retain if output.data_type == result
        Decimal.to_storage(output, result, pool) do |row, value|
          raise ArithmeticError.new("Decimal overflow at row #{row}: #{value} does not fit #{result}")
        end
      ensure
        output.try(&.release)
        r.try(&.release)
        l.try(&.release)
      end
    end

    private def decimal256_arithmetic(
      op : ArithmeticOp, left : Int256Array, right : Int256Array, result : DataType, rounding : DecimalRounding, pool : MemoryPool,
    ) : Int256Array
      s1 = left.data_type.decimal_scale.to_i32
      s2 = right.data_type.decimal_scale.to_i32
      scale = result.decimal_scale.to_i32
      half_up = rounding.half_away_from_zero?
      case op
      in .add?, .sub?
        l_shift = scale - s1
        r_shift = scale - s2
        subtract = op.sub?
        decimal256_rows(left, right, result, pool) do |a, b, _|
          l = a.rescale(l_shift)
          r = b.rescale(r_shift)
          next nil unless l && r
          sum = subtract ? l &- r : l &+ r
          wrapped = l.negative? == (r.negative? ^ subtract) && sum.negative? != l.negative?
          wrapped ? nil : sum
        end
      in .mul?
        shift = scale - s1 - s2
        decimal256_rows(left, right, result, pool) { |a, b, _| a.mul_pow10(b, shift, half_up) }
      in .div?
        shift = scale - s1 + s2
        decimal256_rows(left, right, result, pool) do |a, b, row|
          raise ArithmeticError.new("Decimal256 division by zero at row #{row}") if b.zero?
          a.div_pow10(b, shift, half_up)
        end
      in .rem?
        raise unsupported_operands(op, left.data_type, right.data_type)
      end
    end

    # Runs the block on every valid row; nil or too many digits mean overflow.
    private def decimal256_rows(
      left : Int256Array, right : Int256Array, result : DataType, pool : MemoryPool, & : Int256, Int256, Int32 -> Int256?
    ) : Int256Array
      limit = Int256.pow10(result.decimal_precision)
      least = limit.wrapping_negate
      validity = ValidityBitmap.combine(left.validity, right.validity, pool)
      primitive_result(Int256, result, left.length, validity, pool) do |target|
        l = left.values_ptr
        r = right.values_ptr
        each_valid_row(target, left.length, validity) do |i|
          value = yield l[i], r[i], i
          if value.nil? || value >= limit || value <= least
            raise ArithmeticError.new("Decimal256 overflow at row #{i}: the result does not fit #{result}")
          end
          value
        end
      end
    ensure
      Arrow.keep_alive(left, right)
    end

    # A decimal column and a raw scalar: unscaled for sums, a plain factor or divisor otherwise.
    private def decimal_scalar_arithmetic(
      op : ArithmeticOp, array : PrimitiveArray(T), scalar : T, scalar_left : Bool, pool : MemoryPool,
    ) : PrimitiveArray(T) forall T
      type = array.data_type
      if op.rem? || (op.div? && scalar_left)
        raise TypeError.new("#{op} with a raw scalar#{scalar_left ? " dividend" : ""} is not defined for #{type}")
      end
      limit = {% if T == Int256 %} Int256.pow10(type.decimal_precision) {% else %} Decimal128Array::POW10_U128[type.decimal_precision].to_i128! {% end %}
      factor = {% if T == Int256 %} scalar {% else %} scalar.to_i128 {% end %}
      least = limit.class.zero &- limit
      len = array.length
      validity = array.validity.try(&.retain)
      primitive_result(T, type, len, validity, pool) do |target|
        check_scalar_divisor(scalar, len, validity, "Division") if op.div?
        source = array.values_ptr
        each_valid_row(target, len, validity) do |i|
          value = {% if T == Int256 %} source[i] {% else %} source[i].to_i128 {% end %}
          begin
            case op
            when .add? then value += factor
            when .sub? then value = scalar_left ? factor - value : value - factor
            when .mul? then value *= factor
            else            value = value.tdiv(factor)
            end
          rescue OverflowError
            value = limit
          end
          if value >= limit || value <= least
            raise ArithmeticError.new("Decimal overflow at row #{i}: the result does not fit #{type}")
          end
          {% if T == Int256 %} value {% elsif T == Int32 %} value.to_i32! {% else %} value.to_i64! {% end %}
        end
      end
    end
  end
end
