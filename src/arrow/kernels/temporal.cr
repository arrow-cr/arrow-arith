require "arrow-array"

module Arrow
  module Kernels
    extend self

    # Operators of `Kernels.arithmetic`.
    enum ArithmeticOp : UInt8
      Add
      Sub
      Mul
      Div
      Rem
    end

    # Returns the result type of `arithmetic(op, left, right)`, or raises
    # `Arrow::TypeError` if the operator is not defined for these types.
    #
    # | Operation | Result |
    # |---|---|
    # | same integer or float type, any operator | that type |
    # | decimals of any width `+ - * /`, also with an integer type | see `.decimal_add_type`, `.decimal_mul_type`, `.decimal_div_type` |
    # | a decimal and a float type, any operator | `Float64`, from the nearest `Float64` of each value |
    # | differences of timestamps and dates | `Duration` in the finer unit |
    # | `Timestamp ± Duration`, `Duration + Timestamp` | `Timestamp` in the finer unit, keeping the time zone |
    # | `Date32 ± Duration`, `Date64 ± Duration`, `Duration + Date` | `Timestamp`, at least in seconds (milliseconds for `Date64`) |
    # | `Time32`/`Time64` `- Time32`/`Time64` | `Duration` in the finer unit |
    # | `Time32`/`Time64` `± Duration`, `Duration + Time` | `Time32` or `Time64` in the finer unit; leaving the day raises |
    # | `Duration ± Duration`, `Duration % Duration` | `Duration` in the finer unit |
    # | `Duration * Integer`, `Integer * Duration`, `Duration / Integer` | `Duration` |
    # | `Duration / Duration` | `Float64` |
    #
    # Dates count in their own unit here: `Date32` in seconds, `Date64` in milliseconds.
    # Timestamps with and without a time zone do not mix: their difference would
    # depend on the zone the naive one was meant in. `Dictionary` and `RunEndEncoded`
    # columns count as columns of their values.
    def arithmetic_result_type(op : ArithmeticOp, left : DataType, right : DataType) : DataType
      left = plain_type(left)
      right = plain_type(right)
      if (left.decimal? && right.float?) || (left.float? && right.decimal?)
        DataType.float64
      elsif left.decimal? || right.decimal?
        case op
        in .add?, .sub? then decimal_add_type(left, right)
        in .mul?        then decimal_mul_type(left, right)
        in .div?        then decimal_div_type(left, right)
        in .rem?        then raise unsupported_operands(op, left, right)
        end
      elsif left.temporal? || right.temporal?
        temporal_result_type(op, left, right)
      elsif left == right && (left.integer? || left.float?)
        left
      else
        raise unsupported_operands(op, left, right)
      end
    end

    # Element-wise arithmetic on arrays whose types are only known at runtime,
    # following `.arithmetic_result_type`. Null if either side is null.
    #
    # Raises `Arrow::ArithmeticError` on integer, decimal and temporal overflow
    # (including a unit conversion that does not fit) and on integer or decimal
    # division by zero. Operands of different units are converted exactly. A
    # `ConstantArray`, `DictionaryArray`, or `RunEndEncodedArray` is written out first.
    #
    # ```
    # a = Arrow::Int32Array.new(days_a, n, nil, Arrow::DataType.date32)
    # b = Arrow::Int32Array.new(days_b, n, nil, Arrow::DataType.date32)
    # diff = Arrow::Kernels.arithmetic(Arrow::Kernels::ArithmeticOp::Sub, a, b)
    # diff.data_type # => Duration(Second)
    # ```
    def arithmetic(
      op : ArithmeticOp,
      left : ColumnArray,
      right : ColumnArray,
      pool : MemoryPool = MemoryPool.default,
    ) : ColumnArray
      result = arithmetic_result_type(op, left.data_type, right.data_type)
      check_same_length!(left, right)
      if encoded_values(left) || encoded_values(right)
        return with_plain(left, right, pool) { |l, r| arithmetic(op, l, r, pool) }
      end
      return decimal_arithmetic(op, left, right, result, default_rounding(op), pool) if result.decimal?
      return float64_arithmetic(op, left, right, pool) if left.data_type.decimal? || right.data_type.decimal?
      return temporal_arithmetic(op, left, right, result, pool) if left.data_type.temporal? || right.data_type.temporal?

      {% begin %}
        case {left, right}
        {% for t in %w(Int8 Int16 Int32 Int64 UInt8 UInt16 UInt32 UInt64 Float16 Float32 Float64) %}
          when { {{t.id}}Array, {{t.id}}Array }
            case op
            in .add? then {{ t.starts_with?("Float") ? "add".id : "add_checked".id }}(left.as({{t.id}}Array), right.as({{t.id}}Array), pool)
            in .sub? then {{ t.starts_with?("Float") ? "sub".id : "sub_checked".id }}(left.as({{t.id}}Array), right.as({{t.id}}Array), pool)
            in .mul? then {{ t.starts_with?("Float") ? "mul".id : "mul_checked".id }}(left.as({{t.id}}Array), right.as({{t.id}}Array), pool)
            in .div? then div(left.as({{t.id}}Array), right.as({{t.id}}Array), pool)
            in .rem? then rem(left.as({{t.id}}Array), right.as({{t.id}}Array), pool)
            end
        {% end %}
        else
          raise unsupported_operands(op, left.data_type, right.data_type)
        end
      {% end %}
    end

    # Both operands are rounded to `Float64` first.
    private def float64_arithmetic(op : ArithmeticOp, left : ColumnArray, right : ColumnArray, pool : MemoryPool) : ColumnArray
      converted = Handles.new
      begin
        l = converted.add(Decimal.to_float64(left, pool))
        plain_arithmetic(op, l, converted.add(Decimal.to_float64(right, pool)), false, pool)
      ensure
        converted.release
      end
    end

    # Operands become `Int64` ticks of a common unit, then integer arithmetic applies.
    private def temporal_arithmetic(op : ArithmeticOp, left : ColumnArray, right : ColumnArray, result : DataType, pool : MemoryPool) : ColumnArray
      with_common_ticks(left, right, pool) do |l, r|
        next tick_ratio(l, r, pool) if result.kind.float64?
        ticks = plain_arithmetic(op, l, r, true, pool)
        if result.kind.time32?
          begin
            next narrow_time(ticks, result, pool)
          ensure
            ticks.release
          end
        end
        label_ticks(ticks, result)
      end
    end

    # Yields the ticks of both columns in the finer of their units, as plain integers.
    private def with_common_ticks(left : ColumnArray, right : ColumnArray, pool : MemoryPool, & : Int64Array, Int64Array -> C) : C forall C
      unit = [left.data_type, right.data_type].compact_map { |type| tick_unit(type) }.max_by(&.value)
      left_ticks = to_ticks(left, unit, pool)
      begin
        right_ticks = to_ticks(right, unit, pool)
        begin
          yield left_ticks, right_ticks
        ensure
          right_ticks.release
        end
      ensure
        left_ticks.release
      end
    end

    # Puts the logical type on freshly computed ticks, taking their buffers over.
    private def label_ticks(ticks : PrimitiveArray(T), result : DataType) : PrimitiveArray(T) forall T
      labelled = PrimitiveArray(T).new(ticks.values, ticks.length, ticks.validity, result)
      check_time_of_day(labelled) if result.time?
      labelled
    end

    private def narrow_time(ticks : Int64Array, result : DataType, pool : MemoryPool) : Int32Array
      times = primitive_result(Int32, result, ticks.length, ticks.validity.try(&.retain), pool) do |target|
        source = ticks.values_ptr
        # Values outside Int32 are outside the day as well.
        each_row(ticks.length) { |i| target[i] = source[i].clamp(-1_i64, Int32::MAX.to_i64).to_i32! }
      end
      check_time_of_day(times)
      times
    ensure
      Arrow.keep_alive(ticks)
    end

    # Releases *times* and raises if a valid one is not a time of day.
    private def check_time_of_day(times : PrimitiveArray(T)) : Nil forall T
      {% if T == Int32 || T == Int64 %}
        type = times.data_type
        limit = 86_400_i64 * tick_factor(TimeUnit::Second, type.time_unit.not_nil!)
        values = times.values_ptr
        outside = false
        each_row(times.length) { |i| outside |= values[i] < 0 || values[i] >= limit }
        return unless outside
        times.length.times do |row|
          next if times.null?(row) || 0 <= values[row] < limit
          value = values[row]
          times.release
          raise ArithmeticError.new("#{value} at row #{row} is outside the range [0, #{limit}) of #{type}")
        end
      {% end %}
    ensure
      Arrow.keep_alive(times)
    end

    private def tick_ratio(left : Int64Array, right : Int64Array, pool : MemoryPool) : Float64Array
      len = left.length
      buffer = AlignedBuffer.allocate(len.to_i64 * sizeof(Float64), pool: pool, zero: false)
      validity : ValidityBitmap? = nil
      begin
        ratios = buffer.as_ptr(Float64)
        l = left.values_ptr
        r = right.values_ptr
        len.times { |i| ratios[i] = l[i].to_f64 / r[i].to_f64 }
        validity = ValidityBitmap.combine(left.validity, right.validity, pool)
        Float64Array.new(buffer, len, validity)
      rescue ex
        validity.try(&.release)
        buffer.release
        raise ex
      end
    ensure
      Arrow.keep_alive(left, right)
    end

    # Ticks of a temporal column in `unit` as plain integers; integers are only widened.
    private def to_ticks(column : ColumnArray, unit : TimeUnit, pool : MemoryPool) : Int64Array
      array = column.as(ColumnArray)
      type = array.data_type
      if from = tick_unit(type)
        factor = tick_factor(from, unit)
        factor *= 86_400 if type.kind.date32?
        return convert_ticks(array, factor, type, unit, pool) if array.is_a?(Int32Array)
        ticks = array.as(Int64Array)
        return convert_ticks(ticks, factor, type, unit, pool) unless factor == 1
        return plain_ticks(ticks)
      end
      case array
      when Int64Array  then plain_ticks(array)
      when Int8Array   then convert_ticks(array, 1_i64, type, unit, pool)
      when Int16Array  then convert_ticks(array, 1_i64, type, unit, pool)
      when Int32Array  then convert_ticks(array, 1_i64, type, unit, pool)
      when UInt8Array  then convert_ticks(array, 1_i64, type, unit, pool)
      when UInt16Array then convert_ticks(array, 1_i64, type, unit, pool)
      when UInt32Array then convert_ticks(array, 1_i64, type, unit, pool)
      when UInt64Array then convert_ticks(array, 1_i64, type, unit, pool)
      else                  raise TypeError.new("Expected an integer array, got #{type}")
      end
    end

    # The same ticks without their logical type; the caller releases them.
    private def plain_ticks(array : Int64Array) : Int64Array
      ticks = array.retain
      Int64Array.new(ticks.values, ticks.length, ticks.validity)
    end

    # Multiplies every valid value by `factor`, raising if it leaves the `Int64` range.
    private def convert_ticks(array : PrimitiveArray(T), factor : Int64, type : DataType, unit : TimeUnit, pool : MemoryPool) : Int64Array forall T
      len = array.length
      buffer = AlignedBuffer.allocate(len.to_i64 * sizeof(Int64), pool: pool, zero: false)
      begin
        ticks = buffer.as_ptr(Int64)
        values = array.values_ptr
        overflow = false
        limit = (Int64::MAX // factor).to_i128
        i = 0
        while i < len
          value = values[i]
          {% if T == UInt64 %}
            overflow |= value > limit.to_u64!
          {% else %}
            overflow |= value > limit.to_i64! || value < -limit.to_i64!
          {% end %}
          ticks[i] = value.to_i64! &* factor
          i &+= 1
        end
        if overflow
          len.times do |row|
            next if array.null?(row)
            exact = values[row].to_i128 * factor
            unless Int64::MIN <= exact <= Int64::MAX
              raise ArithmeticError.new("#{values[row]} at row #{row} of #{type} does not fit 64-bit ticks in #{unit.to_s.downcase}s")
            end
          end
        end
        validity = array.validity.try(&.retain)
        Int64Array.new(buffer, len, validity)
      rescue ex
        buffer.release
        raise ex
      end
    ensure
      Arrow.keep_alive(array)
    end

    # Runs an integer kernel on temporal columns: brings them to a common unit,
    # yields them as plain integers and labels the outcome with the result type.
    private def on_ticks(
      op : ArithmeticOp,
      left : PrimitiveArray(T),
      right : PrimitiveArray(T),
      pool : MemoryPool,
      & : PrimitiveArray(T), PrimitiveArray(T) -> PrimitiveArray(T)
    ) : PrimitiveArray(T) forall T
      result = typed_temporal_result(op, left.data_type, right.data_type)
      unless result.primitive_byte_width == sizeof(T)
        raise TypeError.new(
          "#{left.data_type} #{op.to_s.downcase} #{right.data_type} gives #{result}: use Kernels.arithmetic"
        )
      end
      if left.is_a?(Int64Array) && right.is_a?(Int64Array)
        with_common_ticks(left, right, pool) { |l, r| label_ticks(yield(l, r), result) }
      else
        # Dates or times with plain integers of 32 bits: the integers are ticks already.
        label_ticks(yield(left, right), result)
      end
    end

    # Result type of the kernels that return their operands' physical type. Unlike
    # `arithmetic_result_type` they take raw integers as ticks or days.
    private def typed_temporal_result(op : ArithmeticOp, left : DataType, right : DataType) : DataType
      if left.temporal? && right.temporal?
        result = temporal_result_type(op, left, right)
        return result.kind.float64? ? DataType.int64 : result
      end
      type = left.temporal? ? left : right
      allowed = case op
                in .add?        then true
                in .sub?        then left.temporal?
                in .mul?        then type.kind.duration?
                in .div?, .rem? then left.kind.duration?
                end
      raise unsupported_operands(op, left, right) unless allowed && tick_unit(type) && (left.integer? || right.integer?)
      # A `Date64` holds whole days, which milliseconds added to it need not be.
      type.kind.date64? ? DataType.timestamp(TimeUnit::Millisecond) : type
    end

    private def temporal_scalar_type(op : ArithmeticOp, type : DataType, scalar_left : Bool) : DataType
      return type if scalar_left && op.sub? && type.kind.duration?
      scalar_left ? typed_temporal_result(op, DataType.int64, type) : typed_temporal_result(op, type, DataType.int64)
    end

    private def temporal_result_type(op : ArithmeticOp, left : DataType, right : DataType) : DataType
      return time_result_type(op, left, right) if left.time? || right.time?
      left_time = left.kind.timestamp? || left.date?
      right_time = right.kind.timestamp? || right.date?
      left_unit = tick_unit(left)
      right_unit = tick_unit(right)
      if left_unit && right_unit
        unit = Math.max(left_unit, right_unit)
        if left_time && right_time
          return DataType.duration(unit) if op.sub? && check_same_zone_kind(op, left, right)
        elsif left_time
          return DataType.timestamp(unit, left.timezone) if op.add? || op.sub?
        elsif right_time
          return DataType.timestamp(unit, right.timezone) if op.add?
        else
          return DataType.duration(unit) if op.add? || op.sub? || op.rem?
          return DataType.float64 if op.div?
        end
      elsif left.kind.duration? && right.integer?
        return left if op.mul? || op.div?
      elsif right.kind.duration? && left.integer?
        return right if op.mul?
      end
      raise unsupported_operands(op, left, right)
    end

    # Times of day only differ from each other and move by durations.
    private def time_result_type(op : ArithmeticOp, left : DataType, right : DataType) : DataType
      left_unit = tick_unit(left)
      right_unit = tick_unit(right)
      if left_unit && right_unit
        unit = Math.max(left_unit, right_unit)
        return DataType.duration(unit) if left.time? && right.time? && op.sub?
        return DataType.time(unit) if left.time? && right.kind.duration? && (op.add? || op.sub?)
        return DataType.time(unit) if left.kind.duration? && right.time? && op.add?
      end
      raise unsupported_operands(op, left, right)
    end

    private def check_same_zone_kind(op : ArithmeticOp, left : DataType, right : DataType) : Bool
      return true if left.timezone.nil? == right.timezone.nil?
      raise TypeError.new("Cannot #{op.to_s.downcase} #{left} and #{right}: only one of them has a time zone")
    end

    private def unsupported_operands(op : ArithmeticOp, left : DataType, right : DataType) : TypeError
      TypeError.new("Arithmetic #{op.to_s.downcase} is not defined for #{left} and #{right}")
    end

    # Unit of a temporal type's ticks: days count in seconds. Nil for other types.
    private def tick_unit(type : DataType) : TimeUnit?
      case type.kind
      when .date32? then TimeUnit::Second
      when .date64? then TimeUnit::Millisecond
      when .timestamp?, .duration?, .time32?, .time64?
        type.time_unit
      end
    end

    private def tick_factor(from : TimeUnit, to : TimeUnit) : Int64
      1000_i64 ** (to.value.to_i32 - from.value.to_i32)
    end
  end
end
