require "./aggregate"
require "./decimal_widths"

module Arrow
  module Kernels
    extend self

    # Reductions of `Kernels.aggregate`.
    enum AggregateOp : UInt8
      Sum
      Min
      Max
      Mean
    end

    # Reduces a column of any type to one row, typed like the column:
    #
    # | Column | `Sum` | `Mean` | `Min`, `Max` |
    # |---|---|---|---|
    # | signed integers | `Int64` | `Float64` | same type |
    # | unsigned integers, booleans | `UInt64` | `Float64` | same type |
    # | `Float16`, `Float32`, `Float64` | `Float64` | `Float64` | same type |
    # | `Decimal32`, `Decimal64`, `Decimal128` | `Decimal128(38, scale)` | same type, rounded half away from zero | same type |
    # | `Decimal256` | `Decimal256(76, scale)` | same type, rounded half away from zero | same type |
    # | durations | same type | | same type |
    # | timestamps, dates, times, text, binary and `FixedSizeBinary` | | | same type |
    #
    # The row is null if every active row is. Other combinations raise `Arrow::TypeError`,
    # and totals that do not fit raise `Arrow::ArithmeticError`. Dictionaries and run-end
    # encoded columns give the row that a column of their values would. The caller releases
    # the result.
    #
    # ```
    # prices = Arrow::Int32Array.from_values([150, 275], data_type: Arrow::DataType.decimal32(5, 2))
    # total = Arrow::Kernels.aggregate(Arrow::Kernels::AggregateOp::Sum, prices)
    # total.data_type                                   # => Decimal128(38, 2)
    # total.as(Arrow::Decimal128Array).format_value?(0) # => "4.25"
    # ```
    def aggregate(
      op : AggregateOp,
      column : ColumnArray,
      selection : SelectionVector? = nil,
      pool : MemoryPool = MemoryPool.default,
    ) : ColumnArray
      if column.is_a?(ConstantArray)
        validate_agg_selection!(selection, column.length) if selection
        return aggregate_constant(op, column.value, selection ? selection.length : column.length, pool)
      end
      if column.is_a?(NullColumnArray)
        validate_agg_selection!(selection, column.length) if selection
        return NullColumnArray.new(1)
      end
      if column.is_a?(DictionaryArray) || column.is_a?(RunEndEncodedArray)
        rows = value_rows(column, selection, pool)
        begin
          return aggregate(op, column.values, rows, pool)
        ensure
          rows.release
        end
      end
      case op
      in .sum?        then aggregate_sum(column, selection, pool)
      in .mean?       then aggregate_mean(column, selection, pool)
      in .min?, .max? then aggregate_extreme(op, column, selection, pool)
      end
    end

    # Every row is the same one, which matters to sums only.
    private def aggregate_constant(op : AggregateOp, value : ColumnArray, count : Int32, pool : MemoryPool) : ColumnArray
      rows = count == 0 ? value.slice(0, 0) : value.retain
      begin
        row = aggregate(op, rows, pool: pool)
      ensure
        rows.release
      end
      return row if !op.sum? || row.null?(0)
      begin
        multiply_total(row, count, pool)
      ensure
        row.release
      end
    end

    # *count* times the only value of *row*, a sum.
    private def multiply_total(row : ColumnArray, count : Int32, pool : MemoryPool) : ColumnArray
      type = row.data_type
      case row
      when Float64Array
        single_row(row.raw_value(0) * count, type, pool)
      when Int64Array
        total = row.raw_value(0).to_i128 * count
        raise ArithmeticError.new("Integer overflow in sum(Int64): #{total}") unless Int64::MIN <= total <= Int64::MAX
        single_row(total.to_i64, type, pool)
      when UInt64Array
        total = row.raw_value(0).to_u128 * count
        raise ArithmeticError.new("Integer overflow in sum(UInt64): #{total}") if total > UInt64::MAX
        single_row(total.to_u64, type, pool)
      when Decimal128Array, Int256Array
        value = row.is_a?(Int256Array) ? row.raw_value(0) : Int256.new(row.raw_value(0))
        digits = row.is_a?(Int256Array) ? 76 : 38
        if value.abs > (Int256.pow10(digits) - Int256.new(1)).tdiv(Int256.new(count))
          raise ArithmeticError.new("Decimal overflow in sum: the total exceeds #{digits} digits")
        end
        total = value * Int256.new(count)
        decimal_row(digits == 76 ? total : total.to_i128!, type.decimal_precision, type.decimal_scale, pool)
      else
        raise unsupported_aggregate(AggregateOp::Sum, type)
      end
    end

    private def aggregate_sum(column : ColumnArray, selection : SelectionVector?, pool : MemoryPool) : ColumnArray
      type = column.data_type
      if type.decimal?
        wide = type.decimal256? ? column.retain : Decimal.to_decimal128(column, pool)
        begin
          return decimal_row(decimal_sum(wide, selection), type.decimal256? ? 76 : 38, type.decimal_scale, pool)
        ensure
          wide.release
        end
      end
      {% begin %}
        case column
        {% for t in %w(Int8 Int16 Int32 Int64) %}
        when {{t.id}}Array then single_row(sum(column, selection), type.kind.duration? ? type : DataType.int64, pool)
        {% end %}
        {% for t in %w(UInt8 UInt16 UInt32 UInt64) %}
        when {{t.id}}Array then single_row(sum(column, selection), DataType.uint64, pool)
        {% end %}
        {% for t in %w(Float16 Float32 Float64) %}
        when {{t.id}}Array then single_row(sum(column, selection), DataType.float64, pool)
        {% end %}
        when BooleanArray
          total, count = boolean_sum(column, selection)
          single_row(count == 0 ? nil : total, DataType.uint64, pool)
        else
          raise unsupported_aggregate(AggregateOp::Sum, type)
        end
      {% end %}
    end

    private def aggregate_mean(column : ColumnArray, selection : SelectionVector?, pool : MemoryPool) : ColumnArray
      type = column.data_type
      return decimal_mean(column, selection, pool) if type.decimal?
      raise unsupported_aggregate(AggregateOp::Mean, type) if type.temporal?
      {% begin %}
        case column
        {% for t in %w(Int8 Int16 Int32 Int64 UInt8 UInt16 UInt32 UInt64) %}
        when {{t.id}}Array
          values = column.values_ptr
          total = 0_i128
          count = 0
          each_active_row(column, selection) do |row|
            total &+= values[row]
            count &+= 1
          end
          single_row(count == 0 ? nil : total.to_f64 / count, DataType.float64, pool)
        {% end %}
        {% for t in %w(Float16 Float32 Float64) %}
        when {{t.id}}Array
          total = sum(column, selection)
          single_row(total ? total / active_count(column, selection) : nil, DataType.float64, pool)
        {% end %}
        when BooleanArray
          total, count = boolean_sum(column, selection)
          single_row(count == 0 ? nil : total.to_f64 / count, DataType.float64, pool)
        else
          raise unsupported_aggregate(AggregateOp::Mean, type)
        end
      {% end %}
    ensure
      Arrow.keep_alive(column)
    end

    private def aggregate_extreme(op : AggregateOp, column : ColumnArray, selection : SelectionVector?, pool : MemoryPool) : ColumnArray
      type = column.data_type
      {% begin %}
        case column
        {% for t in %w(Int8 Int16 Int32 Int64 UInt8 UInt16 UInt32 UInt64 Float16 Float32 Float64 Int256) %}
        when {{t.id}}Array
          single_row(op.min? ? min(column, selection) : max(column, selection), type, pool)
        {% end %}
        when Decimal128Array
          decimal_row(op.min? ? min(column, selection) : max(column, selection), type.decimal_precision, type.decimal_scale, pool)
        when BooleanArray
          total, count = boolean_sum(column, selection)
          BooleanArray.from_nullable([count == 0 ? nil : (op.min? ? total == count : total > 0)], pool)
        when Utf8ViewArray
          row = extreme_row(op, column, selection) { |i| column.raw_bytes(i) }
          row ? column.slice(row, 1) : Utf8ViewArray.from_nullable([nil] of String?, pool)
        when BinaryViewArray
          row = extreme_row(op, column, selection) { |i| column.raw_bytes(i) }
          row ? column.slice(row, 1) : BinaryViewArray.from_nullable([nil] of Bytes?, pool)
        when FixedSizeBinaryArray
          row = extreme_row(op, column, selection) { |i| column.raw_bytes(i) }
          row ? column.slice(row, 1) : FixedSizeBinaryArray.from_nullable([nil] of Bytes?, column.byte_width, pool)
        else
          raise unsupported_aggregate(op, type)
        end
      {% end %}
    end

    # Row of the smallest or largest byte string.
    private def extreme_row(op : AggregateOp, column : ColumnArray, selection : SelectionVector?, & : Int32 -> Bytes) : Int32?
      best : Int32? = nil
      best_bytes = Bytes.empty
      each_active_row(column, selection) do |row|
        bytes = yield row
        order = best ? bytes <=> best_bytes : 0
        if best.nil? || (op.min? ? order < 0 : order > 0)
          best = row
          best_bytes = bytes
        end
      end
      best
    end

    private def active_count(column : ColumnArray, selection : SelectionVector?) : Int32
      return column.length - column.null_count unless selection
      count = 0
      each_active_row(column, selection) { count &+= 1 }
      count
    end

    # Number of true rows and of valid ones.
    private def boolean_sum(column : BooleanArray, selection : SelectionVector?) : {UInt64, Int32}
      total = 0_u64
      count = 0
      each_active_row(column, selection) do |row|
        total &+= 1 if column.raw_value(row)
        count &+= 1
      end
      {total, count}
    end

    private def decimal_sum(column : ColumnArray, selection : SelectionVector?) : Int128 | Int256 | Nil
      column.is_a?(Decimal128Array) ? sum(column, selection) : sum(column.as(Int256Array), selection)
    end

    private def decimal_mean(column : ColumnArray, selection : SelectionVector?, pool : MemoryPool) : ColumnArray
      type = column.data_type
      # In 256 bits, where no total of 2^31 rows of the other widths overflows.
      wide = Decimal.to_decimal256(column, pool)
      begin
        total = sum(wide, selection)
        mean = total.try(&.div_pow10(Int256.new(active_count(column, selection)), 0, half_up: true))
        row = decimal_row(mean, 76, type.decimal_scale, pool)
      ensure
        wide.release
      end
      begin
        return row.retain if row.data_type == type
        Decimal.to_storage(row, type, pool) do |_, value|
          raise ArithmeticError.new("Decimal overflow in mean: #{value} does not fit #{type}")
        end
      ensure
        row.release
      end
    end

    private def single_row(value : T?, type : DataType, pool : MemoryPool) : ColumnArray forall T
      PrimitiveArray(T).from_nullable([value] of T?, pool, type)
    end

    private def decimal_row(value : Int128 | Int256 | Nil, precision : Int, scale : Int, pool : MemoryPool) : ColumnArray
      if precision > 38 || value.is_a?(Int256)
        wide = value.is_a?(Int128) ? Int256.new(value) : value
        Int256Array.from_nullable([wide] of Int256?, pool, DataType.decimal256(precision, scale))
      else
        Decimal128Array.from_nullable([value] of Int128?, precision, scale, pool)
      end
    end

    private def unsupported_aggregate(op : AggregateOp, type : DataType) : TypeError
      TypeError.new("#{op.to_s.downcase} is not defined for #{type}")
    end
  end
end
