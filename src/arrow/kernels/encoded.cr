require "arrow-array"

module Arrow
  module Kernels
    extend self

    # The type of the values that a `Dictionary` or `RunEndEncoded` column refers to; any
    # other type is its own.
    private def plain_type(type : DataType) : DataType
      loop do
        if type.dictionary?
          type = type.dict_value_type
        elsif type.run_end_encoded?
          type = type.child_field(1).data_type
        else
          return type
        end
      end
    end

    # Yields the columns with every value written out, for kernels that read values in place.
    private def with_plain(left : ColumnArray, right : ColumnArray, pool : MemoryPool, & : ColumnArray, ColumnArray -> ColumnArray) : ColumnArray
      handles = Handles.new
      begin
        l = handles.add(plain(left, pool))
        yield l, handles.add(plain(right, pool))
      ensure
        handles.release
      end
    end

    # The caller releases the result, which is *column* itself if it is not encoded.
    private def plain(column : ColumnArray, pool : MemoryPool) : ColumnArray
      return column.retain unless values = encoded_values(column)
      dense = plain(values, pool)
      begin
        {% begin %}
          case dense
          when NullColumnArray then NullColumnArray.new(column.length)
          {% for t in %w(Int8 Int16 Int32 Int64 UInt8 UInt16 UInt32 UInt64 Float16 Float32 Float64 Int256 Decimal128) %}
          when {{t.id}}Array then write_out(column, dense, dense.values_ptr, pool)
          {% end %}
          else raise TypeError.new("Arithmetic is not defined for #{dense.data_type}")
          end
        {% end %}
      ensure
        dense.release
      end
    end

    # What the rows of an encoded column refer to.
    private def encoded_values(column : ColumnArray) : ColumnArray?
      case column
      when ConstantArray                       then column.value
      when DictionaryArray, RunEndEncodedArray then column.values
      end
    end

    private def write_out(column : ColumnArray, dense : C, source : Pointer(T), pool : MemoryPool) : C forall C, T
      count = column.length
      buffer = AlignedBuffer.allocate(count.to_i64 * sizeof(T), pool: pool, zero: false)
      validity = ValidityBitmapBuilder.new(count, pool: pool)
      begin
        target = buffer.as_ptr(T)
        each_run_of(column, dense.length) do |row, size, index|
          if index && dense.valid?(index)
            value = source[index]
            # `fill(size, value)` would write 0.0 for -0.0.
            (target + row).fill(size) { value }
            validity.append_valid_run(size)
          else
            (target + row).clear(size)
            validity.append_null_run(size)
          end
        end
        bitmap = validity.finish
        begin
          C.new(buffer, count, bitmap, dense.data_type)
        rescue ex
          bitmap.try(&.release)
          raise ex
        end
      rescue ex
        validity.release
        buffer.release
        raise ex
      end
    end

    # Yields the first row, the number of rows, and the value of stretches that share one.
    # The value is `nil` for null keys.
    private def each_run_of(column : ColumnArray, value_count : Int32, & : Int32, Int32, Int32? ->) : Nil
      case column
      when ConstantArray
        yield 0, column.length, 0 if column.length > 0
      when RunEndEncodedArray
        column.each_run { |row, size, run| yield row, size, run }
      when DictionaryArray
        keys = column.keys.values_ptr
        validity = column.validity
        column.length.times do |row|
          if validity && validity.null?(row)
            yield row, 1, nil
          else
            yield row, 1, checked_key(keys[row], value_count)
          end
        end
      end
    ensure
      Arrow.keep_alive(column)
    end

    private def checked_key(key : Int32, value_count : Int32) : Int32
      return key if 0 <= key < value_count
      raise IndexOutOfBoundsError.new("Dictionary key #{key} out of bounds for dictionary size #{value_count}")
    end

    # The rows of `column.values` that the active rows of an encoded column refer to, null
    # keys left out. The caller releases the result.
    private def value_rows(column : DictionaryArray | RunEndEncodedArray, selection : SelectionVector?, pool : MemoryPool) : SelectionVector
      validate_agg_selection!(selection, column.length) if selection
      runs = column.value_indices(pool) if column.is_a?(RunEndEncodedArray)
      return runs if runs && selection.nil?
      begin
        rows = selection.try(&.indices_ptr)
        count = selection ? selection.length : column.length
        indices = AlignedBuffer.allocate(count.to_i64 * sizeof(UInt32), pool: pool, zero: false)
        begin
          target = indices.as_ptr(UInt32)
          found = 0
          count.times do |i|
            row = rows ? rows[i].to_i32! : i
            if runs
              target[found] = runs.indices_ptr[row]
            elsif column.is_a?(DictionaryArray)
              next if (validity = column.validity) && validity.null?(row)
              target[found] = checked_key(column.keys.values_ptr[row], column.values.length).to_u32!
            end
            found &+= 1
          end
          SelectionVector.new(indices, found)
        rescue ex
          indices.release
          raise ex
        end
      ensure
        runs.try(&.release)
      end
    ensure
      Arrow.keep_alive(selection, column)
    end
  end
end
