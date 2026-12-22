require "arrow-array"

module Arrow
  module Kernels
    extend self

    # Vectorized sum reduction (honors optional `SelectionVector`).
    # Returns `nil` when all active rows are null (SQL SUM semantics).
    # For integer types, uses widened accumulation and raises `Arrow::ArithmeticError`
    # if the exact sum overflows `T` (never silently wraps).
    def sum(
      array : PrimitiveArray(T),
      selection : SelectionVector? = nil,
    ) : T? forall T
      slice = array.to_slice
      ptr = slice.to_unsafe
      arr_len = array.length
      valid = (array.validity && array.null_count > 0) ? array.validity : nil

      if sel = selection
        validate_agg_selection!(sel, arr_len)
        sel_ptr = sel.to_slice.to_unsafe
        len = sel.length
        return nil if len == 0

        {% if T == Float32 || T == Float64 %}
          acc = T.zero
          if valid
            seen = false
            i = 0
            while i < len
              idx = sel_ptr[i].to_i32
              if valid.valid?(idx)
                acc += ptr[idx]
                seen = true
              end
              i += 1
            end
            seen ? acc : nil
          else
            i = 0
            while i < len
              acc += ptr[sel_ptr[i]]
              i += 1
            end
            acc
          end
        {% elsif T == Int8 || T == Int16 || T == Int32 %}
          acc = 0_i64
          if valid
            seen = false
            i = 0
            while i < len
              idx = sel_ptr[i].to_i32
              if valid.valid?(idx)
                acc += ptr[idx].to_i64
                seen = true
              end
              i += 1
            end
            return nil unless seen
          else
            i = 0
            while i < len
              acc += ptr[sel_ptr[i]].to_i64
              i += 1
            end
          end
          if acc < T::MIN.to_i64 || acc > T::MAX.to_i64
            raise ArithmeticError.new("Integer overflow in sum(#{T}): #{acc}")
          end
          T.new!(acc)
        {% elsif T == UInt8 || T == UInt16 || T == UInt32 %}
          acc = 0_u64
          if valid
            seen = false
            i = 0
            while i < len
              idx = sel_ptr[i].to_i32
              if valid.valid?(idx)
                acc += ptr[idx].to_u64
                seen = true
              end
              i += 1
            end
            return nil unless seen
          else
            i = 0
            while i < len
              acc += ptr[sel_ptr[i]].to_u64
              i += 1
            end
          end
          if acc > T::MAX.to_u64
            raise ArithmeticError.new("Integer overflow in sum(#{T}): #{acc}")
          end
          T.new!(acc)
        {% elsif T == Int64 %}
          acc = 0_i128
          if valid
            seen = false
            i = 0
            while i < len
              idx = sel_ptr[i].to_i32
              if valid.valid?(idx)
                acc += ptr[idx].to_i128
                seen = true
              end
              i += 1
            end
            return nil unless seen
          else
            i = 0
            while i < len
              acc += ptr[sel_ptr[i]].to_i128
              i += 1
            end
          end
          if acc < Int64::MIN.to_i128 || acc > Int64::MAX.to_i128
            raise ArithmeticError.new("Integer overflow in sum(Int64): #{acc}")
          end
          acc.to_i64!
        {% elsif T == UInt64 %}
          acc = 0_u128
          if valid
            seen = false
            i = 0
            while i < len
              idx = sel_ptr[i].to_i32
              if valid.valid?(idx)
                acc += ptr[idx].to_u128
                seen = true
              end
              i += 1
            end
            return nil unless seen
          else
            i = 0
            while i < len
              acc += ptr[sel_ptr[i]].to_u128
              i += 1
            end
          end
          if acc > UInt64::MAX.to_u128
            raise ArithmeticError.new("Integer overflow in sum(UInt64): #{acc}")
          end
          acc.to_u64!
        {% end %}
      else
        len = arr_len
        return nil if len == 0

        {% if T == Float32 || T == Float64 %}
          acc = T.zero
          if valid
            seen = false
            i = 0
            while i < len
              if valid.valid?(i)
                acc += ptr[i]
                seen = true
              end
              i += 1
            end
            seen ? acc : nil
          else
            i = 0
            while i < len
              acc += ptr[i]
              i += 1
            end
            acc
          end
        {% elsif T == Int8 || T == Int16 || T == Int32 %}
          acc = 0_i64
          if valid
            seen = false
            i = 0
            while i < len
              if valid.valid?(i)
                acc += ptr[i].to_i64
                seen = true
              end
              i += 1
            end
            return nil unless seen
          else
            i = 0
            while i < len
              acc += ptr[i].to_i64
              i += 1
            end
          end
          if acc < T::MIN.to_i64 || acc > T::MAX.to_i64
            raise ArithmeticError.new("Integer overflow in sum(#{T}): #{acc}")
          end
          T.new!(acc)
        {% elsif T == UInt8 || T == UInt16 || T == UInt32 %}
          acc = 0_u64
          if valid
            seen = false
            i = 0
            while i < len
              if valid.valid?(i)
                acc += ptr[i].to_u64
                seen = true
              end
              i += 1
            end
            return nil unless seen
          else
            i = 0
            while i < len
              acc += ptr[i].to_u64
              i += 1
            end
          end
          if acc > T::MAX.to_u64
            raise ArithmeticError.new("Integer overflow in sum(#{T}): #{acc}")
          end
          T.new!(acc)
        {% elsif T == Int64 %}
          acc = 0_i128
          if valid
            seen = false
            i = 0
            while i < len
              if valid.valid?(i)
                acc += ptr[i].to_i128
                seen = true
              end
              i += 1
            end
            return nil unless seen
          else
            i = 0
            while i < len
              acc += ptr[i].to_i128
              i += 1
            end
          end
          if acc < Int64::MIN.to_i128 || acc > Int64::MAX.to_i128
            raise ArithmeticError.new("Integer overflow in sum(Int64): #{acc}")
          end
          acc.to_i64!
        {% elsif T == UInt64 %}
          acc = 0_u128
          if valid
            seen = false
            i = 0
            while i < len
              if valid.valid?(i)
                acc += ptr[i].to_u128
                seen = true
              end
              i += 1
            end
            return nil unless seen
          else
            i = 0
            while i < len
              acc += ptr[i].to_u128
              i += 1
            end
          end
          if acc > UInt64::MAX.to_u128
            raise ArithmeticError.new("Integer overflow in sum(UInt64): #{acc}")
          end
          acc.to_u64!
        {% end %}
      end
    end

    # Vectorized min reduction (honors optional `SelectionVector`).
    # For floating-point arrays, follows deterministic IEEE `minNum` semantics:
    # ignores `NaN` when any non-NaN valid value exists; returns `NaN` only if
    # all valid values are `NaN`.
    def min(
      array : PrimitiveArray(T),
      selection : SelectionVector? = nil,
    ) : T? forall T
      slice = array.to_slice
      ptr = slice.to_unsafe
      arr_len = array.length
      valid = (array.validity && array.null_count > 0) ? array.validity : nil

      if sel = selection
        validate_agg_selection!(sel, arr_len)
        sel_ptr = sel.to_slice.to_unsafe
        len = sel.length
        return nil if len == 0

        {% if T == Float32 || T == Float64 %}
          seen_nan = false
          start = 0
          best = T.zero
          found = false
          if valid
            while start < len
              idx = sel_ptr[start].to_i32
              start += 1
              next if valid.null?(idx)
              v = ptr[idx]
              if v.nan?
                seen_nan = true
              else
                best = v
                found = true
                break
              end
            end
            return seen_nan ? T::NAN : nil unless found
            while start < len
              idx = sel_ptr[start].to_i32
              if valid.valid?(idx)
                v = ptr[idx]
                best = v if v < best
              end
              start += 1
            end
          else
            while start < len
              v = ptr[sel_ptr[start]]
              start += 1
              if v.nan?
                seen_nan = true
              else
                best = v
                found = true
                break
              end
            end
            return seen_nan ? T::NAN : nil unless found
            while start < len
              v = ptr[sel_ptr[start]]
              best = v if v < best
              start += 1
            end
          end
          best
        {% else %}
          if valid
            start = 0
            best = T.zero
            found = false
            while start < len
              idx = sel_ptr[start].to_i32
              start += 1
              if valid.valid?(idx)
                best = ptr[idx]
                found = true
                break
              end
            end
            return nil unless found
            while start < len
              idx = sel_ptr[start].to_i32
              if valid.valid?(idx)
                v = ptr[idx]
                best = v if v < best
              end
              start += 1
            end
            best
          else
            best = ptr[sel_ptr[0]]
            i = 1
            while i < len
              v = ptr[sel_ptr[i]]
              best = v if v < best
              i += 1
            end
            best
          end
        {% end %}
      else
        len = arr_len
        return nil if len == 0

        {% if T == Float32 || T == Float64 %}
          seen_nan = false
          start = 0
          best = T.zero
          found = false
          if valid
            while start < len
              i = start
              start += 1
              next if valid.null?(i)
              v = ptr[i]
              if v.nan?
                seen_nan = true
              else
                best = v
                found = true
                break
              end
            end
            return seen_nan ? T::NAN : nil unless found
            while start < len
              if valid.valid?(start)
                v = ptr[start]
                best = v if v < best
              end
              start += 1
            end
          else
            while start < len
              v = ptr[start]
              start += 1
              if v.nan?
                seen_nan = true
              else
                best = v
                found = true
                break
              end
            end
            return seen_nan ? T::NAN : nil unless found
            while start < len
              v = ptr[start]
              best = v if v < best
              start += 1
            end
          end
          best
        {% else %}
          if valid
            start = 0
            best = T.zero
            found = false
            while start < len
              i = start
              start += 1
              if valid.valid?(i)
                best = ptr[i]
                found = true
                break
              end
            end
            return nil unless found
            while start < len
              if valid.valid?(start)
                v = ptr[start]
                best = v if v < best
              end
              start += 1
            end
            best
          else
            best = ptr[0]
            i = 1
            while i < len
              v = ptr[i]
              best = v if v < best
              i += 1
            end
            best
          end
        {% end %}
      end
    end

    # Vectorized max reduction (honors optional `SelectionVector`).
    # For floating-point arrays, follows deterministic IEEE `maxNum` semantics:
    # ignores `NaN` when any non-NaN valid value exists; returns `NaN` only if
    # all valid values are `NaN`.
    def max(
      array : PrimitiveArray(T),
      selection : SelectionVector? = nil,
    ) : T? forall T
      slice = array.to_slice
      ptr = slice.to_unsafe
      arr_len = array.length
      valid = (array.validity && array.null_count > 0) ? array.validity : nil

      if sel = selection
        validate_agg_selection!(sel, arr_len)
        sel_ptr = sel.to_slice.to_unsafe
        len = sel.length
        return nil if len == 0

        {% if T == Float32 || T == Float64 %}
          seen_nan = false
          start = 0
          best = T.zero
          found = false
          if valid
            while start < len
              idx = sel_ptr[start].to_i32
              start += 1
              next if valid.null?(idx)
              v = ptr[idx]
              if v.nan?
                seen_nan = true
              else
                best = v
                found = true
                break
              end
            end
            return seen_nan ? T::NAN : nil unless found
            while start < len
              idx = sel_ptr[start].to_i32
              if valid.valid?(idx)
                v = ptr[idx]
                best = v if v > best
              end
              start += 1
            end
          else
            while start < len
              v = ptr[sel_ptr[start]]
              start += 1
              if v.nan?
                seen_nan = true
              else
                best = v
                found = true
                break
              end
            end
            return seen_nan ? T::NAN : nil unless found
            while start < len
              v = ptr[sel_ptr[start]]
              best = v if v > best
              start += 1
            end
          end
          best
        {% else %}
          if valid
            start = 0
            best = T.zero
            found = false
            while start < len
              idx = sel_ptr[start].to_i32
              start += 1
              if valid.valid?(idx)
                best = ptr[idx]
                found = true
                break
              end
            end
            return nil unless found
            while start < len
              idx = sel_ptr[start].to_i32
              if valid.valid?(idx)
                v = ptr[idx]
                best = v if v > best
              end
              start += 1
            end
            best
          else
            best = ptr[sel_ptr[0]]
            i = 1
            while i < len
              v = ptr[sel_ptr[i]]
              best = v if v > best
              i += 1
            end
            best
          end
        {% end %}
      else
        len = arr_len
        return nil if len == 0

        {% if T == Float32 || T == Float64 %}
          seen_nan = false
          start = 0
          best = T.zero
          found = false
          if valid
            while start < len
              i = start
              start += 1
              next if valid.null?(i)
              v = ptr[i]
              if v.nan?
                seen_nan = true
              else
                best = v
                found = true
                break
              end
            end
            return seen_nan ? T::NAN : nil unless found
            while start < len
              if valid.valid?(start)
                v = ptr[start]
                best = v if v > best
              end
              start += 1
            end
          else
            while start < len
              v = ptr[start]
              start += 1
              if v.nan?
                seen_nan = true
              else
                best = v
                found = true
                break
              end
            end
            return seen_nan ? T::NAN : nil unless found
            while start < len
              v = ptr[start]
              best = v if v > best
              start += 1
            end
          end
          best
        {% else %}
          if valid
            start = 0
            best = T.zero
            found = false
            while start < len
              i = start
              start += 1
              if valid.valid?(i)
                best = ptr[i]
                found = true
                break
              end
            end
            return nil unless found
            while start < len
              if valid.valid?(start)
                v = ptr[start]
                best = v if v > best
              end
              start += 1
            end
            best
          else
            best = ptr[0]
            i = 1
            while i < len
              v = ptr[i]
              best = v if v > best
              i += 1
            end
            best
          end
        {% end %}
      end
    end

    private def validate_agg_selection!(sel : SelectionVector, array_len : Int32) : Nil
      out_len = sel.length
      return if out_len == 0
      if array_len <= 0
        raise IndexOutOfBoundsError.new(
          "SelectionVector index #{sel.indices_ptr[0]} out of bounds for array length #{array_len}"
        )
      end
      limit = array_len.to_u32
      sel_ptr = sel.to_slice.to_unsafe
      i = 0
      while i < out_len
        idx = sel_ptr[i]
        if idx >= limit
          raise IndexOutOfBoundsError.new(
            "SelectionVector index #{idx} out of bounds for array length #{array_len}"
          )
        end
        i += 1
      end
    end
  end
end
