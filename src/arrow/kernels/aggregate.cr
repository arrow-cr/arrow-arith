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
          if valid
            return nil if valid.null_count == len
            full_words = len >> 6
            rem = len & 63
            v_buf = valid.buffer
            v_ptr = v_buf.data_ptr
            v_len = v_buf.byte_length
            v_off = valid.bit_offset.to_i64
            aligned_v = v_off == 0_i64 && v_len >= full_words.to_i64 * 8_i64 && (v_ptr.address & 7_u64) == 0_u64
            v_words = aligned_v ? v_buf.as_ptr(UInt64) : Pointer(UInt64).null

            s0 = T.zero
            s1 = T.zero
            s2 = T.zero
            s3 = T.zero
            full_words.times do |w|
              word = aligned_v ? v_words[w] : ValidityBitmap.read_word_at(v_ptr, v_len, v_off + (w.to_i64 << 6))
              next if word == 0_u64
              base = w << 6
              if word == UInt64::MAX
                b = 0
                while b < 64
                  s0 += ptr[base + b]
                  s1 += ptr[base + b + 1]
                  s2 += ptr[base + b + 2]
                  s3 += ptr[base + b + 3]
                  b += 4
                end
              else
                b = 0
                while b < 64
                  s0 += ((word >> b) & 1_u64) != 0_u64 ? ptr[base + b] : T.zero
                  s1 += ((word >> (b + 1)) & 1_u64) != 0_u64 ? ptr[base + b + 1] : T.zero
                  s2 += ((word >> (b + 2)) & 1_u64) != 0_u64 ? ptr[base + b + 2] : T.zero
                  s3 += ((word >> (b + 3)) & 1_u64) != 0_u64 ? ptr[base + b + 3] : T.zero
                  b += 4
                end
              end
            end
            if rem > 0
              base = full_words << 6
              word = ValidityBitmap.read_word_at(v_ptr, v_len, v_off + base.to_i64) & ((1_u64 << rem) - 1_u64)
              rem.times do |bit|
                s0 += ((word >> bit) & 1_u64) != 0_u64 ? ptr[base + bit] : T.zero
              end
            end
            (s0 + s1) + (s2 + s3)
          else
            acc = T.zero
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
            return nil if valid.null_count == len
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
              next if word == 0_u64
              base = w << 6
              if word == UInt64::MAX
                64.times { |bit| acc &+= ptr[base + bit].to_i64 }
              else
                64.times do |bit|
                  m = 0_i64 &- ((word >> bit) & 1_u64).to_i64!
                  acc &+= (ptr[base + bit].to_i64 & m)
                end
              end
            end
            if rem > 0
              base = full_words << 6
              word = ValidityBitmap.read_word_at(v_ptr, v_len, v_off + base.to_i64) & ((1_u64 << rem) - 1_u64)
              rem.times do |bit|
                m = 0_i64 &- ((word >> bit) & 1_u64).to_i64!
                acc &+= (ptr[base + bit].to_i64 & m)
              end
            end
          else
            i = 0
            while i < len
              acc &+= ptr[i].to_i64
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
            return nil if valid.null_count == len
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
              next if word == 0_u64
              base = w << 6
              if word == UInt64::MAX
                64.times { |bit| acc &+= ptr[base + bit].to_u64 }
              else
                64.times do |bit|
                  m = 0_u64 &- ((word >> bit) & 1_u64)
                  acc &+= (ptr[base + bit].to_u64 & m)
                end
              end
            end
            if rem > 0
              base = full_words << 6
              word = ValidityBitmap.read_word_at(v_ptr, v_len, v_off + base.to_i64) & ((1_u64 << rem) - 1_u64)
              rem.times do |bit|
                m = 0_u64 &- ((word >> bit) & 1_u64)
                acc &+= (ptr[base + bit].to_u64 & m)
              end
            end
          else
            i = 0
            while i < len
              acc &+= ptr[i].to_u64
              i += 1
            end
          end
          if acc > T::MAX.to_u64
            raise ArithmeticError.new("Integer overflow in sum(#{T}): #{acc}")
          end
          T.new!(acc)
        {% elsif T == Int64 %}
          # Exact overflow-free 32-bit split sum: x = (hi << 32) + lo where
          # lo in [0, 2^32-1] and hi in [-2^31, 2^31-1]. For len <= Int32::MAX,
          # neither sum_lo (UInt64) nor sum_hi (Int64) can ever overflow, and
          # LLVM auto-vectorizes both accumulators with NEON 64-bit SIMD adds.
          sum_lo = 0_u64
          sum_hi = 0_i64
          if valid
            return nil if valid.null_count == len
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
              next if word == 0_u64
              base = w << 6
              if word == UInt64::MAX
                64.times do |bit|
                  v = ptr[base + bit]
                  sum_lo &+= (v.to_u64! & 0xFFFF_FFFF_u64)
                  sum_hi &+= (v >> 32)
                end
              else
                64.times do |bit|
                  m = 0_i64 &- ((word >> bit) & 1_u64).to_i64!
                  v = ptr[base + bit] & m
                  sum_lo &+= (v.to_u64! & 0xFFFF_FFFF_u64)
                  sum_hi &+= (v >> 32)
                end
              end
            end
            if rem > 0
              base = full_words << 6
              word = ValidityBitmap.read_word_at(v_ptr, v_len, v_off + base.to_i64) & ((1_u64 << rem) - 1_u64)
              rem.times do |bit|
                m = 0_i64 &- ((word >> bit) & 1_u64).to_i64!
                v = ptr[base + bit] & m
                sum_lo &+= (v.to_u64! & 0xFFFF_FFFF_u64)
                sum_hi &+= (v >> 32)
              end
            end
          else
            i = 0
            while i < len
              v = ptr[i]
              sum_lo &+= (v.to_u64! & 0xFFFF_FFFF_u64)
              sum_hi &+= (v >> 32)
              i += 1
            end
          end
          acc = (sum_hi.to_i128 << 32) + sum_lo.to_i128
          if acc < Int64::MIN.to_i128 || acc > Int64::MAX.to_i128
            raise ArithmeticError.new("Integer overflow in sum(Int64): #{acc}")
          end
          acc.to_i64!
        {% elsif T == UInt64 %}
          sum_lo = 0_u64
          sum_hi = 0_u64
          if valid
            return nil if valid.null_count == len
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
              next if word == 0_u64
              base = w << 6
              if word == UInt64::MAX
                64.times do |bit|
                  v = ptr[base + bit]
                  sum_lo &+= (v & 0xFFFF_FFFF_u64)
                  sum_hi &+= (v >> 32)
                end
              else
                64.times do |bit|
                  m = 0_u64 &- ((word >> bit) & 1_u64)
                  v = ptr[base + bit] & m
                  sum_lo &+= (v & 0xFFFF_FFFF_u64)
                  sum_hi &+= (v >> 32)
                end
              end
            end
            if rem > 0
              base = full_words << 6
              word = ValidityBitmap.read_word_at(v_ptr, v_len, v_off + base.to_i64) & ((1_u64 << rem) - 1_u64)
              rem.times do |bit|
                m = 0_u64 &- ((word >> bit) & 1_u64)
                v = ptr[base + bit] & m
                sum_lo &+= (v & 0xFFFF_FFFF_u64)
                sum_hi &+= (v >> 32)
              end
            end
          else
            i = 0
            while i < len
              v = ptr[i]
              sum_lo &+= (v & 0xFFFF_FFFF_u64)
              sum_hi &+= (v >> 32)
              i += 1
            end
          end
          acc = (sum_hi.to_u128 << 32) + sum_lo.to_u128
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
          inf = T::INFINITY
          b0 = inf
          b1 = inf
          b2 = inf
          b3 = inf
          b4 = inf
          b5 = inf
          b6 = inf
          b7 = inf
          if valid
            return nil if valid.null_count == len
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
              next if word == 0_u64
              base = w << 6
              if word == UInt64::MAX
                b = 0
                while b < 64
                  v0 = ptr[base + b]; b0 = v0 if v0 < b0
                  v1 = ptr[base + b + 1]; b1 = v1 if v1 < b1
                  v2 = ptr[base + b + 2]; b2 = v2 if v2 < b2
                  v3 = ptr[base + b + 3]; b3 = v3 if v3 < b3
                  v4 = ptr[base + b + 4]; b4 = v4 if v4 < b4
                  v5 = ptr[base + b + 5]; b5 = v5 if v5 < b5
                  v6 = ptr[base + b + 6]; b6 = v6 if v6 < b6
                  v7 = ptr[base + b + 7]; b7 = v7 if v7 < b7
                  b += 8
                end
              else
                b = 0
                while b < 64
                  v0 = ((word >> b) & 1_u64) != 0_u64 ? ptr[base + b] : inf; b0 = v0 if v0 < b0
                  v1 = ((word >> (b + 1)) & 1_u64) != 0_u64 ? ptr[base + b + 1] : inf; b1 = v1 if v1 < b1
                  v2 = ((word >> (b + 2)) & 1_u64) != 0_u64 ? ptr[base + b + 2] : inf; b2 = v2 if v2 < b2
                  v3 = ((word >> (b + 3)) & 1_u64) != 0_u64 ? ptr[base + b + 3] : inf; b3 = v3 if v3 < b3
                  b += 4
                end
              end
            end
            if rem > 0
              base = full_words << 6
              word = ValidityBitmap.read_word_at(v_ptr, v_len, v_off + base.to_i64) & ((1_u64 << rem) - 1_u64)
              rem.times do |bit|
                v0 = ((word >> bit) & 1_u64) != 0_u64 ? ptr[base + bit] : inf
                b0 = v0 if v0 < b0
              end
            end
          else
            i = 0
            limit = len - 7
            while i < limit
              v0 = ptr[i]; b0 = v0 if v0 < b0
              v1 = ptr[i + 1]; b1 = v1 if v1 < b1
              v2 = ptr[i + 2]; b2 = v2 if v2 < b2
              v3 = ptr[i + 3]; b3 = v3 if v3 < b3
              v4 = ptr[i + 4]; b4 = v4 if v4 < b4
              v5 = ptr[i + 5]; b5 = v5 if v5 < b5
              v6 = ptr[i + 6]; b6 = v6 if v6 < b6
              v7 = ptr[i + 7]; b7 = v7 if v7 < b7
              i += 8
            end
            while i < len
              v0 = ptr[i]
              b0 = v0 if v0 < b0
              i += 1
            end
          end

          b0 = b1 if b1 < b0
          b2 = b3 if b3 < b2
          b4 = b5 if b5 < b4
          b6 = b7 if b7 < b6
          b0 = b2 if b2 < b0
          b4 = b6 if b6 < b4
          best = b4 < b0 ? b4 : b0

          if best == inf
            # Cold path: distinguish real +Infinity from all-NaN
            has_inf = false
            if valid
              len.times do |k|
                if valid.valid?(k) && ptr[k] == inf
                  has_inf = true
                  break
                end
              end
            else
              len.times do |k|
                if ptr[k] == inf
                  has_inf = true
                  break
                end
              end
            end
            return has_inf ? inf : T::NAN
          end
          best
        {% else %}
          if valid
            return nil if valid.null_count == len
            full_words = len >> 6
            rem = len & 63
            v_buf = valid.buffer
            v_ptr = v_buf.data_ptr
            v_len = v_buf.byte_length
            v_off = valid.bit_offset.to_i64
            aligned_v = v_off == 0_i64 && v_len >= full_words.to_i64 * 8_i64 && (v_ptr.address & 7_u64) == 0_u64
            v_words = aligned_v ? v_buf.as_ptr(UInt64) : Pointer(UInt64).null

            sentinel = T::MAX
            b0 = sentinel
            b1 = sentinel
            b2 = sentinel
            b3 = sentinel
            full_words.times do |w|
              word = aligned_v ? v_words[w] : ValidityBitmap.read_word_at(v_ptr, v_len, v_off + (w.to_i64 << 6))
              next if word == 0_u64
              base = w << 6
              if word == UInt64::MAX
                b = 0
                while b < 64
                  v0 = ptr[base + b]; b0 = v0 if v0 < b0
                  v1 = ptr[base + b + 1]; b1 = v1 if v1 < b1
                  v2 = ptr[base + b + 2]; b2 = v2 if v2 < b2
                  v3 = ptr[base + b + 3]; b3 = v3 if v3 < b3
                  b += 4
                end
              else
                b = 0
                while b < 64
                  v0 = ((word >> b) & 1_u64) != 0_u64 ? ptr[base + b] : sentinel; b0 = v0 if v0 < b0
                  v1 = ((word >> (b + 1)) & 1_u64) != 0_u64 ? ptr[base + b + 1] : sentinel; b1 = v1 if v1 < b1
                  v2 = ((word >> (b + 2)) & 1_u64) != 0_u64 ? ptr[base + b + 2] : sentinel; b2 = v2 if v2 < b2
                  v3 = ((word >> (b + 3)) & 1_u64) != 0_u64 ? ptr[base + b + 3] : sentinel; b3 = v3 if v3 < b3
                  b += 4
                end
              end
            end
            if rem > 0
              base = full_words << 6
              word = ValidityBitmap.read_word_at(v_ptr, v_len, v_off + base.to_i64) & ((1_u64 << rem) - 1_u64)
              rem.times do |bit|
                v0 = ((word >> bit) & 1_u64) != 0_u64 ? ptr[base + bit] : sentinel
                b0 = v0 if v0 < b0
              end
            end
            b0 = b1 if b1 < b0
            b2 = b3 if b3 < b2
            b2 < b0 ? b2 : b0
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
          ninf = -T::INFINITY
          b0 = ninf
          b1 = ninf
          b2 = ninf
          b3 = ninf
          b4 = ninf
          b5 = ninf
          b6 = ninf
          b7 = ninf
          if valid
            return nil if valid.null_count == len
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
              next if word == 0_u64
              base = w << 6
              if word == UInt64::MAX
                b = 0
                while b < 64
                  v0 = ptr[base + b]; b0 = v0 if v0 > b0
                  v1 = ptr[base + b + 1]; b1 = v1 if v1 > b1
                  v2 = ptr[base + b + 2]; b2 = v2 if v2 > b2
                  v3 = ptr[base + b + 3]; b3 = v3 if v3 > b3
                  v4 = ptr[base + b + 4]; b4 = v4 if v4 > b4
                  v5 = ptr[base + b + 5]; b5 = v5 if v5 > b5
                  v6 = ptr[base + b + 6]; b6 = v6 if v6 > b6
                  v7 = ptr[base + b + 7]; b7 = v7 if v7 > b7
                  b += 8
                end
              else
                b = 0
                while b < 64
                  v0 = ((word >> b) & 1_u64) != 0_u64 ? ptr[base + b] : ninf; b0 = v0 if v0 > b0
                  v1 = ((word >> (b + 1)) & 1_u64) != 0_u64 ? ptr[base + b + 1] : ninf; b1 = v1 if v1 > b1
                  v2 = ((word >> (b + 2)) & 1_u64) != 0_u64 ? ptr[base + b + 2] : ninf; b2 = v2 if v2 > b2
                  v3 = ((word >> (b + 3)) & 1_u64) != 0_u64 ? ptr[base + b + 3] : ninf; b3 = v3 if v3 > b3
                  b += 4
                end
              end
            end
            if rem > 0
              base = full_words << 6
              word = ValidityBitmap.read_word_at(v_ptr, v_len, v_off + base.to_i64) & ((1_u64 << rem) - 1_u64)
              rem.times do |bit|
                v0 = ((word >> bit) & 1_u64) != 0_u64 ? ptr[base + bit] : ninf
                b0 = v0 if v0 > b0
              end
            end
          else
            i = 0
            limit = len - 7
            while i < limit
              v0 = ptr[i]; b0 = v0 if v0 > b0
              v1 = ptr[i + 1]; b1 = v1 if v1 > b1
              v2 = ptr[i + 2]; b2 = v2 if v2 > b2
              v3 = ptr[i + 3]; b3 = v3 if v3 > b3
              v4 = ptr[i + 4]; b4 = v4 if v4 > b4
              v5 = ptr[i + 5]; b5 = v5 if v5 > b5
              v6 = ptr[i + 6]; b6 = v6 if v6 > b6
              v7 = ptr[i + 7]; b7 = v7 if v7 > b7
              i += 8
            end
            while i < len
              v0 = ptr[i]
              b0 = v0 if v0 > b0
              i += 1
            end
          end

          b0 = b1 if b1 > b0
          b2 = b3 if b3 > b2
          b4 = b5 if b5 > b4
          b6 = b7 if b7 > b6
          b0 = b2 if b2 > b0
          b4 = b6 if b6 > b4
          best = b4 > b0 ? b4 : b0

          if best == ninf
            # Cold path: distinguish real -Infinity from all-NaN
            has_ninf = false
            if valid
              len.times do |k|
                if valid.valid?(k) && ptr[k] == ninf
                  has_ninf = true
                  break
                end
              end
            else
              len.times do |k|
                if ptr[k] == ninf
                  has_ninf = true
                  break
                end
              end
            end
            return has_ninf ? ninf : T::NAN
          end
          best
        {% else %}
          if valid
            return nil if valid.null_count == len
            full_words = len >> 6
            rem = len & 63
            v_buf = valid.buffer
            v_ptr = v_buf.data_ptr
            v_len = v_buf.byte_length
            v_off = valid.bit_offset.to_i64
            aligned_v = v_off == 0_i64 && v_len >= full_words.to_i64 * 8_i64 && (v_ptr.address & 7_u64) == 0_u64
            v_words = aligned_v ? v_buf.as_ptr(UInt64) : Pointer(UInt64).null

            sentinel = T::MIN
            b0 = sentinel
            b1 = sentinel
            b2 = sentinel
            b3 = sentinel
            full_words.times do |w|
              word = aligned_v ? v_words[w] : ValidityBitmap.read_word_at(v_ptr, v_len, v_off + (w.to_i64 << 6))
              next if word == 0_u64
              base = w << 6
              if word == UInt64::MAX
                b = 0
                while b < 64
                  v0 = ptr[base + b]; b0 = v0 if v0 > b0
                  v1 = ptr[base + b + 1]; b1 = v1 if v1 > b1
                  v2 = ptr[base + b + 2]; b2 = v2 if v2 > b2
                  v3 = ptr[base + b + 3]; b3 = v3 if v3 > b3
                  b += 4
                end
              else
                b = 0
                while b < 64
                  v0 = ((word >> b) & 1_u64) != 0_u64 ? ptr[base + b] : sentinel; b0 = v0 if v0 > b0
                  v1 = ((word >> (b + 1)) & 1_u64) != 0_u64 ? ptr[base + b + 1] : sentinel; b1 = v1 if v1 > b1
                  v2 = ((word >> (b + 2)) & 1_u64) != 0_u64 ? ptr[base + b + 2] : sentinel; b2 = v2 if v2 > b2
                  v3 = ((word >> (b + 3)) & 1_u64) != 0_u64 ? ptr[base + b + 3] : sentinel; b3 = v3 if v3 > b3
                  b += 4
                end
              end
            end
            if rem > 0
              base = full_words << 6
              word = ValidityBitmap.read_word_at(v_ptr, v_len, v_off + base.to_i64) & ((1_u64 << rem) - 1_u64)
              rem.times do |bit|
                v0 = ((word >> bit) & 1_u64) != 0_u64 ? ptr[base + bit] : sentinel
                b0 = v0 if v0 > b0
              end
            end
            b0 = b1 if b1 > b0
            b2 = b3 if b3 > b2
            b2 > b0 ? b2 : b0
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
