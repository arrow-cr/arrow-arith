require "arrow-array"

module Arrow
  module Kernels
    extend self

    # SQL three-valued Kleene AND (word-wise branchless over 64 rows per iteration):
    #   false AND null  => false (valid!)
    #   true  AND null  => null
    #   null  AND null  => null
    def and_kleene(
      left : BooleanArray,
      right : BooleanArray,
      pool : MemoryPool = MemoryPool.default,
    ) : BooleanArray
      raise ArgumentError.new("Array length mismatch: #{left.length} vs #{right.length}") unless left.length == right.length

      len = left.length
      l_valid = left.validity
      r_valid = right.validity

      # Fast path: neither side has nulls -> single bitwise AND
      if l_valid.nil? && r_valid.nil?
        return BooleanArray.new(left.values.bitwise_and(right.values, pool), nil, len)
      end

      words = ValidityBitmap.words_for_bits(len)
      val_buf = AlignedBuffer.allocate(words * 8, pool: pool, zero: true)
      valid_buf = AlignedBuffer.allocate(words * 8, pool: pool, zero: true)

      if left.values.bit_offset == 0 && right.values.bit_offset == 0 &&
         (l_valid.nil? || l_valid.bit_offset == 0) &&
         (r_valid.nil? || r_valid.bit_offset == 0)
        lv_w = left.values.buffer.as_ptr(UInt64)
        rv_w = right.values.buffer.as_ptr(UInt64)
        ln_w = l_valid.try(&.buffer.as_ptr(UInt64))
        rn_w = r_valid.try(&.buffer.as_ptr(UInt64))
        out_val = val_buf.as_ptr(UInt64)
        out_valid = valid_buf.as_ptr(UInt64)

        words.times do |w|
          av = lv_w[w]
          bv = rv_w[w]
          an = ln_w ? ln_w[w] : UInt64::MAX
          bn = rn_w ? rn_w[w] : UInt64::MAX

          a_false = an & ~av
          b_false = bn & ~bv
          out_valid[w] = (an & bn) | a_false | b_false
          out_val[w] = (an & av) & (bn & bv)
        end

        rem = len & 63
        if rem > 0
          mask = (1_u64 << rem) - 1_u64
          out_val[len >> 6] &= mask
          out_valid[len >> 6] &= mask
        end
      else
        # Arbitrary bit-offset fallback (sliced bitmaps)
        vp = val_buf.data_ptr
        np = valid_buf.data_ptr
        len.times do |i|
          an = left.valid?(i)
          bn = right.valid?(i)
          av = an && left.values.valid?(i)
          bv = bn && right.values.valid?(i)
          a_false = an && !av
          b_false = bn && !bv
          if (an && bn) || a_false || b_false
            np[i >> 3] |= (1_u8 << (i & 7))
            vp[i >> 3] |= (1_u8 << (i & 7)) if av && bv
          end
        end
      end

      vb = ValidityBitmap.new(valid_buf, 0, len)
      if vb.all_valid?
        vb.release
        BooleanArray.new(ValidityBitmap.new(val_buf, 0, len), nil, len)
      else
        BooleanArray.new(ValidityBitmap.new(val_buf, 0, len), vb, len)
      end
    end

    # SQL three-valued Kleene OR (word-wise branchless over 64 rows per iteration):
    #   true  OR null  => true (valid!)
    #   false OR null  => null
    #   null  OR null  => null
    def or_kleene(
      left : BooleanArray,
      right : BooleanArray,
      pool : MemoryPool = MemoryPool.default,
    ) : BooleanArray
      raise ArgumentError.new("Array length mismatch: #{left.length} vs #{right.length}") unless left.length == right.length

      len = left.length
      l_valid = left.validity
      r_valid = right.validity

      if l_valid.nil? && r_valid.nil?
        return BooleanArray.new(left.values.bitwise_or(right.values, pool), nil, len)
      end

      words = ValidityBitmap.words_for_bits(len)
      val_buf = AlignedBuffer.allocate(words * 8, pool: pool, zero: true)
      valid_buf = AlignedBuffer.allocate(words * 8, pool: pool, zero: true)

      if left.values.bit_offset == 0 && right.values.bit_offset == 0 &&
         (l_valid.nil? || l_valid.bit_offset == 0) &&
         (r_valid.nil? || r_valid.bit_offset == 0)
        lv_w = left.values.buffer.as_ptr(UInt64)
        rv_w = right.values.buffer.as_ptr(UInt64)
        ln_w = l_valid.try(&.buffer.as_ptr(UInt64))
        rn_w = r_valid.try(&.buffer.as_ptr(UInt64))
        out_val = val_buf.as_ptr(UInt64)
        out_valid = valid_buf.as_ptr(UInt64)

        words.times do |w|
          av = lv_w[w]
          bv = rv_w[w]
          an = ln_w ? ln_w[w] : UInt64::MAX
          bn = rn_w ? rn_w[w] : UInt64::MAX

          a_true = an & av
          b_true = bn & bv
          out_valid[w] = (an & bn) | a_true | b_true
          out_val[w] = a_true | b_true
        end

        rem = len & 63
        if rem > 0
          mask = (1_u64 << rem) - 1_u64
          out_val[len >> 6] &= mask
          out_valid[len >> 6] &= mask
        end
      else
        vp = val_buf.data_ptr
        np = valid_buf.data_ptr
        len.times do |i|
          an = left.valid?(i)
          bn = right.valid?(i)
          a_true = an && left.values.valid?(i)
          b_true = bn && right.values.valid?(i)
          if (an && bn) || a_true || b_true
            np[i >> 3] |= (1_u8 << (i & 7))
            vp[i >> 3] |= (1_u8 << (i & 7)) if a_true || b_true
          end
        end
      end

      vb = ValidityBitmap.new(valid_buf, 0, len)
      if vb.all_valid?
        vb.release
        BooleanArray.new(ValidityBitmap.new(val_buf, 0, len), nil, len)
      else
        BooleanArray.new(ValidityBitmap.new(val_buf, 0, len), vb, len)
      end
    end

    # SQL three-valued NOT (`NOT null => null`).
    def not_bool(
      input : BooleanArray,
      pool : MemoryPool = MemoryPool.default,
    ) : BooleanArray
      BooleanArray.new(input.values.bitwise_not(pool), input.validity.try(&.retain), input.length)
    end
  end
end
