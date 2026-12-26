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
      byte_len = words.to_i64 * 8_i64
      val_buf = AlignedBuffer.allocate(byte_len, pool: pool, zero: true)
      valid_buf : AlignedBuffer? = nil
      val_bm : ValidityBitmap? = nil
      out_valid_bm : ValidityBitmap? = nil

      begin
        valid_buf = AlignedBuffer.allocate(byte_len, pool: pool, zero: true)
        out_val = val_buf.as_ptr(UInt64)
        out_valid = valid_buf.as_ptr(UInt64)
        full_words = len >> 6
        rem = len & 63
        all_valid_acc = UInt64::MAX

        lv_buf = left.values.buffer
        rv_buf = right.values.buffer
        ln_buf = l_valid.try(&.buffer)
        rn_buf = r_valid.try(&.buffer)

        aligned_fast = left.values.bit_offset == 0 && right.values.bit_offset == 0 &&
                       (l_valid.nil? || l_valid.bit_offset == 0) &&
                       (r_valid.nil? || r_valid.bit_offset == 0) &&
                       lv_buf.byte_length >= byte_len && rv_buf.byte_length >= byte_len &&
                       (ln_buf.nil? || ln_buf.byte_length >= byte_len) &&
                       (rn_buf.nil? || rn_buf.byte_length >= byte_len) &&
                       (lv_buf.data_ptr.address & 7_u64) == 0_u64 &&
                       (rv_buf.data_ptr.address & 7_u64) == 0_u64 &&
                       (ln_buf.nil? || (ln_buf.data_ptr.address & 7_u64) == 0_u64) &&
                       (rn_buf.nil? || (rn_buf.data_ptr.address & 7_u64) == 0_u64)

        if aligned_fast
          lv_w = lv_buf.as_ptr(UInt64)
          rv_w = rv_buf.as_ptr(UInt64)
          ln_w = ln_buf.try(&.as_ptr(UInt64))
          rn_w = rn_buf.try(&.as_ptr(UInt64))

          if ln_w && rn_w
            full_words.times do |w|
              av = lv_w[w]
              bv = rv_w[w]
              an = ln_w[w]
              bn = rn_w[w]

              ov = (an & bn) | (an & ~av) | (bn & ~bv)
              out_valid[w] = ov
              out_val[w] = (an & av) & (bn & bv)
              all_valid_acc &= ov
            end
          else
            full_words.times do |w|
              av = lv_w[w]
              bv = rv_w[w]
              an = ln_w ? ln_w[w] : UInt64::MAX
              bn = rn_w ? rn_w[w] : UInt64::MAX

              ov = (an & bn) | (an & ~av) | (bn & ~bv)
              out_valid[w] = ov
              out_val[w] = (an & av) & (bn & bv)
              all_valid_acc &= ov
            end
          end

          if rem > 0
            w = full_words
            av = lv_w[w]
            bv = rv_w[w]
            an = ln_w ? ln_w[w] : UInt64::MAX
            bn = rn_w ? rn_w[w] : UInt64::MAX
            mask = (1_u64 << rem) - 1_u64
            ov = ((an & bn) | (an & ~av) | (bn & ~bv)) & mask
            out_valid[w] = ov
            out_val[w] = ((an & av) & (bn & bv)) & mask
            all_valid_acc &= (ov | ~mask)
          end
        else
          # Word-wise safe fallback for arbitrary bit offsets or short buffers
          lv_ptr = lv_buf.data_ptr
          lv_len = lv_buf.byte_length
          lv_off = left.values.bit_offset.to_i64
          rv_ptr = rv_buf.data_ptr
          rv_len = rv_buf.byte_length
          rv_off = right.values.bit_offset.to_i64
          ln_ptr = ln_buf.try(&.data_ptr)
          ln_len = ln_buf ? ln_buf.byte_length : 0_i64
          ln_off = l_valid ? l_valid.bit_offset.to_i64 : 0_i64
          rn_ptr = rn_buf.try(&.data_ptr)
          rn_len = rn_buf ? rn_buf.byte_length : 0_i64
          rn_off = r_valid ? r_valid.bit_offset.to_i64 : 0_i64

          full_words.times do |w|
            bit_off = w.to_i64 << 6
            av = ValidityBitmap.read_word_at(lv_ptr, lv_len, lv_off + bit_off)
            bv = ValidityBitmap.read_word_at(rv_ptr, rv_len, rv_off + bit_off)
            an = ln_ptr ? ValidityBitmap.read_word_at(ln_ptr, ln_len, ln_off + bit_off) : UInt64::MAX
            bn = rn_ptr ? ValidityBitmap.read_word_at(rn_ptr, rn_len, rn_off + bit_off) : UInt64::MAX

            ov = (an & bn) | (an & ~av) | (bn & ~bv)
            out_valid[w] = ov
            out_val[w] = (an & av) & (bn & bv)
            all_valid_acc &= ov
          end

          if rem > 0
            bit_off = full_words.to_i64 << 6
            av = ValidityBitmap.read_word_at(lv_ptr, lv_len, lv_off + bit_off)
            bv = ValidityBitmap.read_word_at(rv_ptr, rv_len, rv_off + bit_off)
            an = ln_ptr ? ValidityBitmap.read_word_at(ln_ptr, ln_len, ln_off + bit_off) : UInt64::MAX
            bn = rn_ptr ? ValidityBitmap.read_word_at(rn_ptr, rn_len, rn_off + bit_off) : UInt64::MAX
            mask = (1_u64 << rem) - 1_u64
            ov = ((an & bn) | (an & ~av) | (bn & ~bv)) & mask
            out_valid[full_words] = ov
            out_val[full_words] = ((an & av) & (bn & bv)) & mask
            all_valid_acc &= (ov | ~mask)
          end
        end

        if all_valid_acc == UInt64::MAX
          valid_buf.release
          valid_buf = nil
        else
          vb = valid_buf
          valid_buf = nil
          out_valid_bm = ValidityBitmap.new(vb, 0, len)
        end

        val_bm = ValidityBitmap.new(val_buf, 0, len)
        BooleanArray.new(val_bm, out_valid_bm, len)
      rescue ex
        out_valid_bm.try(&.release)
        valid_buf.try(&.release)
        if bm = val_bm
          bm.release
        else
          val_buf.release
        end
        raise ex
      end
    ensure
      Arrow.keep_alive(left, right)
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
      byte_len = words.to_i64 * 8_i64
      val_buf = AlignedBuffer.allocate(byte_len, pool: pool, zero: true)
      valid_buf : AlignedBuffer? = nil
      val_bm : ValidityBitmap? = nil
      out_valid_bm : ValidityBitmap? = nil

      begin
        valid_buf = AlignedBuffer.allocate(byte_len, pool: pool, zero: true)
        out_val = val_buf.as_ptr(UInt64)
        out_valid = valid_buf.as_ptr(UInt64)
        full_words = len >> 6
        rem = len & 63
        all_valid_acc = UInt64::MAX

        lv_buf = left.values.buffer
        rv_buf = right.values.buffer
        ln_buf = l_valid.try(&.buffer)
        rn_buf = r_valid.try(&.buffer)

        aligned_fast = left.values.bit_offset == 0 && right.values.bit_offset == 0 &&
                       (l_valid.nil? || l_valid.bit_offset == 0) &&
                       (r_valid.nil? || r_valid.bit_offset == 0) &&
                       lv_buf.byte_length >= byte_len && rv_buf.byte_length >= byte_len &&
                       (ln_buf.nil? || ln_buf.byte_length >= byte_len) &&
                       (rn_buf.nil? || rn_buf.byte_length >= byte_len) &&
                       (lv_buf.data_ptr.address & 7_u64) == 0_u64 &&
                       (rv_buf.data_ptr.address & 7_u64) == 0_u64 &&
                       (ln_buf.nil? || (ln_buf.data_ptr.address & 7_u64) == 0_u64) &&
                       (rn_buf.nil? || (rn_buf.data_ptr.address & 7_u64) == 0_u64)

        if aligned_fast
          lv_w = lv_buf.as_ptr(UInt64)
          rv_w = rv_buf.as_ptr(UInt64)
          ln_w = ln_buf.try(&.as_ptr(UInt64))
          rn_w = rn_buf.try(&.as_ptr(UInt64))

          if ln_w && rn_w
            full_words.times do |w|
              av = lv_w[w]
              bv = rv_w[w]
              an = ln_w[w]
              bn = rn_w[w]

              a_true = an & av
              b_true = bn & bv
              ov = (an & bn) | a_true | b_true
              out_valid[w] = ov
              out_val[w] = a_true | b_true
              all_valid_acc &= ov
            end
          else
            full_words.times do |w|
              av = lv_w[w]
              bv = rv_w[w]
              an = ln_w ? ln_w[w] : UInt64::MAX
              bn = rn_w ? rn_w[w] : UInt64::MAX

              a_true = an & av
              b_true = bn & bv
              ov = (an & bn) | a_true | b_true
              out_valid[w] = ov
              out_val[w] = a_true | b_true
              all_valid_acc &= ov
            end
          end

          if rem > 0
            w = full_words
            av = lv_w[w]
            bv = rv_w[w]
            an = ln_w ? ln_w[w] : UInt64::MAX
            bn = rn_w ? rn_w[w] : UInt64::MAX
            mask = (1_u64 << rem) - 1_u64
            a_true = an & av
            b_true = bn & bv
            ov = ((an & bn) | a_true | b_true) & mask
            out_valid[w] = ov
            out_val[w] = (a_true | b_true) & mask
            all_valid_acc &= (ov | ~mask)
          end
        else
          lv_ptr = lv_buf.data_ptr
          lv_len = lv_buf.byte_length
          lv_off = left.values.bit_offset.to_i64
          rv_ptr = rv_buf.data_ptr
          rv_len = rv_buf.byte_length
          rv_off = right.values.bit_offset.to_i64
          ln_ptr = ln_buf.try(&.data_ptr)
          ln_len = ln_buf ? ln_buf.byte_length : 0_i64
          ln_off = l_valid ? l_valid.bit_offset.to_i64 : 0_i64
          rn_ptr = rn_buf.try(&.data_ptr)
          rn_len = rn_buf ? rn_buf.byte_length : 0_i64
          rn_off = r_valid ? r_valid.bit_offset.to_i64 : 0_i64

          full_words.times do |w|
            bit_off = w.to_i64 << 6
            av = ValidityBitmap.read_word_at(lv_ptr, lv_len, lv_off + bit_off)
            bv = ValidityBitmap.read_word_at(rv_ptr, rv_len, rv_off + bit_off)
            an = ln_ptr ? ValidityBitmap.read_word_at(ln_ptr, ln_len, ln_off + bit_off) : UInt64::MAX
            bn = rn_ptr ? ValidityBitmap.read_word_at(rn_ptr, rn_len, rn_off + bit_off) : UInt64::MAX

            a_true = an & av
            b_true = bn & bv
            ov = (an & bn) | a_true | b_true
            out_valid[w] = ov
            out_val[w] = a_true | b_true
            all_valid_acc &= ov
          end

          if rem > 0
            bit_off = full_words.to_i64 << 6
            av = ValidityBitmap.read_word_at(lv_ptr, lv_len, lv_off + bit_off)
            bv = ValidityBitmap.read_word_at(rv_ptr, rv_len, rv_off + bit_off)
            an = ln_ptr ? ValidityBitmap.read_word_at(ln_ptr, ln_len, ln_off + bit_off) : UInt64::MAX
            bn = rn_ptr ? ValidityBitmap.read_word_at(rn_ptr, rn_len, rn_off + bit_off) : UInt64::MAX
            mask = (1_u64 << rem) - 1_u64
            a_true = an & av
            b_true = bn & bv
            ov = ((an & bn) | a_true | b_true) & mask
            out_valid[full_words] = ov
            out_val[full_words] = (a_true | b_true) & mask
            all_valid_acc &= (ov | ~mask)
          end
        end

        if all_valid_acc == UInt64::MAX
          valid_buf.release
          valid_buf = nil
        else
          vb = valid_buf
          valid_buf = nil
          out_valid_bm = ValidityBitmap.new(vb, 0, len)
        end

        val_bm = ValidityBitmap.new(val_buf, 0, len)
        BooleanArray.new(val_bm, out_valid_bm, len)
      rescue ex
        out_valid_bm.try(&.release)
        valid_buf.try(&.release)
        if bm = val_bm
          bm.release
        else
          val_buf.release
        end
        raise ex
      end
    ensure
      Arrow.keep_alive(left, right)
    end

    # SQL three-valued NOT (`NOT null => null`).
    def not_bool(
      input : BooleanArray,
      pool : MemoryPool = MemoryPool.default,
    ) : BooleanArray
      not_vals = input.values.bitwise_not(pool)
      ret_valid : ValidityBitmap? = nil
      begin
        ret_valid = input.validity.try(&.retain)
        BooleanArray.new(not_vals, ret_valid, input.length)
      rescue ex
        ret_valid.try(&.release)
        not_vals.release
        raise ex
      end
    end
  end
end
