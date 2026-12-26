require "./spec_helper"

private alias K = Arrow::Kernels

describe "Arrow Arithmetic, Bitwise, Boolean & Aggregate Kernels" do
  it "performs vectorized arithmetic with null propagation and checked integer division" do
    with_checked_pool do |pool|
      a = Arrow::Int64Array.from_nullable([10_i64, 20_i64, nil, 40_i64], pool: pool)
      b = Arrow::Int64Array.from_nullable([2_i64, nil, 5_i64, 8_i64], pool: pool)

      sum = K.add(a, b, pool)
      sum.to_a.should eq([12_i64, nil, nil, 48_i64])

      prod = K.mul_scalar(a, 3_i64, pool)
      prod.to_a.should eq([30_i64, 60_i64, nil, 120_i64])

      quot = K.div(a, b, pool)
      quot.to_a.should eq([5_i64, nil, nil, 5_i64])

      zero_b = Arrow::Int64Array.from_values([2_i64, 0_i64, 5_i64, 8_i64], pool: pool)
      expect_raises(Arrow::ArithmeticError) do
        K.div(a, zero_b, pool)
      end

      zero_b.release
      quot.release
      prod.release
      sum.release
      b.release
      a.release
    end
  end

  it "supports rem/mod, neg, div_scalar, sub_scalar_left, div_scalar_left, bitwise ops, and checked arithmetic" do
    with_checked_pool do |pool|
      a = Arrow::Int64Array.from_nullable([10_i64, -7_i64, nil, 15_i64], pool: pool)
      b = Arrow::Int64Array.from_nullable([3_i64, 3_i64, 2_i64, 4_i64], pool: pool)

      r = K.rem(a, b, pool)
      r.to_a.should eq([1_i64, -1_i64, nil, 3_i64])
      r.release

      m = K.mod(a, b, pool)
      m.to_a.should eq([1_i64, -1_i64, nil, 3_i64])
      m.release

      n = K.neg(a, pool)
      n.to_a.should eq([-10_i64, 7_i64, nil, -15_i64])
      n.release

      ds = K.div_scalar(a, 2_i64, pool)
      ds.to_a.should eq([5_i64, -3_i64, nil, 7_i64])
      ds.release

      sl = K.sub_scalar_left(100_i64, a, pool)
      sl.to_a.should eq([90_i64, 107_i64, nil, 85_i64])
      sl.release

      dl = K.div_scalar_left(100_i64, b, pool)
      dl.to_a.should eq([33_i64, 33_i64, 50_i64, 25_i64])
      dl.release

      x = Arrow::Int32Array.from_nullable([0b1100_i32, 0b1010_i32, nil], pool: pool)
      y = Arrow::Int32Array.from_nullable([0b1010_i32, 0b0110_i32, 1_i32], pool: pool)
      sh = Arrow::Int32Array.from_values([2_i32, 1_i32, 1_i32], pool: pool)

      ba = K.bit_and(x, y, pool)
      ba.to_a.should eq([0b1000_i32, 0b0010_i32, nil])
      ba.release

      bo = K.bit_or(x, y, pool)
      bo.to_a.should eq([0b1110_i32, 0b1110_i32, nil])
      bo.release

      bx = K.bit_xor(x, y, pool)
      bx.to_a.should eq([0b0110_i32, 0b1100_i32, nil])
      bx.release

      bsl = K.shl(x, sh, pool)
      bsl.to_a.should eq([0b110000_i32, 0b10100_i32, nil])
      bsl.release

      bsr = K.shr(x, sh, pool)
      bsr.to_a.should eq([0b11_i32, 0b101_i32, nil])
      bsr.release

      sh.release
      y.release
      x.release

      c1 = Arrow::Int8Array.from_nullable([100_i8, 120_i8, nil], pool: pool)
      c2 = Arrow::Int8Array.from_nullable([20_i8, 10_i8, 50_i8], pool: pool)
      expect_raises(Arrow::ArithmeticError) { K.add_checked(c1, c2, pool) }
      expect_raises(Arrow::ArithmeticError) { K.mul_checked(c1, c2, pool) }

      c3 = Arrow::Int8Array.from_nullable([-120_i8, nil], pool: pool)
      c4 = Arrow::Int8Array.from_nullable([20_i8, 50_i8], pool: pool)
      expect_raises(Arrow::ArithmeticError) { K.sub_checked(c3, c4, pool) }

      c5 = Arrow::Int8Array.from_nullable([10_i8, nil], pool: pool)
      c6 = Arrow::Int8Array.from_nullable([5_i8, 100_i8], pool: pool)
      ok_add = K.add_checked(c5, c6, pool)
      ok_add.to_a.should eq([15_i8, nil])
      ok_add.release
      ok_sub = K.sub_checked(c5, c6, pool)
      ok_sub.to_a.should eq([5_i8, nil])
      ok_sub.release
      ok_mul = K.mul_checked(c5, c6, pool)
      ok_mul.to_a.should eq([50_i8, nil])
      ok_mul.release

      c6.release
      c5.release
      c4.release
      c3.release
      c2.release
      c1.release
      b.release
      a.release
    end
  end

  it "supports Decimal128 add/sub/mul/div/neg with zero leaks" do
    with_checked_pool do |pool|
      d1 = Arrow::Decimal128Array.from_nullable([1000_i128, nil, -250_i128], 18, 2, pool: pool)
      d2 = Arrow::Decimal128Array.from_nullable([400_i128, 100_i128, 50_i128], 18, 2, pool: pool)

      sum = K.add(d1, d2, pool)
      sum.to_a.should eq([1400_i128, nil, -200_i128])
      sum.format_value(0).should eq("14.00")
      sum.release

      diff = K.sub(d1, d2, pool)
      diff.to_a.should eq([600_i128, nil, -300_i128])
      diff.release

      prod = K.mul(d1, d2, pool)
      prod.scale.should eq(4_i8)
      prod.to_a.should eq([400_000_i128, nil, -12_500_i128])
      prod.format_value(0).should eq("40.0000")
      prod.release

      quot = K.div(d1, d2, pool)
      quot.scale.should eq(2_i8)
      quot.to_a.should eq([250_i128, nil, -500_i128])
      quot.format_value(0).should eq("2.50")
      quot.format_value(2).should eq("-5.00")
      quot.release

      negd = K.neg(d1, pool)
      negd.to_a.should eq([-1000_i128, nil, 250_i128])
      negd.release

      dz = Arrow::Decimal128Array.from_values([0_i128, 1_i128, 1_i128], 18, 2, pool: pool)
      expect_raises(Arrow::ArithmeticError) { K.div(d1, dz, pool) }
      dz.release

      d2.release
      d1.release
    end
  end

  it "evaluates SQL Kleene three-valued boolean logic" do
    with_checked_pool do |pool|
      left = Arrow::BooleanArray.from_nullable([true, true, true, false, false, false, nil, nil, nil], pool: pool)
      right = Arrow::BooleanArray.from_nullable([true, false, nil, true, false, nil, true, false, nil], pool: pool)

      and_res = K.and_kleene(left, right, pool)
      and_res.to_a.should eq([true, false, nil, false, false, false, nil, false, nil])

      or_res = K.or_kleene(left, right, pool)
      or_res.to_a.should eq([true, true, true, true, false, nil, true, nil, nil])

      not_res = K.not_bool(left, pool)
      not_res.to_a.should eq([false, false, false, true, true, true, nil, nil, nil])

      not_res.release
      or_res.release
      and_res.release
      right.release
      left.release
    end
  end

  it "computes selection-aware sum, min, and max with nulls" do
    with_checked_pool do |pool|
      arr = Arrow::Int64Array.from_nullable([10_i64, nil, -5_i64, 42_i64, 3_i64], pool: pool)
      K.sum(arr).should eq(50_i64)
      K.min(arr).should eq(-5_i64)
      K.max(arr).should eq(42_i64)

      sel = Arrow::SelectionVector.from_indices([0_u32, 1_u32, 4_u32], pool: pool)
      K.sum(arr, sel).should eq(13_i64)
      K.min(arr, sel).should eq(3_i64)
      K.max(arr, sel).should eq(10_i64)

      all_nulls = Arrow::Int64Array.from_nullable([nil, nil] of Int64?, pool: pool)
      K.sum(all_nulls).should be_nil
      K.min(all_nulls).should be_nil
      K.max(all_nulls).should be_nil

      all_nulls.release
      sel.release
      arr.release
    end
  end

  it "uses IEEE-754 fmod for Float32/Float64 rem and rem_scalar without crashing on zero or NULL rows" do
    with_checked_pool do |pool|
      # Include NULL row with 0.0 in underlying buffer AND valid row dividing by 0.0
      a64 = Arrow::Float64Array.from_nullable([10.0, -7.0, 7.0, nil, 5.0], pool: pool)
      b64 = Arrow::Float64Array.from_nullable([3.0, 3.0, -3.0, nil, 0.0], pool: pool)
      r64 = K.rem(a64, b64, pool)
      r64[0].should eq(1.0)
      r64[1].should eq(-1.0)
      r64[2].should eq(1.0)
      r64[3].should be_nil
      r64[4].not_nil!.nan?.should be_true
      r64.release

      rs64 = K.rem_scalar(a64, 0.0, pool)
      rs64[0].not_nil!.nan?.should be_true
      rs64[3].should be_nil
      rs64.release
      b64.release
      a64.release

      a32 = Arrow::Float32Array.from_nullable([-7.0_f32, nil, 5.0_f32], pool: pool)
      b32 = Arrow::Float32Array.from_nullable([3.0_f32, nil, 0.0_f32], pool: pool)
      r32 = K.rem(a32, b32, pool)
      r32[0].should eq(-1.0_f32)
      r32[1].should be_nil
      r32[2].not_nil!.nan?.should be_true
      r32.release
      b32.release
      a32.release
    end
  end

  it "handles Decimal128 scale differences > 38 and derives precision properly on mismatched scales" do
    with_checked_pool do |pool|
      # Scale diff = 50 (> 38): zero and null succeed, non-zero raises ArithmeticError (not IndexError!)
      d_neg = Arrow::Decimal128Array.from_nullable([0_i128, nil], 10, -30, pool: pool)
      d_pos = Arrow::Decimal128Array.from_nullable([123_i128, 456_i128], 25, 20, pool: pool)
      ok = K.add(d_neg, d_pos, pool)
      ok[0].should eq(123_i128)
      ok[1].should be_nil
      ok.release

      d_nonzero = Arrow::Decimal128Array.from_values([1_i128, 0_i128], 10, -30, pool: pool)
      expect_raises(Arrow::ArithmeticError) { K.add(d_nonzero, d_pos, pool) }
      d_nonzero.release
      d_pos.release
      d_neg.release

      # Precision derivation on mismatched scales: Decimal(5, 0) + Decimal(5, 2) -> 1000 + 0.01 = 1000.01
      left = Arrow::Decimal128Array.from_values([1000_i128], 5, 0, pool: pool)
      right = Arrow::Decimal128Array.from_values([1_i128], 5, 2, pool: pool)
      res = K.add(left, right, pool)
      res.scale.should eq(2_i8)
      res.precision.should eq(8_u8)
      res.format_value(0).should eq("1000.01")
      res.release
      right.release
      left.release
    end
  end

  it "supports neg_checked raising ArithmeticError on T::MIN while skipping NULLs" do
    with_checked_pool do |pool|
      ok_arr = Arrow::Int8Array.from_nullable([Int8::MAX, nil, -1_i8], pool: pool)
      res = K.neg_checked(ok_arr, pool)
      res.to_a.should eq([-127_i8, nil, 1_i8])
      res.release
      ok_arr.release

      # Valid T::MIN raises ArithmeticError with zero leaks
      bad_arr = Arrow::Int64Array.from_nullable([1_i64, Int64::MIN], pool: pool)
      expect_raises(Arrow::ArithmeticError) { K.neg_checked(bad_arr, pool) }
      bad_arr.release

      # Null slot containing T::MIN in underlying buffer does not raise
      buf = Arrow::AlignedBuffer.allocate(2_i64 * sizeof(Int64), pool: pool)
      ptr = buf.as_ptr(Int64)
      ptr[0] = Int64::MIN
      ptr[1] = 5_i64
      vbm = Arrow::ValidityBitmap.from_bools([false, true], pool: pool)
      null_min = Arrow::Int64Array.new(buf, 2, vbm)
      res2 = K.neg_checked(null_min, pool)
      res2.to_a.should eq([nil, -5_i64])
      res2.release
      null_min.release
    end
  end

  it "computes deterministic IEEE min/max with NaNs, overflow-checked integer sum, and selection bounds checks" do
    with_checked_pool do |pool|
      # Order-independent float NaN handling
      f1 = Arrow::Float64Array.from_values([Float64::NAN, 1.0, -5.0, 3.0], pool: pool)
      f2 = Arrow::Float64Array.from_values([1.0, Float64::NAN, 3.0, -5.0], pool: pool)
      K.min(f1).should eq(-5.0)
      K.min(f2).should eq(-5.0)
      K.max(f1).should eq(3.0)
      K.max(f2).should eq(3.0)

      all_nan = Arrow::Float64Array.from_nullable([nil, Float64::NAN, Float64::NAN], pool: pool)
      K.min(all_nan).not_nil!.nan?.should be_true
      K.max(all_nan).not_nil!.nan?.should be_true
      all_nan.release
      f2.release
      f1.release

      # Narrow integers sum in 64 bits
      i8_wide = Arrow::Int8Array.from_values([100_i8, 50_i8], pool: pool)
      K.sum(i8_wide).should eq(150_i64)
      i8_wide.release

      i64_ov = Arrow::Int64Array.from_values([Int64::MAX, 1_i64], pool: pool)
      expect_raises(Arrow::ArithmeticError) { K.sum(i64_ov) }
      i64_ov.release

      u64_ov = Arrow::UInt64Array.from_values([UInt64::MAX, 1_u64], pool: pool)
      expect_raises(Arrow::ArithmeticError) { K.sum(u64_ov) }
      u64_ov.release

      # Intermediate exceeds Int8 but final exact sum fits in Int8
      i8_exact = Arrow::Int8Array.from_values([100_i8, 100_i8, -100_i8], pool: pool)
      K.sum(i8_exact).should eq(100_i8)
      i8_exact.release

      # SelectionVector bounds check
      small = Arrow::Int64Array.from_values([1_i64, 2_i64], pool: pool)
      bad_sel = Arrow::SelectionVector.from_indices([0_u32, 2_u32], pool: pool)
      expect_raises(Arrow::IndexOutOfBoundsError) { K.sum(small, bad_sel) }
      expect_raises(Arrow::IndexOutOfBoundsError) { K.min(small, bad_sel) }
      expect_raises(Arrow::IndexOutOfBoundsError) { K.max(small, bad_sel) }
      bad_sel.release
      small.release
    end
  end

  it "handles Kleene boolean ops on sliced bitmaps, short buffers, and all-valid elimination" do
    with_checked_pool do |pool|
      # All-valid elimination: false AND null => false (validity becomes nil!)
      a = Arrow::BooleanArray.from_nullable([false, nil, false, false], pool: pool)
      b = Arrow::BooleanArray.from_nullable([nil, false, true, false], pool: pool)
      res = K.and_kleene(a, b, pool)
      res.validity.should be_nil
      res.to_a.should eq([false, false, false, false])
      res.release
      b.release
      a.release

      # Sliced bitmaps with unaligned bit_offset across > 64 bits
      full_a = Arrow::BooleanArray.from_nullable(Array(Bool?).new(140) { |i| i % 3 == 0 ? nil : i.even? }, pool: pool)
      full_b = Arrow::BooleanArray.from_nullable(Array(Bool?).new(140) { |i| i % 5 == 0 ? nil : (i % 2 == 1) }, pool: pool)
      sa = full_a.slice(5, 130)
      sb = full_b.slice(7, 130)

      and_s = K.and_kleene(sa, sb, pool)
      or_s = K.or_kleene(sa, sb, pool)
      130.times do |i|
        av = sa[i]
        bv = sb[i]
        exp_and = if av == false || bv == false
                    false
                  elsif av.nil? || bv.nil?
                    nil
                  else
                    true
                  end
        exp_or = if av == true || bv == true
                   true
                 elsif av.nil? || bv.nil?
                   nil
                 else
                   false
                 end
        and_s[i].should eq(exp_and)
        or_s[i].should eq(exp_or)
      end

      or_s.release
      and_s.release
      sb.release
      sa.release
      full_b.release
      full_a.release
    end
  end

  it "computes multi-word nullable sum/min/max, exact Int64/UInt64 split-sum overflow checks, and word-wise div" do
    with_checked_pool do |pool|
      n = 260
      i64_vals = Array(Int64?).new(n) { |i| i % 7 == 0 ? nil : (i.to_i64 * 1000_i64 - 130_000_i64) }
      i64_arr = Arrow::Int64Array.from_nullable(i64_vals, pool: pool)
      non_nil_i64 = i64_vals.compact
      K.sum(i64_arr).should eq(non_nil_i64.sum)
      K.min(i64_arr).should eq(non_nil_i64.min)
      K.max(i64_arr).should eq(non_nil_i64.max)
      i64_arr.release

      # Edge Int64 values for 32-bit split sum (Int64::MIN + Int64::MAX == -1)
      edge_i64 = Arrow::Int64Array.from_values([Int64::MIN, Int64::MAX, -1_i64, 1_i64], pool: pool)
      K.sum(edge_i64).should eq(-1_i64)
      edge_i64.release

      # Multi-word Float64 nullable sum/min/max + -Infinity vs all-NaN
      f64_vals = Array(Float64?).new(n) { |i| i % 9 == 0 ? nil : (i == 5 ? Float64::NAN : (i.to_f64 - 100.5)) }
      f64_arr = Arrow::Float64Array.from_nullable(f64_vals, pool: pool)
      valid_f64 = f64_vals.compact.reject(&.nan?)
      K.min(f64_arr).should eq(valid_f64.min)
      K.max(f64_arr).should eq(valid_f64.max)
      f64_arr.release

      ninf_arr = Arrow::Float64Array.from_values([Float64::NAN, -Float64::INFINITY, Float64::NAN], pool: pool)
      K.max(ninf_arr).should eq(-Float64::INFINITY)
      ninf_arr.release

      pinf_arr = Arrow::Float64Array.from_values([Float64::NAN, Float64::INFINITY, Float64::NAN], pool: pool)
      K.min(pinf_arr).should eq(Float64::INFINITY)
      pinf_arr.release

      # Multi-word nullable integer div (including zero in NULL slot)
      d_a = Arrow::Int64Array.from_nullable(Array(Int64?).new(n) { |i| i % 5 == 0 ? nil : (i.to_i64 * 10_i64) }, pool: pool)
      d_b = Arrow::Int64Array.from_nullable(Array(Int64?).new(n) { |i| i % 5 == 0 ? 0_i64 : ((i % 7) + 1).to_i64 }, pool: pool)
      q = K.div(d_a, d_b, pool)
      n.times do |i|
        if i % 5 == 0
          q[i].should be_nil
        else
          q[i].should eq((i.to_i64 * 10_i64).unsafe_div(((i % 7) + 1).to_i64))
        end
      end
      q.release
      d_b.release
      d_a.release
    end
  end

  it "converts operands with different time units exactly instead of mixing raw ticks" do
    with_checked_pool do |pool|
      typed = ->(value : Int64, type : Arrow::DataType) do
        raw = Arrow::Int64Array.from_values([value], pool: pool)
        Arrow::Int64Array.new(raw.values, 1, nil, type)
      end
      sec = typed.call(1_i64, Arrow::DataType.timestamp(Arrow::TimeUnit::Second))
      ms = typed.call(500_i64, Arrow::DataType.duration(Arrow::TimeUnit::Millisecond))

      {
        K.add(sec, ms, pool)         => 1500_i64,
        K.sub(sec, ms, pool)         => 500_i64,
        K.add_checked(sec, ms, pool) => 1500_i64,
        K.sub_checked(sec, ms, pool) => 500_i64,
      }.each do |got, want|
        got.to_a.should eq([want])
        got.data_type.should eq(Arrow::DataType.timestamp(Arrow::TimeUnit::Millisecond))
        got.release
      end
      expect_raises(Arrow::TypeError, /not defined/) { K.div(sec, ms, pool) }
      expect_raises(Arrow::TypeError, /not defined/) { K.rem(sec, ms, pool) }

      # Same unit, or a plain integer operand, keeps the type of the timestamp.
      two = typed.call(2_i64, Arrow::DataType.duration(Arrow::TimeUnit::Second))
      raw = typed.call(3_i64, Arrow::DataType.int64)
      [two, raw].each do |other|
        sum = K.add(sec, other, pool)
        sum.to_a.should eq([1_i64 + other[0].not_nil!])
        sum.data_type.should eq(sec.data_type)
        sum.release
      end

      [sec, ms, two, raw].each(&.release)
    end
  end

  it "keeps float sums accurate over many rows (dense, nullable, sliced and selected)" do
    with_checked_pool do |pool|
      n = 1_000_000
      f32 = Arrow::Float32Array.from_values(Array.new(n, 0.1_f32), pool: pool)
      f64 = Arrow::Float64Array.from_values(Array.new(n, 0.1), pool: pool)
      f32_nulls = Arrow::Float32Array.from_nullable(Array(Float32?).new(n) { |i| i % 4 == 0 ? nil : 0.1_f32 }, pool: pool)
      sliced = f32_nulls.slice(3, n - 3).as(Arrow::Float32Array)
      all = Arrow::SelectionVector.from_indices(Array(UInt32).new(n, &.to_u32), pool: pool)

      K.sum(f32).not_nil!.should be_close(100_000.0_f32, 0.01)
      K.sum(f32, all).not_nil!.should be_close(100_000.0_f32, 0.01)
      K.sum(f32_nulls).not_nil!.should be_close(75_000.0_f32, 0.01)
      K.sum(f32_nulls, all).not_nil!.should be_close(75_000.0_f32, 0.01)
      # The slice drops rows 0..2, two of which are valid.
      K.sum(sliced).not_nil!.should be_close(74_999.8_f32, 0.01)
      K.sum(f64).not_nil!.should be_close(100_000.0, 1e-9)
      K.sum(f64, all).not_nil!.should be_close(100_000.0, 1e-9)

      inf = Arrow::Float64Array.from_values(Array.new(200) { |i| i == 70 ? Float64::INFINITY : 1.0 }, pool: pool)
      nan = Arrow::Float64Array.from_values(Array.new(200) { |i| i == 199 ? Float64::NAN : 1.0 }, pool: pool)
      K.sum(inf).should eq(Float64::INFINITY)
      K.sum(nan).not_nil!.nan?.should be_true

      all.release
      [sliced, f32, f64, f32_nulls, inf, nan].each(&.release)
    end
  end
end
