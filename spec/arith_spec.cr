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
end
