require "./spec_helper"
require "big"

private alias K = Arrow::Kernels
private alias DT = Arrow::DataType
private alias Op = Arrow::Kernels::ArithmeticOp

private S  = Arrow::TimeUnit::Second
private MS = Arrow::TimeUnit::Millisecond
private NS = Arrow::TimeUnit::Nanosecond

private def ticks(values : Array(Int64?), type : DT, pool) : Arrow::Int64Array
  raw = Arrow::Int64Array.from_nullable(values, pool: pool)
  Arrow::Int64Array.new(raw.values, raw.length, raw.validity, type)
end

private def days(values : Array(Int32?), pool) : Arrow::Int32Array
  raw = Arrow::Int32Array.from_nullable(values, pool: pool)
  Arrow::Int32Array.new(raw.values, raw.length, raw.validity, DT.date32)
end

private def decimals(values : Array(Int128?), precision, scale, pool) : Arrow::Decimal128Array
  Arrow::Decimal128Array.from_nullable(values, precision, scale, pool: pool)
end

# Runs `arithmetic`, returns `{type, values}` and releases everything.
private def calc(op : Op, left : Arrow::ColumnArray, right : Arrow::ColumnArray, pool)
  result = K.arithmetic(op, left, right, pool)
  values = case result
           when Arrow::Int64Array      then result.to_a.map(&.try(&.to_i128))
           when Arrow::Int32Array      then result.to_a.map(&.try(&.to_i128))
           when Arrow::Decimal128Array then result.to_a
           when Arrow::Float64Array    then result.to_a
           else                             raise "unexpected #{result.class}"
           end
  {result.data_type, values}
ensure
  result.try(&.release)
  left.release
  right.release
end

describe "Arrow::Kernels.arithmetic" do
  it "gives temporal operations their logical result type in the finer unit" do
    with_checked_pool do |pool|
      ts_s = -> { ticks([90_061_i64, -5_i64, nil], DT.timestamp(S), pool).as(Arrow::ColumnArray) }
      ts_ms = -> { ticks([1_500_i64, -7_i64, 0_i64], DT.timestamp(MS), pool).as(Arrow::ColumnArray) }
      ts_utc = -> { ticks([1_i64, 2_i64, 3_i64], DT.timestamp(S, "UTC"), pool).as(Arrow::ColumnArray) }
      dur_ms = -> { ticks([1_500_i64, -7_i64, 1_i64], DT.duration(MS), pool).as(Arrow::ColumnArray) }
      dur_s = -> { ticks([60_i64, -7_i64, 1_i64], DT.duration(S), pool).as(Arrow::ColumnArray) }
      date = -> { days([1, -1, nil], pool).as(Arrow::ColumnArray) }
      int = -> { Arrow::Int16Array.from_values([2_i16, 3_i16, 4_i16], pool: pool).as(Arrow::ColumnArray) }

      # Values checked against pyarrow 27.
      calc(Op::Sub, ts_s.call, ts_s.call, pool).should eq({DT.duration(S), [0, 0, nil]})
      calc(Op::Sub, ts_s.call, ts_ms.call, pool).should eq({DT.duration(MS), [90_059_500, -4_993, nil]})
      calc(Op::Sub, date.call, date.call, pool).should eq({DT.duration(S), [0, 0, nil]})
      calc(Op::Sub, ts_ms.call, date.call, pool).should eq({DT.duration(MS), [-86_398_500, 86_399_993, nil]})
      calc(Op::Sub, date.call, ts_s.call, pool).should eq({DT.duration(S), [-3_661, -86_395, nil]})
      calc(Op::Add, ts_s.call, dur_ms.call, pool).should eq({DT.timestamp(MS), [90_062_500, -5_007, nil]})
      calc(Op::Add, dur_ms.call, ts_utc.call, pool).should eq({DT.timestamp(MS, "UTC"), [2_500, 1_993, 3_001]})
      calc(Op::Sub, ts_utc.call, dur_s.call, pool).should eq({DT.timestamp(S, "UTC"), [-59, 9, 2]})
      calc(Op::Add, date.call, dur_s.call, pool).should eq({DT.timestamp(S), [86_460, -86_407, nil]})
      calc(Op::Add, dur_ms.call, date.call, pool).should eq({DT.timestamp(MS), [86_401_500, -86_400_007, nil]})
      calc(Op::Add, dur_s.call, dur_ms.call, pool).should eq({DT.duration(MS), [61_500, -7_007, 1_001]})
      calc(Op::Rem, dur_s.call, dur_ms.call, pool).should eq({DT.duration(MS), [0, 0, 0]})
      calc(Op::Mul, dur_s.call, int.call, pool).should eq({DT.duration(S), [120, -21, 4]})
      calc(Op::Mul, int.call, dur_s.call, pool).should eq({DT.duration(S), [120, -21, 4]})
      calc(Op::Div, dur_s.call, int.call, pool).should eq({DT.duration(S), [30, -2, 0]})
      calc(Op::Div, dur_s.call, dur_ms.call, pool).should eq({DT.float64, [40.0, 1000.0, 1000.0]})
    end
  end

  it "rejects undefined operand types and mixed naive and zoned timestamps" do
    naive = DT.timestamp(S)
    utc = DT.timestamp(S, "UTC")
    [
      {Op::Add, naive, naive}, {Op::Sub, DT.duration(S), naive}, {Op::Mul, naive, DT.int64}, {Op::Div, DT.int64, DT.duration(S)},
      {Op::Add, DT.date32, DT.int32}, {Op::Sub, naive, utc}, {Op::Sub, utc, DT.date32}, {Op::Mul, DT.duration(S), DT.float64},
      {Op::Add, DT.int64, DT.int32}, {Op::Add, DT.utf8_view, DT.utf8_view}, {Op::Rem, DT.decimal128(5, 2), DT.decimal128(5, 2)},
    ].each do |op, left, right|
      expect_raises(Arrow::TypeError) { K.arithmetic_result_type(op, left, right) }
    end
    # Two zones are fine: both sides are instants.
    K.arithmetic_result_type(Op::Sub, utc, DT.timestamp(MS, "America/New_York")).should eq(DT.duration(MS))
  end

  it "raises when a unit conversion or the result does not fit, but not for null rows" do
    with_checked_pool do |pool|
      big = ticks([Int64::MAX // 1000], DT.timestamp(S), pool)
      ns = ticks([1_i64], DT.duration(NS), pool)
      expect_raises(Arrow::ArithmeticError, /does not fit/) { K.arithmetic(Op::Add, big, ns, pool) }
      expect_raises(Arrow::ArithmeticError, /does not fit/) { K.add(big, ns, pool) }
      ms = ticks([1000_i64], DT.duration(MS), pool)
      expect_raises(Arrow::ArithmeticError) { K.arithmetic(Op::Add, big, ms, pool) }

      validity = Arrow::ValidityBitmap.from_bools([false], pool: pool)
      null_big = Arrow::Int64Array.new(big.values.retain, 1, validity, big.data_type)
      result = K.arithmetic(Op::Add, null_big, ns, pool)
      result.as(Arrow::Int64Array).to_a.should eq([nil])
      [result, null_big, big, ns, ms].each(&.release)

      far = days([Int32::MAX], pool)
      ns = ticks([0_i64], DT.duration(NS), pool)
      expect_raises(Arrow::ArithmeticError, /does not fit/) { K.arithmetic(Op::Add, far, ns, pool) }
      far.release
      ns.release
    end
  end

  it "gives the typed kernels the same logical types" do
    with_checked_pool do |pool|
      a = ticks([10_i64], DT.timestamp(S, "UTC"), pool)
      b = ticks([4_i64], DT.timestamp(S, "UTC"), pool)
      d = ticks([4_i64], DT.duration(S), pool)
      n = Arrow::Int64Array.from_values([3_i64], pool: pool)
      {
        {K.sub(a, b, pool), DT.duration(S), 6},
        {K.sub_checked(a, b, pool), DT.duration(S), 6},
        {K.add(d, a, pool), DT.timestamp(S, "UTC"), 14},
        {K.add(n, a, pool), DT.timestamp(S, "UTC"), 13},
        {K.mul(n, d, pool), DT.duration(S), 12},
        {K.div(d, n, pool), DT.duration(S), 1},
        {K.div(d, d, pool), DT.int64, 1},
      }.each do |got, type, value|
        got.data_type.should eq(type)
        got.to_a.should eq([value.to_i64])
        got.release
      end
      expect_raises(Arrow::TypeError) { K.add(a, b, pool) }
      expect_raises(Arrow::TypeError) { K.sub(n, a, pool) }
      [a, b, d, n].each(&.release)

      day = days([5], pool)
      two = Arrow::Int32Array.from_values([2], pool: pool)
      later = K.add(two, day, pool)
      later.data_type.should eq(DT.date32)
      later.to_a.should eq([7])
      # The Int32 result of this overload cannot hold a duration.
      expect_raises(Arrow::TypeError, /Kernels.arithmetic/) { K.sub(day, day, pool) }
      [later, two, day].each(&.release)
    end
  end

  it "runs the typed kernels on integers and floats of one type" do
    with_checked_pool do |pool|
      ints = -> { Arrow::Int32Array.from_nullable([7, nil], pool: pool).as(Arrow::ColumnArray) }
      calc(Op::Rem, ints.call, ints.call, pool).should eq({DT.int32, [0, nil]})
      calc(Op::Add, ints.call, ints.call, pool).should eq({DT.int32, [14, nil]})
      floats = -> { Arrow::Float64Array.from_values([1.5], pool: pool).as(Arrow::ColumnArray) }
      calc(Op::Mul, floats.call, floats.call, pool).should eq({DT.float64, [2.25]})
      max = Arrow::UInt8Array.from_values([200_u8], pool: pool)
      expect_raises(Arrow::ArithmeticError) { K.arithmetic(Op::Add, max, max, pool) }
      expect_raises(ArgumentError) { K.arithmetic(Op::Add, max, max.slice(0, 0).tap(&.release), pool) }
      max.release
    end
  end
end

describe "Decimal128 result types" do
  it "derives precision and scale by the documented rules" do
    dec = ->(p : Int32, s : Int32) { DT.decimal128(p, s) }
    # Types of pyarrow 27, except that it reserves one more digit for products.
    K.decimal_div_type(dec.call(5, 2), dec.call(3, 1)).should eq(dec.call(9, 5))
    K.decimal_div_type(dec.call(18, 2), dec.call(18, 2)).should eq(dec.call(37, 19))
    K.decimal_div_type(dec.call(10, 0), dec.call(5, 5)).should eq(dec.call(19, 4))
    K.decimal_div_type(dec.call(20, 0), dec.call(17, 0)).should eq(dec.call(38, 18))
    K.decimal_mul_type(dec.call(18, 2), dec.call(18, 2)).should eq(dec.call(36, 4))
    K.decimal_add_type(dec.call(10, 0), dec.call(5, 5)).should eq(dec.call(16, 5))
    # Beyond 38 digits (pyarrow raises)
    K.decimal_div_type(dec.call(38, 2), dec.call(3, 1)).should eq(dec.call(38, 5))
    K.decimal_div_type(dec.call(20, 0), dec.call(18, 0)).should eq(dec.call(38, 18))
    K.decimal_mul_type(dec.call(38, 38), dec.call(38, 38)).should eq(dec.call(38, 38))
    K.decimal_mul_type(dec.call(38, 20), dec.call(38, 20)).should eq(dec.call(38, 6))
    K.decimal_mul_type(dec.call(38, 10), dec.call(38, 10)).should eq(dec.call(38, 20))
  end

  it "divides into the derived scale, truncating or rounding" do
    with_checked_pool do |pool|
      a = -> { decimals([200_i128, -200_i128, nil, 700_i128], 5, 2, pool) }
      b = -> { decimals([30_i128, 30_i128, 10_i128, -20_i128], 3, 1, pool) }
      calc(Op::Div, a.call, b.call, pool).should eq({DT.decimal128(9, 5), [66_666, -66_666, nil, -350_000]})
      left = a.call
      right = b.call
      rounded = K.div(left, right, DT.decimal128(9, 5), K::DecimalRounding::HalfAwayFromZero, pool).as(Arrow::Decimal128Array)
      rounded.to_a.should eq([66_667, -66_667, nil, -350_000])
      expect_raises(Arrow::ArithmeticError, /does not fit/) { K.div(left, right, DT.decimal128(3, 3), pool: pool) }
      # The two-argument form keeps the scale of the left side.
      plain = K.div(left, right, pool)
      plain.scale.should eq(2)
      plain.to_a.should eq([66, -66, nil, -350])
      [rounded, plain, left, right].each(&.release)
    end
  end

  it "divides and multiplies Decimal128 columns into any storage width" do
    with_checked_pool do |pool|
      left = decimals([200_i128, nil, -725_i128], 5, 2, pool)
      right = decimals([30_i128, 10_i128, 20_i128], 3, 1, pool)
      [DT.decimal32(9, 3), DT.decimal64(18, 3), DT.decimal128(20, 3), DT.decimal256(60, 3)].each do |type|
        quotient = K.div(left, right, type, pool: pool)
        product = K.mul(left, right, type, pool: pool)
        {quotient, product}.each(&.data_type.should(eq(type)))
        texts = {quotient, product}.map do |column|
          case column
          when Arrow::Decimal128Array, Arrow::Int32Array, Arrow::Int64Array, Arrow::Int256Array
            Array(String?).new(3) { |i| column.null?(i) ? nil : column.format_value(i) }
          end
        end
        texts.should eq({["0.666", nil, "-3.625"], ["6.000", nil, "-14.500"]})
        {quotient, product}.each(&.release)
      end
      expect_raises(Arrow::ArithmeticError, /does not fit/) { K.mul(left, right, DT.decimal32(3, 3), pool: pool) }
      {left, right}.each(&.release)
    end
  end

  it "computes 256-bit intermediates exactly" do
    with_checked_pool do |pool|
      rng = Random.new(3)
      random = -> { (0...rng.rand(1..38)).reduce(0_i128) { |acc, _| acc * 10 + rng.rand(10) } * (rng.next_bool ? 1 : -1) }
      ls = Array.new(300) { random.call }
      rs = Array.new(300) { v = random.call; v == 0 ? 3_i128 : v }
      [{0, 0, 0}, {10, 0, 38}, {38, 0, 38}, {0, 38, 38}, {38, 38, 0}, {0, 38, 0}, {-38, 0, 0}, {5, -38, 0}, {30, 30, 6}].each do |s1, s2, s|
        K::DecimalRounding.each do |rounding|
          fit = ->(num : BigInt, den : BigInt) do
            q, rest = num.abs.tdiv(den.abs), num.abs.remainder(den.abs)
            q += 1 if rounding.half_away_from_zero? && rest * 2 >= den.abs
            (num < 0) ^ (den < 0) ? -q : q
          end
          ls.each_with_index do |l, i|
            left = decimals([l.as(Int128?)], 38, s1, pool)
            right = decimals([rs[i].as(Int128?)], 38, s2, pool)
            type = DT.decimal128(38, s)
            shift = s - s1 + s2
            div = fit.call(l.to_big_i * 10.to_big_i ** Math.max(shift, 0), rs[i].to_big_i * 10.to_big_i ** Math.max(-shift, 0))
            shift = s - s1 - s2
            mul = fit.call(l.to_big_i * rs[i] * 10.to_big_i ** Math.max(shift, 0), 10.to_big_i ** Math.max(-shift, 0))
            { {div, -> { K.div(left, right, type, rounding, pool) }}, {mul, -> { K.mul(left, right, type, rounding, pool) }} }.each do |want, run|
              if want.abs < 10.to_big_i ** 38
                got = run.call.as(Arrow::Decimal128Array)
                got.to_a.should eq([want.to_i128])
                got.release
              else
                expect_raises(Arrow::ArithmeticError, /does not fit/) { run.call }
              end
            end
            left.release
            right.release
          end
        end
      end
    end
  end

  it "detects wrapped sums of values beyond their precision and ignores null slots" do
    with_checked_pool do |pool|
      max = decimals([Int128::MAX, 1_i128], 38, 0, pool)
      min = decimals([Int128::MIN, 1_i128], 38, 0, pool)
      expect_raises(Arrow::ArithmeticError, /row 0/) { K.add(max, max, pool) }
      expect_raises(Arrow::ArithmeticError, /row 0/) { K.sub(min, max, pool) }
      hidden = Arrow::Decimal128Array.new(max.values.retain, 2, Arrow::ValidityBitmap.from_bools([false, true], pool: pool), max.data_type)
      sum = K.add(hidden, max, pool)
      sum.to_a.should eq([nil, 2])
      sum.values_ptr[0].should eq(0)
      [sum, hidden, max, min].each(&.release)
    end
  end
end

describe "widened aggregates" do
  it "sums every narrow type in 64 bits, with nulls and selections" do
    with_checked_pool do |pool|
      n = 200
      {% for pair in [{"Int8", "i64"}, {"Int16", "i64"}, {"Int32", "i64"}, {"UInt8", "u64"}, {"UInt16", "u64"}, {"UInt32", "u64"}] %}
        {% type = pair[0].id %}
        want = {{type}}::MAX.to_{{pair[1].id}} * n
        dense = Arrow::{{type}}Array.from_values(Array.new(n) { {{type}}::MAX }, pool: pool)
        K.sum(dense).should eq(want)
        typeof(K.sum(dense)).should eq({{ (pair[1] == "i64" ? "Int64" : "UInt64").id }}?)
        nullable = Arrow::{{type}}Array.from_nullable(Array({{type}}?).new(2 * n) { |i| i.even? ? {{type}}::MAX : nil }, pool: pool)
        K.sum(nullable).should eq(want)
        all = Arrow::SelectionVector.from_indices(Array.new(2 * n, &.to_u32), pool: pool)
        K.sum(nullable, all).should eq(want)
        [dense, nullable, all].each(&.release)
      {% end %}
      f32 = Arrow::Float32Array.from_values([3e38_f32, 3e38_f32], pool: pool)
      K.sum(f32).not_nil!.should be_close(6e38, 1e32)
      f32.release
    end
  end

  it "aggregates decimals exactly and raises only if the total needs more than 38 digits" do
    with_checked_pool do |pool|
      top = 10_i128 ** 38 - 1
      col = decimals([top, top, nil, -top, -5_i128], 38, 2, pool)
      K.sum(col).should eq(top - 5)
      K.min(col).should eq(-top)
      K.max(col).should eq(top)
      two = Arrow::SelectionVector.from_indices([0_u32, 1_u32], pool: pool)
      expect_raises(Arrow::ArithmeticError, /38 digits/) { K.sum(col, two) }
      none = Arrow::SelectionVector.from_indices([2_u32], pool: pool)
      K.sum(col, none).should be_nil
      K.min(col, none).should be_nil
      bad = Arrow::SelectionVector.from_indices([5_u32], pool: pool)
      expect_raises(Arrow::IndexOutOfBoundsError) { K.sum(col, bad) }
      [col, two, none, bad].each(&.release)
    end
  end
end
