require "./spec_helper"

private alias K = Arrow::Kernels
private alias DT = Arrow::DataType
private alias Op = Arrow::Kernels::ArithmeticOp
private alias Agg = Arrow::Kernels::AggregateOp
private alias Unit = Arrow::TimeUnit

private def d32(values : Array(Int32?), precision, scale)
  Arrow::Int32Array.from_nullable(values, data_type: DT.decimal32(precision, scale))
end

private def d64(values : Array(Int64?), precision, scale)
  Arrow::Int64Array.from_nullable(values, data_type: DT.decimal64(precision, scale))
end

private def d256(values : Array(String?), precision, scale)
  type = DT.decimal256(precision, scale)
  parsed = values.map { |text| text.try { |t| Arrow::Decimal.parse(Arrow::Int256, t, precision, scale) } }
  Arrow::Int256Array.from_nullable(parsed, data_type: type)
end

private def ticks(values : Array(Int64?), type)
  Arrow::Int64Array.from_nullable(values, data_type: type)
end

private def small_ticks(values : Array(Int32?), type)
  Arrow::Int32Array.from_nullable(values, data_type: type)
end

private def half(values : Array(Float64?))
  Arrow::Float16Array.from_nullable(values.map { |v| v.try { |x| Arrow::Float16.new(x) } })
end

private def decimals(array) : Array(String?)
  Array(String?).new(array.length) do |i|
    next nil if array.null?(i)
    case array
    when Arrow::Decimal128Array                                   then array.format_value(i)
    when Arrow::Int32Array, Arrow::Int64Array, Arrow::Int256Array then array.format_value(i)
    else                                                               raise "not a decimal array"
    end
  end
end

describe "arithmetic on decimals of every width" do
  it "aligns scales in the typed kernels and keeps the storage" do
    a = d32([15, nil, -250], 5, 1) # 1.5, null, -25.0
    b = d32([25, 1, 1000], 6, 2)   # 0.25, 0.01, 10.00
    sum = K.add(a, b)
    sum.data_type.should eq(DT.decimal32(7, 2))
    decimals(sum).should eq(["1.75", nil, "-15.00"])
    decimals(K.sub(a, b)).should eq(["1.25", nil, "-35.00"])
    product = K.mul(a, b)
    product.data_type.should eq(DT.decimal32(9, 3))
    decimals(product).should eq(["0.375", nil, "-250.000"])
    decimals(K.div(a, b)).should eq(["6.0", nil, "-2.5"])
  end

  it "raises when a value needs more digits than the storage has" do
    a = d32([999_999_999], 9, 2)
    expect_raises(Arrow::ArithmeticError, "row 0") { K.add(a, a) }
    expect_raises(Arrow::ArithmeticError) { K.mul(a, a) }
    # `arithmetic` has room.
    wide = K.arithmetic(Op::Add, a, a)
    wide.data_type.should eq(DT.decimal128(10, 2))
    decimals(wide).should eq(["19999999.98"])
  end

  it "mixes widths and integers" do
    sum = K.arithmetic(Op::Add, d32([1230], 5, 2), d64([4_567_i64], 12, 3))
    sum.data_type.should eq(DT.decimal128(13, 3))
    decimals(sum).should eq(["16.867"])
    decimals(K.arithmetic(Op::Mul, d64([150_i64], 10, 2), Arrow::Int8Array.from_values([3_i8]))).should eq(["4.50"])
    product = K.arithmetic(Op::Mul, d256(["123456789012345678901234567890.5"], 50, 1), d32([200], 5, 2))
    product.data_type.should eq(DT.decimal256(55, 3))
    decimals(product).should eq(["246913578024691357802469135781.000"])
  end

  it "supports the full range of scales" do
    a = d64([5_i64], 5, 100)
    b = d64([7_i64], 5, -100)
    type = K.decimal_mul_type(a.data_type, b.data_type)
    type.should eq(DT.decimal128(10, 0))
    decimals(K.arithmetic(Op::Mul, a, b)).should eq(["35"])
    # The sum would need 201 digits.
    expect_raises(Arrow::ArithmeticError) { K.arithmetic(Op::Add, a, b) }
    decimals(K.arithmetic(Op::Add, a, a)).should eq(["0." + "0" * 98 + "10"])
    tiny = K.arithmetic(Op::Mul, a, a)
    tiny.data_type.should eq(DT.decimal128(10, 127))
    decimals(tiny).should eq(["0." + "0" * 127])
    expect_raises(Arrow::ArithmeticError, "scale") { K.arithmetic(Op::Mul, b, b) }
  end

  it "computes Decimal256 beyond 128 bits" do
    a = d256(["1" + "0" * 60, "-" + "9" * 60, nil], 61, 0)
    b = d256(["3", "7", "1"], 3, 0)
    decimals(K.add(a, b)).should eq(["1" + "0" * 59 + "3", "-" + "9" * 59 + "2", nil])
    decimals(K.div(a, b)).should eq(["3" * 60, "-1" + "428571" * 9 + "42857", nil])
    precise = K.div(a, b, DT.decimal256(76, 10), K::DecimalRounding::HalfAwayFromZero)
    decimals(precise)[0].should eq("3" * 60 + "." + "3" * 10)
    expect_raises(Arrow::ArithmeticError, "division by zero at row 0") { K.div(b, K.sub(b, b)) }
  end

  it "takes raw scalars as unscaled summands and plain factors" do
    a = d32([150, nil, -275], 5, 2)
    decimals(K.add_scalar(a, 100)).should eq(["2.50", nil, "-1.75"])
    decimals(K.sub_scalar(a, 100)).should eq(["0.50", nil, "-3.75"])
    decimals(K.sub_scalar_left(100, a)).should eq(["-0.50", nil, "3.75"])
    decimals(K.mul_scalar(a, 3)).should eq(["4.50", nil, "-8.25"])
    decimals(K.div_scalar(a, 2)).should eq(["0.75", nil, "-1.37"])
    decimals(K.neg(a)).should eq(["-1.50", nil, "2.75"])
    expect_raises(Arrow::ArithmeticError, "row 0") { K.mul_scalar(a, 1000) }
    expect_raises(Arrow::ArithmeticError, "zero") { K.div_scalar(a, 0) }
    expect_raises(Arrow::TypeError) { K.rem_scalar(a, 2) }
    expect_raises(Arrow::TypeError) { K.div_scalar_left(2, a) }
    expect_raises(Arrow::TypeError) { K.rem(a, a) }
    expect_raises(Arrow::TypeError) { K.bit_and(a, a) }
  end
end

describe "arithmetic on dates and times" do
  it "subtracts times of day and moves them by durations" do
    a = small_ticks([10, nil, 86_399], DT.time32(Unit::Second))
    b = small_ticks([1_500, 0, 500], DT.time32(Unit::Millisecond))
    diff = K.arithmetic(Op::Sub, a, b)
    diff.data_type.should eq(DT.duration(Unit::Millisecond))
    diff.as(Arrow::Int64Array).to_a.should eq([8_500_i64, nil, 86_398_500_i64])
    moved = K.arithmetic(Op::Add, b, ticks([1_i64, nil, 2_i64], DT.duration(Unit::Second)))
    moved.data_type.should eq(DT.time32(Unit::Millisecond))
    moved.as(Arrow::Int32Array).to_a.should eq([2_500, nil, 2_500])
    fine = K.arithmetic(Op::Sub, a, ticks([1_i64, 1_i64, 1_i64], DT.duration(Unit::Microsecond)))
    fine.data_type.should eq(DT.time64(Unit::Microsecond))
    fine.as(Arrow::Int64Array).to_a.should eq([9_999_999_i64, nil, 86_398_999_999_i64])
  end

  it "raises when a time leaves the day" do
    late = small_ticks([nil, 86_399], DT.time32(Unit::Second))
    expect_raises(Arrow::ArithmeticError, "row 1 is outside") do
      K.arithmetic(Op::Add, late, ticks([1_i64, 1_i64], DT.duration(Unit::Second)))
    end
    expect_raises(Arrow::ArithmeticError, "row 1 is outside") { K.add_scalar(late, 1) }
    K.sub_scalar(late, 1).to_a.should eq([nil, 86_398])
    expect_raises(Arrow::TypeError) { K.arithmetic(Op::Add, late, late) }
    # Two 32-bit times differ by a 64-bit duration.
    expect_raises(Arrow::TypeError, "use Kernels.arithmetic") { K.sub(late, late) }
  end

  it "counts Date64 in milliseconds" do
    dates = ticks([0_i64, 86_400_000_i64, nil], DT.date64)
    days = small_ticks([1, 1, 1], DT.date32)
    diff = K.arithmetic(Op::Sub, dates, days)
    diff.data_type.should eq(DT.duration(Unit::Millisecond))
    diff.as(Arrow::Int64Array).to_a.should eq([-86_400_000_i64, 0_i64, nil])
    moved = K.arithmetic(Op::Add, dates, ticks([1_i64, 1_i64, 1_i64], DT.duration(Unit::Second)))
    moved.data_type.should eq(DT.timestamp(Unit::Millisecond))
    moved.as(Arrow::Int64Array).to_a.should eq([1_000_i64, 86_401_000_i64, nil])
    # A date moved by a number of milliseconds need not be a date.
    K.add_scalar(dates, 5_i64).data_type.should eq(DT.timestamp(Unit::Millisecond))
  end

  it "rejects what has no meaning instead of computing on ticks" do
    stamps = ticks([5_i64], DT.timestamp(Unit::Second))
    durations = ticks([5_i64], DT.duration(Unit::Second))
    expect_raises(Arrow::TypeError) { K.neg(stamps) }
    expect_raises(Arrow::TypeError) { K.mul_scalar(stamps, 2_i64) }
    expect_raises(Arrow::TypeError) { K.sub_scalar_left(2_i64, stamps) }
    expect_raises(Arrow::TypeError) { K.bit_or(stamps, stamps) }
    expect_raises(Arrow::TypeError) { K.sum(stamps) }
    expect_raises(Arrow::TypeError) { K.mul(stamps, Arrow::Int64Array.from_values([2_i64])) }
    K.neg(durations).data_type.should eq(DT.duration(Unit::Second))
    K.mul_scalar(durations, 2_i64).to_a.should eq([10_i64])
    K.sum(durations).should eq(5)
  end
end

describe "arithmetic on Float16" do
  it "rounds once" do
    a = half([1.5, nil, 65504.0, 0.1])
    b = half([0.25, 1.0, 65504.0, 3.0])
    K.add(a, b).to_a.map(&.try(&.to_f64)).should eq([1.75, nil, Float64::INFINITY, Arrow::Float16.new(3.0999755859375).to_f64])
    K.arithmetic(Op::Mul, a, b).data_type.should eq(DT.float16)
    K.rem(a, b).to_a[0].not_nil!.to_f64.should eq(0.0)
    K.neg(a).to_a[0].not_nil!.to_f64.should eq(-1.5)
    K.mul_scalar(a, Arrow::Float16.new(2)).to_a[0].not_nil!.to_f64.should eq(3.0)
    K.sum(a).not_nil!.should be_close(65505.6, 1e-3)
  end

  it "ignores NaN in min and max unless there is nothing else" do
    values = half([Float64::NAN, 2.0, nil, -3.0])
    K.min(values).not_nil!.to_f64.should eq(-3.0)
    K.max(values).not_nil!.to_f64.should eq(2.0)
    K.min(half([Float64::NAN])).not_nil!.nan?.should be_true
    K.min(half([nil])).should be_nil
  end
end

describe "Arrow::Kernels.aggregate" do
  it "types decimal totals and means" do
    column = d32([999_999_999, 999_999_999, nil, 2], 9, 2)
    total = K.aggregate(Agg::Sum, column)
    total.data_type.should eq(DT.decimal128(38, 2))
    decimals(total).should eq(["20000000.00"])
    mean = K.aggregate(Agg::Mean, column)
    mean.data_type.should eq(DT.decimal32(9, 2))
    decimals(mean).should eq(["6666666.67"])
    decimals(K.aggregate(Agg::Min, column)).should eq(["0.02"])
    big = d256(["9" * 76, "-" + "9" * 76, "5"], 76, 0)
    decimals(K.aggregate(Agg::Sum, big)).should eq(["5"])
    expect_raises(Arrow::ArithmeticError) { K.aggregate(Agg::Sum, d256(["9" * 76, "1"], 76, 0)) }
  end

  it "handles text, binary, booleans, dates and constants" do
    fixed = Arrow::FixedSizeBinaryArray.from_nullable([nil, "bb".to_slice, "ab".to_slice, "zz".to_slice], 2)
    K.aggregate(Agg::Min, fixed).as(Arrow::FixedSizeBinaryArray).to_a.should eq(["ab".to_slice])
    texts = Arrow::Utf8ViewArray.from_nullable(["b", nil, "a much longer text", "c"])
    K.aggregate(Agg::Max, texts).as(Arrow::Utf8ViewArray).to_a.should eq(["c"])
    K.aggregate(Agg::Min, texts.slice(1, 1)).as(Arrow::Utf8ViewArray).to_a.should eq([nil])
    flags = Arrow::BooleanArray.from_nullable([true, nil, false, true])
    K.aggregate(Agg::Sum, flags).as(Arrow::UInt64Array).to_a.should eq([2_u64])
    K.aggregate(Agg::Min, flags).as(Arrow::BooleanArray).to_a.should eq([false])
    times = small_ticks([5, 3, nil], DT.time32(Unit::Second))
    K.aggregate(Agg::Max, times).data_type.should eq(DT.time32(Unit::Second))
    expect_raises(Arrow::TypeError) { K.aggregate(Agg::Sum, times) }
    constant = Arrow::ConstantArray.new(d32([150], 5, 2), 1_000)
    decimals(K.aggregate(Agg::Sum, constant)).should eq(["1500.00"])
    K.aggregate(Agg::Sum, Arrow::NullColumnArray.new(3)).null?(0).should be_true
  end

  it "honours a selection" do
    selection = Arrow::SelectionVector.from_indices([0_u32, 2_u32])
    decimals(K.aggregate(Agg::Sum, d64([1_i64, 10_i64, 100_i64], 5, 0), selection)).should eq(["101"])
    expect_raises(Arrow::IndexOutOfBoundsError) { K.aggregate(Agg::Min, d64([1_i64], 5, 0), selection) }
  end
end

describe "arithmetic between decimals and floats" do
  it "computes in Float64" do
    a = d32([15, nil, -250], 5, 1)
    b = Arrow::Float32Array.from_values([0.5_f32, 1_f32, 0_f32])
    product = K.arithmetic(Op::Mul, a, b).as(Arrow::Float64Array)
    product.to_a.should eq([0.75, nil, -0.0])
    K.arithmetic(Op::Div, b, a).as(Arrow::Float64Array)[0].should eq(0.5 / 1.5)
    K.arithmetic(Op::Div, a, b).as(Arrow::Float64Array)[2].should eq(-Float64::INFINITY)
  end
end

describe "arithmetic and aggregates of encoded columns" do
  it "computes with the values that constants, dictionaries, and runs stand for" do
    with_checked_pool do |pool|
      ints = ->(values : Array(Int32?)) { Arrow::Int32Array.from_nullable(values, pool: pool) }
      plain = ints.call([10, nil, 7, 7, nil] of Int32?)
      # Rows are null for a null key as well as for a null value.
      dictionary = Arrow::DictionaryArray.new(ints.call([2, nil, 0, 0, 1] of Int32?), ints.call([7, nil, 10] of Int32?))
      runs = Arrow::RunEndEncodedArray.new(ints.call([2, 3, 4, 6, 7] of Int32?), ints.call([0, 10, nil, 7, nil] of Int32?), 7)
      sliced = runs.slice(2, 5) # 10, nil, 7, 7, nil
      three = Arrow::ConstantArray.new(ints.call([3] of Int32?), 5)

      {plain, dictionary, sliced}.each do |left|
        K.arithmetic_result_type(Op::Mul, left.data_type, dictionary.data_type).should eq(DT.int32)
        {plain, dictionary, sliced}.each do |right|
          product = K.arithmetic(Op::Mul, left, right, pool)
          product.as(Arrow::Int32Array).to_a.should eq([100, nil, 49, 49, nil])
          product.release
        end
        rest = K.arithmetic(Op::Rem, left, three, pool)
        rest.as(Arrow::Int32Array).to_a.should eq([1, nil, 1, 1, nil])
        rest.release

        selection = Arrow::SelectionVector.from_indices([0_u32, 1_u32, 2_u32], pool: pool)
        { {Agg::Sum, nil, 24}, {Agg::Sum, selection, 17}, {Agg::Min, nil, 7}, {Agg::Max, selection, 10} }.each do |op, chosen, expected|
          row = K.aggregate(op, left, chosen, pool)
          row.data_type.should eq(op.sum? ? DT.int64 : DT.int32)
          (row.is_a?(Arrow::Int64Array) ? row[0] : row.as(Arrow::Int32Array)[0]).should eq(expected)
          row.release
        end
        selection.release
      end
      broken = Arrow::DictionaryArray.new(ints.call([5] of Int32?), ints.call([1] of Int32?))
      expect_raises(Arrow::IndexOutOfBoundsError) { K.arithmetic(Op::Add, broken, broken, pool) }
      expect_raises(Arrow::IndexOutOfBoundsError) { K.aggregate(Agg::Sum, broken, nil, pool) }
      {plain, dictionary, runs, sliced, three, broken}.each(&.release)
    end
  end

  it "keeps the sign of a constant zero" do
    ones = Arrow::Float64Array.from_values([1.0, 1.0, 1.0])
    zero = Arrow::ConstantArray.new(Arrow::Float64Array.from_values([-0.0]), 3)
    K.arithmetic(Op::Div, ones, zero).as(Arrow::Float64Array).to_a.should eq([-Float64::INFINITY] * 3)
  end

  it "computes with constant decimals and timestamps" do
    price = Arrow::ConstantArray.new(d256(["1.25"], 40, 2), 2)
    sums = K.arithmetic(Op::Add, price, d256(["1.00", "-1.25"], 40, 2))
    decimals(sums).should eq(["2.25", "0.00"])
    decimals(K.mul(price, price, DT.decimal256(40, 1))).should eq(["1.6", "1.6"])
    noon = Arrow::ConstantArray.new(ticks([43_200_i64], DT.timestamp(Unit::Second)), 2)
    later = K.arithmetic(Op::Add, noon, ticks([1_i64, 2_i64], DT.duration(Unit::Second)))
    later.data_type.should eq(DT.timestamp(Unit::Second))
    later.as(Arrow::Int64Array).to_a.should eq([43_201_i64, 43_202_i64])
  end

  it "adds up a constant without writing its rows out" do
    with_checked_pool(limit_bytes: 4096) do |pool|
      count = Int32::MAX
      sum = ->(value : Arrow::ColumnArray) do
        constant = Arrow::ConstantArray.new(value, count)
        begin
          K.aggregate(Agg::Sum, constant, nil, pool)
        ensure
          constant.release
        end
      end
      {
        {Arrow::Int32Array.from_values([-3], pool: pool), count.to_i64 * -3},
        {Arrow::UInt32Array.from_values([UInt32::MAX], pool: pool), count.to_u64 * UInt32::MAX},
        {Arrow::Float64Array.from_values([0.5], pool: pool), count * 0.5},
      }.each do |value, expected|
        row = sum.call(value)
        (row.is_a?(Arrow::Int64Array | Arrow::UInt64Array | Arrow::Float64Array) ? row[0] : nil).should eq(expected)
        row.release
      end
      nothing = sum.call(Arrow::Int32Array.from_nullable([nil] of Int32?, pool: pool))
      nothing.null?(0).should be_true
      nothing.release
      expect_raises(Arrow::ArithmeticError) { sum.call(Arrow::Int64Array.from_values([Int64::MAX // 2**20], pool: pool)) }
      expect_raises(Arrow::ArithmeticError) { sum.call(Arrow::Decimal128Array.from_values([Int128.new(10)**30], 38, 0, pool)) }
    end
  end
end
