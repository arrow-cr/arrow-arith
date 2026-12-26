require "./spec_helper"
require "arrow-buffer/arrow/eager_gc"

# Arguments that nothing else refers to may be collected while a kernel runs, together with
# their memory. Only optimised builds do so (`crystal spec --release`).

private module Temporary
  # Not inlined, or the caller may still have the address of the result on its stack.
  @[NoInline]
  def self.int64(rows : Int32) : Arrow::Int64Array
    Arrow::Int64Array.from_nullable(Array(Int64?).new(rows) { |i| i % 5 == 0 ? nil : i.to_i64 })
  end

  @[NoInline]
  def self.rows(rows : Int32, count : Int32) : Arrow::SelectionVector
    Arrow::SelectionVector.from_indices(Array(UInt32).new(count) { |i| (i * 7 % rows).to_u32 })
  end

  @[NoInline]
  def self.dictionary(rows : Int32) : Arrow::ColumnArray
    keys = Arrow::Int32Array.from_nullable(Array(Int32?).new(rows) { |i| i % 5 == 0 ? nil : i % 9 })
    Arrow::DictionaryArray.new(keys, int64(9))
  end

  @[NoInline]
  def self.runs(rows : Int32) : Arrow::ColumnArray
    builder = Arrow::RunEndEncodedArrayBuilder.new(Arrow::DataType.int32, rows)
    (rows // 4).times { builder.append_run(4) }
    builder.finish(int64(rows // 4))
  end

  @[NoInline]
  def self.aggregate(op : Arrow::Kernels::AggregateOp, encoding : Symbol) : Arrow::ColumnArray
    Arrow::Kernels.aggregate(op, encoding == :runs ? runs(200) : dictionary(200), rows(200, 90))
  end

  @[NoInline]
  def self.add : Arrow::Int64Array
    Arrow::Kernels.add(int64(300), int64(300))
  end
end

describe "Arrow::Kernels with temporary arguments" do
  {:dictionary, :runs}.each do |encoding|
    it "aggregates selected rows of a column with a #{encoding}" do
      column, rows = encoding == :runs ? Temporary.runs(200) : Temporary.dictionary(200), Temporary.rows(200, 90)
      Arrow::Kernels::AggregateOp.values.each do |op|
        expected = Arrow::Kernels.aggregate(op, column, rows)
        Arrow::EagerGC.run { Temporary.aggregate(op, encoding) }.value_equal?(expected).should be_true
      end
      Arrow.keep_alive(column, rows)
    end
  end

  it "computes with arrays" do
    left, right = Temporary.int64(300), Temporary.int64(300)
    expected = Arrow::Kernels.add(left, right).to_a
    Arrow::EagerGC.run { Temporary.add.to_a }.should eq(expected)
    Arrow.keep_alive(left, right)
  end
end
