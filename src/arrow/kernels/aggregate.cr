require "arrow-array"

module Arrow
  module Kernels
    extend self

    # Vectorized sum reduction (honors optional `SelectionVector`).
    # Returns `nil` when all active rows are null (SQL SUM semantics).
    def sum(
      array : PrimitiveArray(T),
      selection : SelectionVector? = nil,
    ) : T? forall T
      ptr = array.values_ptr
      valid = array.validity

      if sel = selection
        sel_ptr = sel.indices_ptr
        len = sel.length
        return nil if len == 0

        acc = T.zero
        seen = false
        if valid
          len.times do |i|
            idx = sel_ptr[i].to_i32
            if valid.valid?(idx)
              {% if T == Float32 || T == Float64 %}
                acc += ptr[idx]
              {% else %}
                acc &+= ptr[idx]
              {% end %}
              seen = true
            end
          end
        else
          len.times do |i|
            {% if T == Float32 || T == Float64 %}
              acc += ptr[sel_ptr[i]]
            {% else %}
              acc &+= ptr[sel_ptr[i]]
            {% end %}
          end
          seen = true
        end
        seen ? acc : nil
      else
        len = array.length
        return nil if len == 0

        acc = T.zero
        if valid
          seen = false
          len.times do |i|
            if valid.valid?(i)
              {% if T == Float32 || T == Float64 %}
                acc += ptr[i]
              {% else %}
                acc &+= ptr[i]
              {% end %}
              seen = true
            end
          end
          seen ? acc : nil
        else
          # Tight contiguous reduction loop (auto-vectorizes to SIMD horizontal sum)
          i = 0
          while i < len
            {% if T == Float32 || T == Float64 %}
              acc += ptr[i]
            {% else %}
              acc &+= ptr[i]
            {% end %}
            i += 1
          end
          acc
        end
      end
    end

    # Vectorized min reduction (honors optional `SelectionVector`).
    def min(
      array : PrimitiveArray(T),
      selection : SelectionVector? = nil,
    ) : T? forall T
      ptr = array.values_ptr
      valid = array.validity

      if sel = selection
        sel_ptr = sel.indices_ptr
        len = sel.length
        return nil if len == 0

        best_sel : T? = nil
        len.times do |i|
          idx = sel_ptr[i].to_i32
          next if valid && valid.null?(idx)
          v = ptr[idx]
          best_sel = best_sel.nil? || v < best_sel ? v : best_sel
        end
        best_sel
      else
        len = array.length
        return nil if len == 0

        if valid
          best_valid : T? = nil
          len.times do |i|
            next if valid.null?(i)
            v = ptr[i]
            best_valid = best_valid.nil? || v < best_valid ? v : best_valid
          end
          best_valid
        else
          best_dense = ptr[0]
          i = 1
          while i < len
            v = ptr[i]
            best_dense = v if v < best_dense
            i += 1
          end
          best_dense
        end
      end
    end

    # Vectorized max reduction (honors optional `SelectionVector`).
    def max(
      array : PrimitiveArray(T),
      selection : SelectionVector? = nil,
    ) : T? forall T
      ptr = array.values_ptr
      valid = array.validity

      if sel = selection
        sel_ptr = sel.indices_ptr
        len = sel.length
        return nil if len == 0

        best_sel : T? = nil
        len.times do |i|
          idx = sel_ptr[i].to_i32
          next if valid && valid.null?(idx)
          v = ptr[idx]
          best_sel = best_sel.nil? || v > best_sel ? v : best_sel
        end
        best_sel
      else
        len = array.length
        return nil if len == 0

        if valid
          best_valid : T? = nil
          len.times do |i|
            next if valid.null?(i)
            v = ptr[i]
            best_valid = best_valid.nil? || v > best_valid ? v : best_valid
          end
          best_valid
        else
          best_dense = ptr[0]
          i = 1
          while i < len
            v = ptr[i]
            best_dense = v if v > best_dense
            i += 1
          end
          best_dense
        end
      end
    end
  end
end
