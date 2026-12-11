// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "intel_gpu/op/multi_kv_sdpa.hpp"

#include "openvino/core/partial_shape.hpp"

namespace ov::intel_gpu::op {

MultiKVSDPA::MultiKVSDPA(const OutputVector& data_inputs,
                         const OutputVector& extra_kv,
                         const std::vector<int64_t>& order_q,
                         const std::vector<int64_t>& order_k,
                         const std::vector<int64_t>& order_v,
                         const std::vector<int64_t>& order_out,
                         const ov::element::Type output_type)
    : ov::intel_gpu::op::SDPA(data_inputs, false, order_q, order_k, order_v, order_out, output_type),
      m_kv_segments(1 + extra_kv.size() / 2) {
    for (size_t i = 0; i < extra_kv.size(); ++i) {
        set_argument(data_inputs.size() + i, extra_kv[i]);
    }
    validate_and_infer_types();
}

std::shared_ptr<ov::Node> MultiKVSDPA::clone_with_new_inputs(const ov::OutputVector& new_args) const {
    check_new_args_count(this, new_args);
    const OutputVector data_inputs(new_args.begin(), new_args.begin() + data_inputs_num);
    const OutputVector extra_kv(new_args.begin() + data_inputs_num, new_args.end());
    return std::make_shared<MultiKVSDPA>(data_inputs, extra_kv, m_order_q, m_order_k, m_order_v, m_order_out, m_output_type);
}

void MultiKVSDPA::validate_and_infer_types() {
    const auto input_size = get_input_size();
    NODE_VALIDATION_CHECK(this,
                          input_size >= data_inputs_num + 2 && (input_size - data_inputs_num) % 2 == 0,
                          "Expected Q, K, V, mask, scale and pairs of K / V of the other segments, got ",
                          input_size,
                          " inputs");
    NODE_VALIDATION_CHECK(this, m_kv_segments == 1 + (input_size - data_inputs_num) / 2, "Segment count does not match the inputs");

    std::vector<ov::PartialShape> input_shapes;
    for (size_t i = 0; i < data_inputs_num; i++) {
        input_shapes.push_back(get_input_partial_shape(i));
    }
    const auto out_shapes = shape_infer(this, input_shapes, m_order_q, m_order_k, m_order_v, m_order_out);

    // Every segment has the batch, heads and head sizes of segment 0.
    for (size_t i = data_inputs_num; i < input_size; ++i) {
        const auto& ref = get_input_partial_shape(1 + (i - data_inputs_num) % 2);
        const auto& pshape = get_input_partial_shape(i);
        NODE_VALIDATION_CHECK(this, pshape.rank() == ref.rank(), "K / V rank of segment ", 1 + (i - data_inputs_num) / 2, " differs");
        const auto& order = (i - data_inputs_num) % 2 == 0 ? m_order_k : m_order_v;
        const size_t seq_axis = order.size() > 1 ? static_cast<size_t>(order[order.size() - 2]) : pshape.size() - 2;
        for (size_t axis = 0; axis < pshape.size(); ++axis) {
            NODE_VALIDATION_CHECK(this,
                                  axis == seq_axis || pshape[axis].compatible(ref[axis]),
                                  "K / V shape of segment ",
                                  1 + (i - data_inputs_num) / 2,
                                  " differs from segment 0 at axis ",
                                  axis);
        }
        NODE_VALIDATION_CHECK(this, get_input_element_type(i) == get_input_element_type(1), "K / V element type of the segments differ");
    }

    const auto output_type = m_output_type == ov::element::dynamic ? get_input_element_type(0) : m_output_type;
    set_output_type(0, output_type, out_shapes[0]);
}

bool MultiKVSDPA::visit_attributes(ov::AttributeVisitor& visitor) {
    SDPA::visit_attributes(visitor);
    visitor.on_attribute("kv_segments", m_kv_segments);
    return true;
}

}  // namespace ov::intel_gpu::op
