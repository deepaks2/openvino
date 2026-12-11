// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "intel_gpu/op/sdpa.hpp"
#include "openvino/core/node.hpp"
#include "openvino/op/op.hpp"

namespace ov::intel_gpu::op {

/// @brief Sum of the attentions of one query over several K/V segments, each with its own softmax:
/// sum_i softmax(Q * K_i^T * scale + mask_i) * V_i. Inputs: Q, K_0, V_0, mask (of segment 0 only), scale, then
/// K_i, V_i for i = 1..segments-1. Every K_i / V_i has the shape of K_0 / V_0 but the sequence length, and the
/// transpose orders apply to every segment. Built by MultiKVSDPAFusion; runs on the sdpa_ocl kernel only.
class MultiKVSDPA : public ov::intel_gpu::op::SDPA {
public:
    OPENVINO_OP("MultiKVSDPA", "gpu_opset", ov::intel_gpu::op::SDPA);

    MultiKVSDPA() = default;

    MultiKVSDPA(const OutputVector& data_inputs,
                const OutputVector& extra_kv,
                const std::vector<int64_t>& order_q,
                const std::vector<int64_t>& order_k,
                const std::vector<int64_t>& order_v,
                const std::vector<int64_t>& order_out,
                ov::element::Type output_type = ov::element::dynamic);

    bool visit_attributes(ov::AttributeVisitor& visitor) override;
    void validate_and_infer_types() override;

    std::shared_ptr<Node> clone_with_new_inputs(const ov::OutputVector& new_args) const override;

    size_t get_kv_segments() const {
        return m_kv_segments;
    }

    static constexpr size_t data_inputs_num = 5;

protected:
    size_t m_kv_segments = 1;
};

}  // namespace ov::intel_gpu::op
