// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "multi_kv_sdpa_fusion.hpp"

#include <algorithm>
#include <cmath>
#include <memory>
#include <vector>

#include "intel_gpu/op/multi_kv_sdpa.hpp"
#include "intel_gpu/op/sdpa.hpp"
#include "openvino/core/graph_util.hpp"
#include "openvino/core/rt_info.hpp"
#include "openvino/core/validation_util.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/pass/pattern/op/wrap_type.hpp"

namespace ov::intel_gpu {
namespace {

constexpr size_t mask_idx = 3;
constexpr size_t scale_idx = 4;
// The sdpa_ocl kernel reads at most 4 K / V segments.
constexpr size_t max_segments = 4;
// The SDPA query rows above which sdpa_opt always runs the multi-token stages, the only ones with a multi-KV kernel.
constexpr size_t max_single_token_rows = 4;

struct Segment {
    std::shared_ptr<ov::intel_gpu::op::SDPA> sdpa;
    std::shared_ptr<ov::Node> reshape;  // null if the SDPA feeds the Add directly
    bool tensor_mask = false;
    float scale = 0.0f;
};

bool is_plain_add(const std::shared_ptr<ov::Node>& node) {
    return ov::is_type<ov::op::v1::Add>(node) && node->get_autob() == ov::op::AutoBroadcastType::NUMPY && node->get_input_partial_shape(0).is_static() &&
           node->get_input_partial_shape(0) == node->get_input_partial_shape(1) && node->get_input_partial_shape(0) == node->get_output_partial_shape(0);
}

// Whether `add` is an inner node of the Add tree rooted at its consumer: the callback then waits for the root.
bool feeds_add_tree(const std::shared_ptr<ov::Node>& add) {
    const auto& targets = add->get_output_target_inputs(0);
    return targets.size() == 1 && is_plain_add(targets.begin()->get_node()->shared_from_this());
}

// The leaves of the Add tree, in input order. False if the tree has a branch the fusion cannot take.
bool collect_leaves(const ov::Output<ov::Node>& out, bool root, std::vector<ov::Output<ov::Node>>& leaves) {
    const auto node = out.get_node_shared_ptr();
    if (is_plain_add(node) && (root || node->get_output_target_inputs(0).size() == 1)) {
        return collect_leaves(node->input_value(0), false, leaves) && collect_leaves(node->input_value(1), false, leaves);
    }
    leaves.push_back(out);
    return true;
}

std::shared_ptr<ov::op::v0::Constant> scalar_constant(const ov::Output<ov::Node>& out) {
    if (out.get_partial_shape().is_dynamic() || ov::shape_size(out.get_shape()) != 1) {
        return nullptr;
    }
    return ov::util::get_constant_from_source(out);
}

bool make_segment(const ov::Output<ov::Node>& leaf, Segment& seg) {
    auto node = leaf.get_node_shared_ptr();
    if (node->get_output_target_inputs(0).size() != 1) {
        return false;
    }
    if (ov::is_type<ov::op::v1::Reshape>(node)) {
        seg.reshape = node;
        node = node->get_input_node_shared_ptr(0);
        if (node->get_output_target_inputs(0).size() != 1) {
            return false;
        }
    }
    // Exactly op::SDPA: its subclasses (IndirectSDPA, MultiKVSDPA) carry other inputs.
    if (node->get_type_info() != ov::intel_gpu::op::SDPA::get_type_info_static()) {
        return false;
    }
    seg.sdpa = ov::as_type_ptr<ov::intel_gpu::op::SDPA>(node);
    const auto& sdpa = seg.sdpa;
    if (sdpa->get_causal() || sdpa->get_kv_compressed() || sdpa->get_sliding_window_size() != 0 || sdpa->get_input_size() > 5 || sdpa->get_output_size() != 1) {
        return false;
    }
    for (size_t i = 0; i < 3; ++i) {
        const auto& pshape = sdpa->get_input_partial_shape(i);
        if (pshape.is_dynamic() || pshape.size() != 4 || sdpa->get_input_element_type(i) != ov::element::f16) {
            return false;
        }
    }
    if (sdpa->get_output_element_type(0) != ov::element::f16 || sdpa->get_output_partial_shape(0).is_dynamic()) {
        return false;
    }

    const auto& order_q = sdpa->get_input0_transpose_order();
    const auto head_size = sdpa->get_input_shape(0)[order_q.size() == 4 ? order_q[3] : 3];
    if (sdpa->get_input_size() > scale_idx) {
        const auto scale = scalar_constant(sdpa->input_value(scale_idx));
        if (!scale) {
            return false;
        }
        seg.scale = scale->cast_vector<float>()[0];
    } else {
        seg.scale = 1.0f / std::sqrt(static_cast<float>(head_size));
    }

    if (sdpa->get_input_size() > mask_idx) {
        const auto& mask = sdpa->input_value(mask_idx);
        if (const auto scalar = scalar_constant(mask)) {
            // A finite constant shifts every score of a row equally, which the softmax cancels.
            if (!std::isfinite(scalar->cast_vector<float>()[0])) {
                return false;
            }
        } else {
            if (mask.get_partial_shape().is_dynamic() || mask.get_element_type() != sdpa->get_input_element_type(0)) {
                return false;
            }
            seg.tensor_mask = true;
        }
    }
    return true;
}

size_t order_axis(const std::vector<int64_t>& order, size_t idx) {
    return order.size() == 4 ? static_cast<size_t>(order[idx]) : idx;
}

// MultiKVSDPA has no fallback impl, so only shapes sdpa_ocl takes are fused: several query rows, a positive scale, and
// equal K / V head counts and head sizes up to 512 with the head dim innermost.
bool sdpa_ocl_supports(const Segment& seg) {
    const auto& sdpa = seg.sdpa;
    const auto& order_q = sdpa->get_input0_transpose_order();
    const auto& order_k = sdpa->get_input1_transpose_order();
    const auto& order_v = sdpa->get_input2_transpose_order();
    if (order_axis(order_q, 3) != 3 || order_axis(order_k, 3) != 3 || order_axis(order_v, 3) != 3 || !(seg.scale > 0.0f)) {
        return false;
    }
    const auto& k_shape = sdpa->get_input_shape(1);
    const auto& v_shape = sdpa->get_input_shape(2);
    return sdpa->get_input_shape(0)[order_axis(order_q, 2)] > max_single_token_rows && k_shape[3] == v_shape[3] && k_shape[3] <= 512 &&
           k_shape[order_axis(order_k, 1)] == v_shape[order_axis(order_v, 1)];
}

// K / V of `b` have the shapes of `a` but the sequence length.
bool same_but_sequence(const ov::Shape& a, const ov::Shape& b, const std::vector<int64_t>& order) {
    const size_t seq_axis = order.size() == 4 ? static_cast<size_t>(order[2]) : 2;
    for (size_t axis = 0; axis < a.size(); ++axis) {
        if (axis != seq_axis && a[axis] != b[axis]) {
            return false;
        }
    }
    return true;
}

}  // namespace

MultiKVSDPAFusion::MultiKVSDPAFusion() {
    using namespace ov::pass::pattern;

    auto add_m = wrap_type<ov::op::v1::Add>();

    ov::matcher_pass_callback callback = [=, this](Matcher& m) {
        const auto add = m.get_match_root();
        if (!is_plain_add(add) || feeds_add_tree(add) || transformation_callback(add)) {
            return false;
        }

        std::vector<ov::Output<ov::Node>> leaves;
        if (!collect_leaves(add->output(0), true, leaves) || leaves.size() < 2 || leaves.size() > max_segments) {
            return false;
        }

        std::vector<Segment> segments(leaves.size());
        for (size_t i = 0; i < leaves.size(); ++i) {
            if (!make_segment(leaves[i], segments[i])) {
                return false;
            }
        }

        const auto& ref = segments[0];
        if (!sdpa_ocl_supports(ref)) {
            return false;
        }
        size_t masked = 0;
        for (const auto& seg : segments) {
            const auto& s = seg.sdpa;
            const auto& r = ref.sdpa;
            if (s->input_value(0) != r->input_value(0) || s->get_input0_transpose_order() != r->get_input0_transpose_order() ||
                s->get_input1_transpose_order() != r->get_input1_transpose_order() || s->get_input2_transpose_order() != r->get_input2_transpose_order() ||
                s->get_output_transpose_order() != r->get_output_transpose_order() || s->get_output_type() != r->get_output_type() || seg.scale != ref.scale ||
                s->get_output_shape(0) != r->get_output_shape(0)) {
                return false;
            }
            if (static_cast<bool>(seg.reshape) != static_cast<bool>(ref.reshape) ||
                (seg.reshape && seg.reshape->get_output_shape(0) != ref.reshape->get_output_shape(0))) {
                return false;
            }
            if (!same_but_sequence(r->get_input_shape(1), s->get_input_shape(1), r->get_input1_transpose_order()) ||
                !same_but_sequence(r->get_input_shape(2), s->get_input_shape(2), r->get_input2_transpose_order())) {
                return false;
            }
            masked += seg.tensor_mask ? 1 : 0;
        }
        if (masked > 1) {
            return false;
        }

        // The tensor-masked SDPA becomes segment 0, the only one the kernel applies a mask to.
        std::stable_partition(segments.begin(), segments.end(), [](const Segment& seg) {
            return seg.tensor_mask;
        });

        const auto& first = segments[0].sdpa;
        const auto q_type = first->get_input_element_type(0);
        ov::Output<ov::Node> mask =
            segments[0].tensor_mask ? first->input_value(mask_idx) : ov::op::v0::Constant::create(q_type, ov::Shape{}, {0.0f})->output(0);
        ov::Output<ov::Node> scale = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{}, {segments[0].scale});
        for (const auto& seg : segments) {
            if (seg.sdpa->get_input_size() > scale_idx) {
                scale = seg.sdpa->input_value(scale_idx);
                break;
            }
        }

        ov::OutputVector data_inputs{first->input_value(0), first->input_value(1), first->input_value(2), mask, scale};
        ov::OutputVector extra_kv;
        ov::NodeVector fused_nodes{add};
        for (size_t i = 0; i < segments.size(); ++i) {
            if (i > 0) {
                extra_kv.push_back(segments[i].sdpa->input_value(1));
                extra_kv.push_back(segments[i].sdpa->input_value(2));
            }
            fused_nodes.push_back(segments[i].sdpa);
            if (segments[i].reshape) {
                fused_nodes.push_back(segments[i].reshape);
            }
        }

        const auto fused = std::make_shared<ov::intel_gpu::op::MultiKVSDPA>(data_inputs,
                                                                            extra_kv,
                                                                            first->get_input0_transpose_order(),
                                                                            first->get_input1_transpose_order(),
                                                                            first->get_input2_transpose_order(),
                                                                            first->get_output_transpose_order(),
                                                                            first->get_output_type());
        fused->set_friendly_name(first->get_friendly_name() + "/multi_kv");
        std::shared_ptr<ov::Node> result = fused;
        if (const auto& reshape = segments[0].reshape) {
            result = reshape->clone_with_new_inputs({fused, reshape->input_value(1)});
        }
        result->set_friendly_name(add->get_friendly_name());
        ov::copy_runtime_info(fused_nodes, {fused, result});
        ov::replace_node(add, result);
        return true;
    };

    auto m = std::make_shared<ov::pass::pattern::Matcher>(add_m, "MultiKVSDPAFusion");
    this->register_matcher(m, callback);
}

}  // namespace ov::intel_gpu
