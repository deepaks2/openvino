// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "fc_geglu_fusion.hpp"

#include <limits>

#include "intel_gpu/op/fully_connected.hpp"
#include "intel_gpu/op/placeholder.hpp"
#include "openvino/core/graph_util.hpp"
#include "openvino/core/rt_info.hpp"
#include "openvino/core/validation_util.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/gelu.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/pass/pattern/op/wrap_type.hpp"
#include "ov_ops/glu.hpp"

namespace ov::intel_gpu {

namespace {

struct Projection {
    std::shared_ptr<op::FullyConnected> fc;
    std::shared_ptr<ov::Node> bias_add;  // nullptr if there is no bias
    ov::Output<ov::Node> bias;
};

// Matches FC(x, W, none) or Add(FC(x, W, none), const [1, .., 1, N])
bool get_projection(const ov::Output<ov::Node>& out, Projection& proj) {
    auto node = out.get_node_shared_ptr();
    if (ov::is_type<ov::op::v1::Add>(node)) {
        if (node->get_users().size() != 1)
            return false;
        auto fc = ov::as_type_ptr<op::FullyConnected>(node->get_input_node_shared_ptr(0));
        if (!fc)
            return false;
        const auto& bias_shape = node->get_input_partial_shape(1);
        if (bias_shape.is_dynamic() || node->get_input_partial_shape(0).rank() != bias_shape.rank())
            return false;
        const auto shape = bias_shape.to_shape();
        if (ov::shape_size(shape) != shape.back() || !ov::util::get_constant_from_source(node->input_value(1)))
            return false;
        proj.fc = fc;
        proj.bias_add = node;
        proj.bias = node->input_value(1);
    } else {
        proj.fc = ov::as_type_ptr<op::FullyConnected>(node);
        if (!proj.fc)
            return false;
    }
    return proj.fc->get_users().size() == 1 && ov::is_type<op::Placeholder>(proj.fc->get_input_node_ptr(2));
}

std::shared_ptr<ov::Node> concat_and_fold(const ov::OutputVector& outputs, int64_t axis, const std::string& name) {
    auto concat = std::make_shared<ov::op::v0::Concat>(outputs, axis);
    auto folded = ov::util::get_constant_from_source(concat);
    if (!folded)
        return nullptr;
    folded->set_friendly_name(name);
    ov::copy_runtime_info(ov::as_node_vector(outputs), folded);
    return folded;
}

}  // namespace

FullyConnectedGEGLUFusion::FullyConnectedGEGLUFusion() {
    using namespace ov::pass::pattern;

    // Projections and operand order are validated in the callback
    auto mul_m = wrap_type<ov::op::v1::Multiply>({any_input(), any_input()}, [](const ov::Output<ov::Node>& out) {
        auto node = out.get_node();
        return out.get_element_type() == ov::element::f16 && (ov::is_type_any_of<ov::op::v0::Gelu, ov::op::v7::Gelu>(node->get_input_node_ptr(0)) ||
                                                              ov::is_type_any_of<ov::op::v0::Gelu, ov::op::v7::Gelu>(node->get_input_node_ptr(1)));
    });

    ov::matcher_pass_callback callback = [this](Matcher& m) {
        auto mul = m.get_match_root();
        if (transformation_callback(mul) || mul->get_output_element_type(0) != ov::element::f16 || mul->is_dynamic())
            return false;

        size_t gelu_idx = 0;
        if (!ov::is_type_any_of<ov::op::v0::Gelu, ov::op::v7::Gelu>(mul->get_input_node_ptr(0)))
            gelu_idx = 1;
        auto gelu = mul->get_input_node_shared_ptr(gelu_idx);
        if (!ov::is_type_any_of<ov::op::v0::Gelu, ov::op::v7::Gelu>(gelu) || gelu->get_users().size() != 1)
            return false;

        auto glu_type = ov::op::internal::GLU::GluType::Gelu;
        if (auto gelu7 = ov::as_type_ptr<ov::op::v7::Gelu>(gelu)) {
            if (gelu7->get_approximation_mode() == ov::op::GeluApproximationMode::TANH)
                glu_type = ov::op::internal::GLU::GluType::Gelu_Tanh;
        }

        Projection gate, up;
        if (!get_projection(gelu->input_value(0), gate) || !get_projection(mul->input_value(1 - gelu_idx), up))
            return false;
        if (gate.fc == up.fc || (gate.bias_add == nullptr) != (up.bias_add == nullptr))
            return false;

        // Both projections must read the same activations with same-shaped constant weights
        if (gate.fc->input_value(0) != up.fc->input_value(0))
            return false;
        const auto& in_shape = gate.fc->get_input_partial_shape(0);
        const auto& w_shape = gate.fc->get_input_partial_shape(1);
        if (in_shape.is_dynamic() || w_shape.is_dynamic() || w_shape != up.fc->get_input_partial_shape(1) || w_shape.size() != 2)
            return false;
        if (gate.fc->get_input_element_type(0) != ov::element::f16 || gate.fc->get_output_element_type(0) != ov::element::f16 ||
            up.fc->get_output_element_type(0) != ov::element::f16 || gate.fc->get_input_element_type(1) != ov::element::f16 ||
            up.fc->get_input_element_type(1) != ov::element::f16)
            return false;
        if (!gate.fc->get_transpose_b() || !up.fc->get_transpose_b() || gate.fc->get_weights_layout() != op::FcWeightsLayout::NK ||
            up.fc->get_weights_layout() != op::FcWeightsLayout::NK)
            return false;

        const auto n = static_cast<size_t>(w_shape[0].get_length());
        const auto k = static_cast<size_t>(w_shape[1].get_length());
        if (n % 16 != 0 || k % 16 != 0 || static_cast<size_t>(in_shape[in_shape.size() - 1].get_length()) != k)
            return false;
        // Same output-size limit as fc_geglu_micro: if the impl declines, the merged FC runs with an unfused GLU
        if (ov::shape_size(in_shape.to_shape()) / k * 2 * n > static_cast<size_t>(std::numeric_limits<int32_t>::max()))
            return false;

        auto weights = concat_and_fold({gate.fc->input_value(1), up.fc->input_value(1)}, 0, gate.fc->get_friendly_name() + "_geglu_weights");
        if (!weights)
            return false;

        std::shared_ptr<ov::Node> bias;
        if (gate.bias_add) {
            if (gate.bias.get_partial_shape() != up.bias.get_partial_shape() || gate.bias.get_element_type() != up.bias.get_element_type() ||
                ov::shape_size(gate.bias.get_shape()) != n)
                return false;
            bias = concat_and_fold({gate.bias, up.bias}, static_cast<int64_t>(gate.bias.get_shape().size()) - 1, gate.fc->get_friendly_name() + "_geglu_bias");
            if (!bias)
                return false;
        } else {
            bias = std::make_shared<op::Placeholder>();
        }

        auto fc = std::make_shared<op::FullyConnected>(gate.fc->input_value(0), weights, bias, ov::element::f16);
        fc->set_friendly_name(gate.fc->get_friendly_name() + "_geglu");

        const int64_t axis = static_cast<int64_t>(fc->get_output_partial_shape(0).size()) - 1;
        auto glu = std::make_shared<ov::op::internal::GLU>(fc, axis, static_cast<int64_t>(n), glu_type, 0, ov::element::f16);
        glu->set_friendly_name(mul->get_friendly_name());

        ov::NodeVector from = {gate.fc, up.fc, gelu, mul};
        if (gate.bias_add) {
            from.push_back(gate.bias_add);
            from.push_back(up.bias_add);
        }
        ov::copy_runtime_info(from, {weights, bias, fc, glu});
        ov::replace_node(mul, glu);
        return true;
    };

    auto m = std::make_shared<ov::pass::pattern::Matcher>(mul_m, "FullyConnectedGEGLUFusion");
    this->register_matcher(m, callback);
}

}  // namespace ov::intel_gpu
