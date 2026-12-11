// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include <algorithm>
#include <memory>
#include <plugin/transformations/fc_geglu_fusion.hpp>
#include <vector>

#include "common_test_utils/ov_test_utils.hpp"
#include "intel_gpu/op/fully_connected.hpp"
#include "intel_gpu/op/placeholder.hpp"
#include "openvino/core/model.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/gelu.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/pass/manager.hpp"
#include "ov_ops/glu.hpp"

using namespace testing;
using namespace ov::intel_gpu;

namespace {

std::shared_ptr<ov::Node> make_fc(const ov::Output<ov::Node>& x, size_t n, size_t k, float w_val, bool with_bias, float b_val) {
    auto weights = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{n, k}, {w_val});
    auto no_bias = std::make_shared<op::Placeholder>();
    std::shared_ptr<ov::Node> out = std::make_shared<op::FullyConnected>(x, weights, no_bias, ov::element::f16);
    if (with_bias)
        out = std::make_shared<ov::op::v1::Add>(out, ov::op::v0::Constant::create(ov::element::f16, ov::Shape{1, 1, n}, {b_val}));
    return out;
}

std::shared_ptr<ov::Model> make_geglu_model(size_t n, size_t k, bool with_bias, bool tanh, bool gelu_first, bool same_input = true, size_t rows = 64) {
    auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::Shape{2, rows, k});
    auto x2 = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::Shape{2, rows, k});
    auto gate = make_fc(x, n, k, 1.0f, with_bias, 0.5f);
    auto up = make_fc(same_input ? x : x2, n, k, 2.0f, with_bias, 0.25f);
    std::shared_ptr<ov::Node> gelu;
    if (tanh)
        gelu = std::make_shared<ov::op::v7::Gelu>(gate, ov::op::GeluApproximationMode::TANH);
    else
        gelu = std::make_shared<ov::op::v7::Gelu>(gate, ov::op::GeluApproximationMode::ERF);
    auto mul = gelu_first ? std::make_shared<ov::op::v1::Multiply>(gelu, up) : std::make_shared<ov::op::v1::Multiply>(up, gelu);
    ov::ParameterVector params{x};
    if (!same_input)
        params.push_back(x2);
    return std::make_shared<ov::Model>(ov::OutputVector{mul}, params);
}

std::shared_ptr<ov::Model> make_fused_model(size_t n, size_t k, bool with_bias, bool tanh) {
    auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::Shape{2, 64, k});
    std::vector<float> w(2 * n * k, 1.0f);
    std::fill(w.begin() + n * k, w.end(), 2.0f);
    auto weights = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{2 * n, k}, w);
    std::shared_ptr<ov::Node> bias;
    if (with_bias) {
        std::vector<float> b(2 * n, 0.5f);
        std::fill(b.begin() + n, b.end(), 0.25f);
        bias = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{1, 1, 2 * n}, b);
    } else {
        bias = std::make_shared<op::Placeholder>();
    }
    auto fc = std::make_shared<op::FullyConnected>(x, weights, bias, ov::element::f16);
    auto glu_type = tanh ? ov::op::internal::GLU::GluType::Gelu_Tanh : ov::op::internal::GLU::GluType::Gelu;
    auto glu = std::make_shared<ov::op::internal::GLU>(fc, 2, static_cast<int64_t>(n), glu_type, 0, ov::element::f16);
    return std::make_shared<ov::Model>(ov::OutputVector{glu}, ov::ParameterVector{x});
}

}  // namespace

TEST_F(TransformationTestsF, FullyConnectedGEGLUFusion_NoBias) {
    model = make_geglu_model(64, 32, false, false, true);
    manager.register_pass<FullyConnectedGEGLUFusion>();
    model_ref = make_fused_model(64, 32, false, false);
    comparator.enable(FunctionsComparator::CmpValues::CONST_VALUES);
}

TEST_F(TransformationTestsF, FullyConnectedGEGLUFusion_BiasTanhSwappedInputs) {
    model = make_geglu_model(64, 32, true, true, false);
    manager.register_pass<FullyConnectedGEGLUFusion>();
    model_ref = make_fused_model(64, 32, true, true);
    comparator.enable(FunctionsComparator::CmpValues::CONST_VALUES);
}

TEST_F(TransformationTestsF, FullyConnectedGEGLUFusion_UnalignedN_NotFused) {
    model = make_geglu_model(40, 32, false, false, true);
    manager.register_pass<FullyConnectedGEGLUFusion>();
}

TEST_F(TransformationTestsF, FullyConnectedGEGLUFusion_DifferentInputs_NotFused) {
    model = make_geglu_model(64, 32, false, false, true, false);
    manager.register_pass<FullyConnectedGEGLUFusion>();
}

TEST_F(TransformationTestsF, FullyConnectedGEGLUFusion_OutputOverInt32_NotFused) {
    // M * 2N = 2 * 2^21 * 1024 = 2^32 elements exceeds the int32 limit of fc_geglu_micro
    model = make_geglu_model(512, 32, false, false, true, true, size_t{1} << 21);
    manager.register_pass<FullyConnectedGEGLUFusion>();
}
