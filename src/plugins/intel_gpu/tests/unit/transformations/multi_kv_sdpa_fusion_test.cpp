// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include <memory>
#include <plugin/transformations/multi_kv_sdpa_fusion.hpp>
#include <vector>

#include "common_test_utils/ov_test_utils.hpp"
#include "intel_gpu/op/multi_kv_sdpa.hpp"
#include "intel_gpu/op/sdpa.hpp"
#include "openvino/core/model.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/pass/manager.hpp"

using namespace testing;
using namespace ov::intel_gpu;

namespace {

const std::vector<int64_t> order_q{0, 2, 1, 3};
const std::vector<int64_t> order_out{0, 2, 1, 3};
constexpr size_t batch = 2, heads = 4, q_len = 32, head_size = 64;
constexpr float scale_val = 0.125f;

std::shared_ptr<ov::op::v0::Parameter> make_param(const ov::Shape& shape) {
    return std::make_shared<ov::op::v0::Parameter>(ov::element::f16, shape);
}

ov::Shape kv_shape(size_t len) {
    return {batch, len, heads, head_size};
}

struct Branch {
    std::shared_ptr<ov::op::v0::Parameter> k, v, mask;
};

std::vector<Branch> make_branches(const std::vector<size_t>& lens, const std::vector<bool>& masked) {
    std::vector<Branch> branches;
    for (size_t i = 0; i < lens.size(); ++i) {
        Branch b{make_param(kv_shape(lens[i])), make_param(kv_shape(lens[i])), nullptr};
        if (masked[i])
            b.mask = make_param({batch, 1, 1, lens[i]});
        branches.push_back(b);
    }
    return branches;
}

std::shared_ptr<ov::Node> make_sdpa(const ov::Output<ov::Node>& q, const Branch& b, bool causal = false) {
    auto mask = b.mask ? ov::Output<ov::Node>(b.mask) : ov::op::v0::Constant::create(ov::element::f16, ov::Shape{}, {0.0f})->output(0);
    auto scale = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{}, {scale_val});
    return std::make_shared<op::SDPA>(ov::OutputVector{q, b.k, b.v, mask, scale}, causal, order_q, order_q, order_q, order_out, ov::element::f16);
}

std::shared_ptr<ov::Node> make_reshape(const ov::Output<ov::Node>& x, size_t q_rows = q_len) {
    auto shape = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{3}, {int64_t(batch), int64_t(q_rows), int64_t(heads * head_size)});
    return std::make_shared<ov::op::v1::Reshape>(x, shape, false);
}

ov::ParameterVector all_params(const std::shared_ptr<ov::op::v0::Parameter>& q, const std::vector<Branch>& branches) {
    ov::ParameterVector params{q};
    for (const auto& b : branches) {
        params.push_back(b.k);
        params.push_back(b.v);
        if (b.mask)
            params.push_back(b.mask);
    }
    return params;
}

// Add(Add(Add(r(sdpa0), r(sdpa1)), r(sdpa2)), r(sdpa3)), as the UnifoLM cross-attention exports it.
std::shared_ptr<ov::Model> make_sum_model(const std::vector<size_t>& lens,
                                          const std::vector<bool>& masked,
                                          bool causal_last = false,
                                          bool second_q = false,
                                          size_t q_rows = q_len) {
    auto q = make_param({batch, q_rows, heads, head_size});
    auto q2 = make_param({batch, q_rows, heads, head_size});
    auto branches = make_branches(lens, masked);
    std::shared_ptr<ov::Node> sum;
    for (size_t i = 0; i < branches.size(); ++i) {
        const bool last = i + 1 == branches.size();
        auto r = make_reshape(make_sdpa(second_q && last ? q2 : q, branches[i], causal_last && last), q_rows);
        sum = sum ? std::make_shared<ov::op::v1::Add>(sum, r) : r;
    }
    auto params = all_params(q, branches);
    if (second_q)
        params.push_back(q2);
    return std::make_shared<ov::Model>(ov::OutputVector{sum}, params);
}

}  // namespace

TEST_F(TransformationTestsF, MultiKVSDPAFusion_FourSegmentsMaskedLast) {
    const std::vector<size_t> lens{77, 16, 2, 256};
    const std::vector<bool> masked{false, false, false, true};
    model = make_sum_model(lens, masked);
    manager.register_pass<MultiKVSDPAFusion>();
    {
        auto q = make_param({batch, q_len, heads, head_size});
        auto branches = make_branches(lens, masked);
        // The masked segment moves to the front, the others keep their order.
        const std::vector<size_t> seg_order{3, 0, 1, 2};
        const auto& b0 = branches[seg_order[0]];
        auto scale = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{}, {scale_val});
        ov::OutputVector extra_kv;
        for (size_t i = 1; i < seg_order.size(); ++i) {
            extra_kv.push_back(branches[seg_order[i]].k);
            extra_kv.push_back(branches[seg_order[i]].v);
        }
        auto fused = std::make_shared<op::MultiKVSDPA>(ov::OutputVector{q, b0.k, b0.v, b0.mask, scale},
                                                       extra_kv,
                                                       order_q,
                                                       order_q,
                                                       order_q,
                                                       order_out,
                                                       ov::element::f16);
        model_ref = std::make_shared<ov::Model>(ov::OutputVector{make_reshape(fused)}, all_params(q, branches));
    }
    comparator.enable(FunctionsComparator::CmpValues::CONST_VALUES);
    comparator.enable(FunctionsComparator::CmpValues::ATTRIBUTES);
}

TEST_F(TransformationTestsF, MultiKVSDPAFusion_TwoSegmentsNoMask) {
    const std::vector<size_t> lens{16, 77};
    const std::vector<bool> masked{false, false};
    model = make_sum_model(lens, masked);
    manager.register_pass<MultiKVSDPAFusion>();
    {
        auto q = make_param({batch, q_len, heads, head_size});
        auto branches = make_branches(lens, masked);
        auto mask = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{}, {0.0f});
        auto scale = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{}, {scale_val});
        auto fused = std::make_shared<op::MultiKVSDPA>(ov::OutputVector{q, branches[0].k, branches[0].v, mask, scale},
                                                       ov::OutputVector{branches[1].k, branches[1].v},
                                                       order_q,
                                                       order_q,
                                                       order_q,
                                                       order_out,
                                                       ov::element::f16);
        model_ref = std::make_shared<ov::Model>(ov::OutputVector{make_reshape(fused)}, all_params(q, branches));
    }
    comparator.enable(FunctionsComparator::CmpValues::CONST_VALUES);
    comparator.enable(FunctionsComparator::CmpValues::ATTRIBUTES);
}

TEST_F(TransformationTestsF, MultiKVSDPAFusion_NoFire_DifferentQuery) {
    model = make_sum_model({77, 16}, {false, false}, false, true);
    manager.register_pass<MultiKVSDPAFusion>();
}

TEST_F(TransformationTestsF, MultiKVSDPAFusion_NoFire_Causal) {
    model = make_sum_model({77, 16}, {false, false}, true);
    manager.register_pass<MultiKVSDPAFusion>();
}

TEST_F(TransformationTestsF, MultiKVSDPAFusion_NoFire_TwoTensorMasks) {
    model = make_sum_model({77, 16, 256}, {true, false, true});
    manager.register_pass<MultiKVSDPAFusion>();
}

TEST_F(TransformationTestsF, MultiKVSDPAFusion_NoFire_TooManySegments) {
    model = make_sum_model({77, 16, 2, 256, 8}, {false, false, false, false, false});
    manager.register_pass<MultiKVSDPAFusion>();
}

// Four query rows run the single-token stage, which has no multi-KV kernel.
TEST_F(TransformationTestsF, MultiKVSDPAFusion_NoFire_FewQueryRows) {
    model = make_sum_model({77, 16}, {false, false}, false, false, 4);
    manager.register_pass<MultiKVSDPAFusion>();
}
