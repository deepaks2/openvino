// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <cmath>
#include <intel_gpu/primitives/data.hpp>
#include <intel_gpu/primitives/fully_connected.hpp>
#include <intel_gpu/primitives/input_layout.hpp>
#include <intel_gpu/primitives/reorder.hpp>
#include <intel_gpu/primitives/swiglu.hpp>

#include "common_utils/device_queries.hpp"
#include "fully_connected_inst.h"
#include "ov_ops/glu.hpp"
#include "random_generator.hpp"
#include "test_utils.h"

using namespace cldnn;
using namespace ::tests;

namespace {

struct fc_geglu_params {
    int64_t m;
    int64_t k;
    int64_t n;
    bool bias;
    bool tanh;
    bool expect_fused;
};

class fc_geglu_micro_gpu_test : public ::testing::TestWithParam<fc_geglu_params> {};

float gelu_ref(float x, bool tanh_approx) {
    if (tanh_approx)
        return 0.5f * x * (1.0f + std::tanh(0.7978845608f * (x + 0.044715f * x * x * x)));
    return 0.5f * x * (1.0f + std::erf(x * 0.7071067811865475f));
}

TEST_P(fc_geglu_micro_gpu_test, fused_matches_reference) {
    const auto p = GetParam();
    auto& engine = get_test_engine();
    auto config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    if (!engine.get_device_info().supports_immad || !cldnn::query_microkernels_supported(engine, config))
        GTEST_SKIP();

    tests::random_generator rg(GET_SUITE_NAME);
    auto x = rg.generate_random_1d<ov::float16>(p.m * p.k, -1.0f, 1.0f);
    auto w = rg.generate_random_1d<ov::float16>(2 * p.n * p.k, -0.2f, 0.2f);
    auto b = rg.generate_random_1d<ov::float16>(2 * p.n, -0.5f, 0.5f);

    auto input_mem = engine.allocate_memory({{p.m, p.k}, data_types::f16, format::bfyx});
    auto weights_mem = engine.allocate_memory({{2 * p.n, p.k}, data_types::f16, format::bfyx});
    auto bias_mem = engine.allocate_memory({{1, 2 * p.n}, data_types::f16, format::bfyx});
    set_values(input_mem, x);
    set_values(weights_mem, w);
    set_values(bias_mem, b);

    const auto glu_type = p.tanh ? ov::op::internal::GLU::GluType::Gelu_Tanh : ov::op::internal::GLU::GluType::Gelu;
    topology topology(input_layout("input", input_mem->get_layout()), data("weights", weights_mem));
    if (p.bias)
        topology.add(data("bias", bias_mem));
    topology.add(fully_connected("fc", input_info("input"), "weights", p.bias ? "bias" : "", data_types::f16, 2, 2));
    topology.add(swiglu("glu", input_info("fc"), -1, p.n, glu_type, 0, tensor()));
    topology.add(reorder("out", input_info("glu"), format::bfyx, data_types::f32));

    network net(engine, topology, config);
    net.set_input_data("input", input_mem);
    auto outputs = net.execute();

    const auto fc_inst = net.get_primitive("fc");
    const bool fused = fc_inst->get_node().has_fused_primitives();
    ASSERT_EQ(fused, p.expect_fused);
    if (fused) {
        ASSERT_NE(fc_inst->get_impl()->get_kernel_name().find("geglu"), std::string::npos) << fc_inst->get_impl()->get_kernel_name();
    }

    auto out_mem = outputs.at("out").get_memory();
    cldnn::mem_lock<float, mem_lock_type::read> out(out_mem, get_test_stream());
    ASSERT_EQ(out.size(), static_cast<size_t>(p.m * p.n));
    for (int64_t i = 0; i < p.m; ++i) {
        for (int64_t j = 0; j < p.n; ++j) {
            float gate = p.bias ? static_cast<float>(b[j]) : 0.0f;
            float up = p.bias ? static_cast<float>(b[p.n + j]) : 0.0f;
            for (int64_t kk = 0; kk < p.k; ++kk) {
                const float xv = static_cast<float>(x[i * p.k + kk]);
                gate += xv * static_cast<float>(w[j * p.k + kk]);
                up += xv * static_cast<float>(w[(p.n + j) * p.k + kk]);
            }
            const float ref = gelu_ref(gate, p.tanh) * up;
            ASSERT_NEAR(out[i * p.n + j], ref, 1e-2f + 1e-2f * std::fabs(ref)) << "m=" << i << " n=" << j;
        }
    }
}

INSTANTIATE_TEST_SUITE_P(smoke,
                         fc_geglu_micro_gpu_test,
                         ::testing::Values(fc_geglu_params{256, 320, 128, true, false, true},
                                           fc_geglu_params{100, 64, 48, false, false, true},
                                           fc_geglu_params{77, 128, 64, true, true, true},
                                           fc_geglu_params{33, 32, 40, true, false, false}));

}  // namespace
