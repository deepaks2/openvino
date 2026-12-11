// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <memory>
#include <utility>

#include "fully_connected_inst.h"
#include "intel_gpu/primitives/swiglu.hpp"
#include "program_node.h"
#include "registry/implementation_manager.hpp"

using namespace cldnn;  // TODO: Remove once namespaces are aligned

namespace ov::intel_gpu::ocl {

// FullyConnected with a fused GEGLU epilogue: the [2N, K] weights hold the gate and the up
// projections, the kernel runs both GEMMs with oneDNN micro-GEMMs and writes
// gelu(x * W_gate + b_gate) * (x * W_up + b_up) as [M, N] without the [M, 2N] intermediate.
struct FullyConnectedGegluMicro : public ImplementationManager {
    OV_GPU_PRIMITIVE_IMPL("ocl::fc::geglu_micro")
    explicit FullyConnectedGegluMicro(shape_types shape_type, ValidateFunc vf = nullptr) : ImplementationManager(impl_types::ocl, shape_type, std::move(vf)) {}

    [[nodiscard]] std::unique_ptr<primitive_impl> create_impl(const program_node& node, const RuntimeParams& params) const override;

    [[nodiscard]] in_out_fmts_t query_formats(const program_node& node) const override {
        std::vector<format::type> in_fmts;
        for (size_t i = 0; i < node.get_dependencies().size(); i++) {
            in_fmts.push_back(format::get_default_format(node.get_input_layout(i).get_rank()));
        }
        return {in_fmts, {format::get_default_format(node.get_output_layout(0).get_rank())}};
    }

    // Whether a GLU of the given type along the last axis can be folded into this FC node by this impl.
    [[nodiscard]] static bool supports(const fully_connected_node& node, const swiglu& glu);

    [[nodiscard]] bool validate_impl(const program_node& node) const override;
};

}  // namespace ov::intel_gpu::ocl
