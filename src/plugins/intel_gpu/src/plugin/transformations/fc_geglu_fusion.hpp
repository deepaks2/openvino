// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "openvino/pass/matcher_pass.hpp"

namespace ov::intel_gpu {

// Merges the two projections of a GELU-gated linear unit (GEGLU)
//   Multiply(FC(x, W_up) [+ b_up], Gelu(FC(x, W_gate) [+ b_gate]))
// into GLU(FC(x, concat(W_gate, W_up), concat(b_gate, b_up))) with a GELU gate.
// The GLU is then folded into the FC, so the [M, 2N] projection is never stored.
// Only static f16 FCs with constant weights and N, K multiples of 16 are merged.
class FullyConnectedGEGLUFusion : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("FullyConnectedGEGLUFusion");
    FullyConnectedGEGLUFusion();
};

}  // namespace ov::intel_gpu
