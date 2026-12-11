// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "openvino/pass/graph_rewrite.hpp"

namespace ov::intel_gpu {

/// @brief Fuses a sum of attentions that share the query into one op::MultiKVSDPA:
///
///   Add(...Add([Reshape](SDPA(Q, K_0, V_0, mask_0)), [Reshape](SDPA(Q, K_1, V_1, mask_1)))..., [Reshape](SDPA(Q, K_n, V_n)))
///      becomes
///   [Reshape](MultiKVSDPA(Q, K_0, V_0, mask_0, scale, K_1, V_1, ..., K_n, V_n))
///
/// Each segment keeps its own softmax (the kernel runs one online softmax per segment and sums the normalized
/// outputs), so this is not attention over the concatenated keys. The SDPAs must be non-causal internal op::SDPA
/// with static f16 K / V that differ only in sequence length, the same orders and the same constant scale. At most
/// one of them may have a tensor mask (it becomes segment 0); any other mask must be a finite scalar constant,
/// which a softmax ignores. 2 to 4 SDPAs, each with a single consumer.
class MultiKVSDPAFusion : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("MultiKVSDPAFusion");
    MultiKVSDPAFusion();
};

}  // namespace ov::intel_gpu
