// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "include/batch_headers/common.cl"
#include "include/batch_headers/generic_vector_ops.cl"
#include "include/batch_headers/tile_ops.cl"

#define UG(suffix) CAT(ugemm_geglu, suffix)

#define SG_TILE_M UG(_sg_tile_m)
#define SG_TILE_N UG(_sg_tile_n)
#define WG_TILE_M UG(_wg_tile_m)
#define WG_TILE_N UG(_wg_tile_n)
#define C_BLOCK0  UG(_c_type_block0)
#define C_BLOCK1  UG(_c_type_block1)
#define C_NBLOCK0 UG(_c_type_nblock0)
#define C_NBLOCK1 UG(_c_type_nblock1)

DECLARE_2D_TILE(geglu_tile_type, half, SUBGROUP_SIZE, C_BLOCK0, C_BLOCK1, C_NBLOCK0, C_NBLOCK1)

#define unroll_for __attribute__((opencl_unroll_hint)) for

inline float geglu_gelu(float x) {
#if GELU_TANH
    return 0.5f * x * (1.0f + tanh(0.79788458347320556640625f * x * (1.0f + 0.044715f * x * x)));
#else
    // erf via Abramowitz-Stegun 7.1.26 (|error| < 1.5e-7), the same approximation the oneDNN GPU gelu_erf uses
    const float z = fabs(x) * 0.7071067811865475f;
    const float t = native_recip(fma(0.3275911f, z, 1.0f));
    const float p = t * fma(t, fma(t, fma(t, fma(t, 1.061405429f, -1.453152027f), 1.421413741f), -0.284496736f), 0.254829592f);
    const float e = 1.0f - p * native_exp(-z * z);
    return 0.5f * x * (1.0f + copysign(e, x));
#endif
}

#if USE_2D_STORE
#pragma OPENCL EXTENSION cl_intel_subgroup_2d_block_io : enable
// Lanes hold consecutive features of a token, i.e. the columns of a row-major [n, m] block, so 8 tokens x 16 features
// go out per 2D block write; the hardware drops the parts outside of the [n, m] surface.
inline void geglu_store(geglu_tile_type t, global half* output, int m, int n, int sg_i0, int sg_j0) {
    unroll_for(int i0 = 0; i0 < C_BLOCK0 * C_NBLOCK0; i0 += SUBGROUP_SIZE) {
        unroll_for(int j0 = 0; j0 < C_BLOCK1 * C_NBLOCK1; j0 += 8) {
            ushort8 v;
            unroll_for(int r = 0; r < 8; r++) {
                const int j = j0 + r;
                v[r] = as_ushort(t.x[i0 / C_BLOCK0 + C_NBLOCK0 * (j / C_BLOCK1)][(i0 % C_BLOCK0) / SUBGROUP_SIZE + (j % C_BLOCK1) * (C_BLOCK0 / SUBGROUP_SIZE)]);
            }
            intel_sub_group_2d_block_write_16b_8r16x1c((global void*)output,
                                                       m * (int)sizeof(half),
                                                       n,
                                                       m * (int)sizeof(half),
                                                       (int2)(sg_i0 + i0, sg_j0 + j0),
                                                       (private ushort*)&v);
        }
    }
}
#endif

// out[token, f] = gelu(x[token] . W[gate_f] + b[gate_f]) * (x[token] . W[up_f] + b[up_f]), f < m.
// The weights are [2m, k] row-major with the gate rows at GATE_IDX * m, so each half is a regular
// micro GEMM with lda = k; C is column-major [m, n] which matches the [n, m] row-major output.
// The gelu result is rounded to half like the output of a separate gate FC.
__attribute__((intel_reqd_sub_group_size(SUBGROUP_SIZE))) KERNEL(fc_geglu_micro)(OPTIONAL_SHAPE_INFO_ARG const global half* input,
                                                                                 const global half* weights,
                                                                                 global half* output,
#if HAS_BIAS
                                                                                 const global half* bias,
#endif
                                                                                 int m,
                                                                                 int n,
                                                                                 int k,
                                                                                 int group_m
#if USE_SLM
                                                                                 ,
                                                                                 local int* slm
#endif
) {
    const uint sg_i = sub_group_broadcast(get_local_id(0) / SUBGROUP_SIZE, 0);
    const uint sg_j = sub_group_broadcast(get_local_id(1), 0);
    // Work-groups are walked in bands of group_m weight tiles, so that a band of weights stays in cache
    // while all token tiles pass through it, instead of streaming every weight tile once per token tile.
    const uint tiles_m = get_num_groups(0);
    const uint tiles_n = get_num_groups(1);
    const uint wg_id = get_group_id(0) + get_group_id(1) * tiles_m;
    const uint band = wg_id / (group_m * tiles_n);
    const uint band_m = min((uint)group_m, tiles_m - band * group_m);
    const uint in_band = wg_id - band * group_m * tiles_n;
    const uint wg_i0 = (band * group_m + in_band % band_m) * WG_TILE_M;
    const uint wg_j0 = (in_band / band_m) * WG_TILE_N;
    const uint sg_i0 = wg_i0 + sg_i * SG_TILE_M;
    const uint sg_j0 = wg_j0 + sg_j * SG_TILE_N;

    const global half* w_gate = weights + (size_t)(GATE_IDX * m) * k;
    const global half* w_up = weights + (size_t)((1 - GATE_IDX) * m) * k;
#if HAS_BIAS
    const global half* b_gate = bias + GATE_IDX * m;
    const global half* b_up = bias + (1 - GATE_IDX) * m;
#endif

    const int sglid = get_sub_group_local_id();
    const int br = C_BLOCK0;
    const int nbr = C_NBLOCK0;
    const int bc = C_BLOCK1;
    const int nbc = C_NBLOCK1;
    const int sg = SUBGROUP_SIZE;

#if USE_SLM
    UG(_c_type) c_gate = UG()(w_gate, k, input, k, m, n, k, wg_i0, wg_j0, 0, sg_i, sg_j, slm);
#else
    UG(_c_type) c_gate = UG()(w_gate, k, input, k, m, n, k, wg_i0, wg_j0, 0, sg_i, sg_j, 0);
#endif

    geglu_tile_type act;
    unroll_for(int i0 = 0; i0 < br * nbr; i0 += sg) {
        const int i = sg_i0 + i0 + sglid;
#if HAS_BIAS
        const float bg = (i < m) ? convert_float(b_gate[i]) : 0.0f;
#else
        const float bg = 0.0f;
#endif
        unroll_for(int j = 0; j < bc * nbc; j++) {
            const int ri = i0 / br + nbr * (j / bc);
            const int rj = (i0 % br) / sg + (j % bc) * (br / sg);
            act.x[ri][rj] = convert_half(geglu_gelu(c_gate.x[ri][rj] + bg));
        }
    }

#if USE_SLM
    // The second GEMM reuses the SLM buffer of the first one.
    barrier(CLK_LOCAL_MEM_FENCE);
    UG(_c_type) c_up = UG()(w_up, k, input, k, m, n, k, wg_i0, wg_j0, 0, sg_i, sg_j, slm);
#else
    UG(_c_type) c_up = UG()(w_up, k, input, k, m, n, k, wg_i0, wg_j0, 0, sg_i, sg_j, 0);
#endif

    unroll_for(int i0 = 0; i0 < br * nbr; i0 += sg) {
        const int i = sg_i0 + i0 + sglid;
#if HAS_BIAS
        const float bu = (i < m) ? convert_float(b_up[i]) : 0.0f;
#else
        const float bu = 0.0f;
#endif
        unroll_for(int j = 0; j < bc * nbc; j++) {
            const int ri = i0 / br + nbr * (j / bc);
            const int rj = (i0 % br) / sg + (j % bc) * (br / sg);
            act.x[ri][rj] = convert_half((c_up.x[ri][rj] + bu) * convert_float(act.x[ri][rj]));
        }
    }

#if USE_2D_STORE
    // 2D block writes need a 64-byte aligned surface
    if (((ulong)output & 63) == 0) {
        geglu_store(act, output, m, n, sg_i0, sg_j0);
        return;
    }
#endif
    tile_store(act, output, m, n, m, sg_i0, sg_j0);
}
