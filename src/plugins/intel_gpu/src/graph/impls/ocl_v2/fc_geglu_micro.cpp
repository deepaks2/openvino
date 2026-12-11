// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// micro_utils.hpp goes first: oneDNN headers clash with cldnn::hash_combine once cldnn namespace is in use
#ifdef OV_GPU_WITH_ONEDNN_MICROKERNELS
#    include "micro_utils.hpp"
#endif

#include <algorithm>
#include <limits>

#include "common_utils/device_queries.hpp"
#include "data_inst.h"
#include "fc_geglu_micro.hpp"
#include "fully_connected_inst.h"
#include "intel_gpu/primitives/fully_connected.hpp"
#include "intel_gpu/runtime/debug_configuration.hpp"
#include "primitive_ocl_base.hpp"
#include "utils/kernel_generator.hpp"

namespace ov::intel_gpu::ocl {
namespace {

constexpr size_t subgroup_size = 16;

struct GegluShape {
    size_t m = 0;  // tokens
    size_t n = 0;  // output features (half of the weights rows)
    size_t k = 0;
};

// Weight layouts are canonicalized to 4D, so [2N, K] may arrive as [2N, K, 1, 1].
bool get_nk(const cldnn::layout& l, size_t& n, size_t& k) {
    const auto& ps = l.get_partial_shape();
    if (ps.is_dynamic() || ps.size() < 2) {
        return false;
    }
    for (size_t i = 2; i < ps.size(); ++i) {
        if (ps[i].get_length() != 1) {
            return false;
        }
    }
    n = static_cast<size_t>(ps[0].get_length());
    k = static_cast<size_t>(ps[1].get_length());
    return true;
}

GegluShape get_shape(const RuntimeParams& params) {
    GegluShape s;
    size_t n2 = 0;
    OPENVINO_ASSERT(get_nk(params.get_input_layout(1), n2, s.k), "[GPU] fc_geglu_micro: unexpected weights shape");
    s.n = n2 / 2;
    s.m = params.get_input_layout(0).count() / s.k;
    return s;
}

const swiglu& get_glu(const RuntimeParams& params) {
    for (const auto& fd : params.fused_desc) {
        if (fd.is_type<swiglu>()) {
            return *fd.typed_desc<swiglu>();
        }
    }
    OPENVINO_THROW("[GPU] fc_geglu_micro: no fused GLU");
}

#ifdef OV_GPU_WITH_ONEDNN_MICROKERNELS

// Host payload (cross-thread argument bytes) of the kernel.
constexpr int host_argument_bytes = 256;

class FCGegluMicroGenerator : public KernelGenerator {
public:
    FCGegluMicroGenerator() : KernelGenerator("fc_geglu_micro") {}

    [[nodiscard]] KernelData get_kernel_data(const RuntimeParams& params) const override {
        const auto s = get_shape(params);
        const auto& device_info = params.get_device_info();

        micro::HWInformation hw_info;
        hw_info.euCount = device_info.execution_units_count;
        hw_info.gmdid = device_info.ip_version;
        hw_info.systolicAvailable = device_info.supports_immad;

        // C[feature + token * ldc] = sum_k W[feature, k] * X[token, k], so the GEMM is m = N, n = tokens.
        micro::GEMMProblem problem;
        problem.Ta = problem.Ta_ext = micro::Type::f16;
        problem.Tb = problem.Tb_ext = micro::Type::f16;
        problem.Tc = problem.Tc_ext = micro::Type::f32;
        problem.Ts = problem.Tc;
        problem.A.layout = micro::MatrixLayout::T;
        problem.B.layout = micro::MatrixLayout::N;
        problem.C.layout = micro::MatrixLayout::N;
        problem.A.setAlignment(micro::alignment_for_ld(static_cast<int>(s.k * problem.Ta)));
        problem.B.setAlignment(micro::alignment_for_ld(static_cast<int>(s.k * problem.Tb)));
        problem.C.setAlignment(static_cast<int32_t>(problem.Tc.size()));

        micro::SizeParams sizes;
        sizes.m = static_cast<int32_t>(s.n);
        sizes.n = static_cast<int32_t>(s.m);
        sizes.k = static_cast<int32_t>(s.k);
        sizes.batch = 1;

        micro::GEMMOptions opts;
        opts.slmPtr = true;

        micro::Package gemm;
        const micro::HostPayload host{static_cast<int>(subgroup_size), host_argument_bytes};
        try {
            // Small-K problems are store/epilogue heavy; smaller 32x32 subgroup tiles with 4x4 subgroups per WG
            // measured ~7% faster for K=320 on Xe3. Fall back to the default selection if unavailable.
            if (s.k <= 384) {
                using R = micro::StrategyRequirement;
                const std::vector<micro::StrategyRequirement> reqs = {R::UnrollM == 32, R::UnrollN == 32, R::WGM == 4, R::WGN == 4};
                try {
                    gemm = micro::select_gemm_microkernel(opts, host, hw_info, sizes, problem, reqs);
                } catch (const std::runtime_error&) {
                    gemm = micro::Package{};
                }
            }
            if (gemm.binary.empty())
                gemm = micro::select_gemm_microkernel(opts, host, hw_info, sizes, problem);
        } catch (const std::runtime_error& ex) {
            OPENVINO_THROW("[GPU] fc_geglu_micro: can't select a micro GEMM: ", ex.what());
        }

        const auto& glu = get_glu(params);
        auto jit = make_base_jit_constants(params);
        jit.make("SUBGROUP_SIZE", subgroup_size);
        jit.make("GATE_IDX", glu.gate_idx);
        jit.make("GELU_TANH", glu.glu_type == ov::op::internal::GLU::GluType::Gelu_Tanh ? 1 : 0);
        jit.make("HAS_BIAS", params.typed_desc<fully_connected>()->bias.is_valid() ? 1 : 0);
        const uint32_t slm_size = gemm.getSetting("slm_size");
        jit.make("USE_SLM", slm_size > 0 ? 1 : 0);
        // 2D block writes need Xe2+ and a surface of at least 64 bytes wide
        jit.make("USE_2D_STORE", (device_info.arch >= gpu_arch::xe2 && s.n * 2 >= 64) ? 1 : 0);

        KernelData kd;
        kd.code = std::make_shared<KernelString>();
        kd.code->language = kernel_language::OCLC_V2;
        kd.code->entry_point = get_entry_point(params);
        kd.code->undefs = "";
        kd.code->options = get_build_options(params) + " -Dcl_intel_dot_accumulate -Dcl_intel_subgroup_matrix_multiply_accumulate" +
                           " -Dcl_intel_subgroup_split_matrix_multiply_accumulate";
        kd.code->batch_compilation = false;
        kd.code->has_microkernels = true;
        kd.code->str = build_code(get_kernel_name(), jit, kd.code->entry_point);

        micro::ShimOptions shim_options;
        shim_options.subgroupSize = static_cast<int32_t>(subgroup_size);
        shim_options.useTileOps = true;
        shim_options.decorator = "geglu";
        kd.code->jit = micro::generate_shim(gemm, micro::HostLanguage::OpenCL_C, shim_options);
        if (gemm.grfMin > 128) {
            kd.code->options += " -cl-intel-256-GRF-per-thread";
        }

        using T = ArgumentDescriptor::Types;
        kd.params.arguments = {{T::INPUT, 0}, {T::INPUT, 1}, {T::OUTPUT, 0}};
        if (params.typed_desc<fully_connected>()->bias.is_valid()) {
            kd.params.arguments.push_back({T::INPUT, 2});
        }
        kd.params.arguments.push_back({T::SCALAR, 0});
        kd.params.arguments.push_back({T::SCALAR, 1});
        kd.params.arguments.push_back({T::SCALAR, 2});
        kd.params.arguments.push_back({T::SCALAR, 3});
        kd.params.local_memory_args.clear();
        if (slm_size > 0) {
            kd.params.local_memory_args.push_back(slm_size);
            kd.params.arguments.push_back({T::LOCAL_MEMORY_SIZE, 0});
        }

        kd.micro_kernels.push_back(std::make_shared<micro::MicroKernelPackage>(gemm));
        kd.update_dispatch_data_func = get_dispatch_data_func();
        kd.need_args_update = true;
        kd.need_dispatch_data_update = true;
        return kd;
    }

protected:
    [[nodiscard]] DispatchDataFunc get_dispatch_data_func() const override {
        return DispatchDataFunc{[](const RuntimeParams& params, KernelData& kd, ImplRuntimeParams* rt_params) {
            OPENVINO_ASSERT(!params.is_dynamic(), "[GPU] fc_geglu_micro requires static shapes");
            const auto s = get_shape(params);
            const auto& gemm = kd.micro_kernels[0]->p;
            const auto sg_per_wg_m = static_cast<size_t>(gemm.getSetting("sg_per_wg_m"));
            const auto sg_per_wg_n = static_cast<size_t>(gemm.getSetting("sg_per_wg_n"));
            const auto wg_tile_m = static_cast<size_t>(gemm.getSetting("wg_tile_m"));
            const auto wg_tile_n = static_cast<size_t>(gemm.getSetting("wg_tile_n"));

            auto& wgs = kd.params.workGroups;
            wgs.local = {sg_per_wg_m * subgroup_size, sg_per_wg_n, 1};
            wgs.global = {ceil_div(s.n, wg_tile_m) * wgs.local[0], ceil_div(s.m, wg_tile_n) * wgs.local[1], 1};

            // Weight tiles (gate and up rows) of a band are sized to a quarter of the cache
            const size_t tiles_m = ceil_div(s.n, wg_tile_m);
            const size_t weight_tile_bytes = 2 * wg_tile_m * s.k * 2;
            const size_t cache_bytes = params.get_device_info().max_global_cache_size;
            const size_t group_m = std::clamp<size_t>(cache_bytes / 4 / weight_tile_bytes, 1, tiles_m);

            auto& scalars = kd.params.scalars;
            scalars.clear();
            for (const auto v : {s.n, s.m, s.k, group_m}) {
                ScalarDescriptor d{ScalarDescriptor::Types::INT32};
                d.v.s32 = static_cast<int32_t>(v);
                scalars.push_back(d);
            }
        }};
    }
};

class FCGegluMicroImpl : public PrimitiveImplOCL {
public:
    DECLARE_OBJECT_TYPE_SERIALIZATION(ov::intel_gpu::ocl::FCGegluMicroImpl)

    Stage::Ptr geglu = make_stage<FCGegluMicroGenerator>();

    FCGegluMicroImpl() : PrimitiveImplOCL(FullyConnectedGegluMicro::get_type_info_static()) {}
    FCGegluMicroImpl(const program_node& node, const RuntimeParams& params) : FCGegluMicroImpl() {
        add_stage(geglu, params);
    }
    [[nodiscard]] std::unique_ptr<primitive_impl> clone() const override {
        return make_deep_copy<FCGegluMicroImpl>(this);
    }

    [[nodiscard]] kernel_arguments_data get_arguments(const primitive_inst& instance) const override {
        const auto& fc = static_cast<const fully_connected_inst&>(instance);
        kernel_arguments_data args;
        args.inputs = {instance.input_memory_ptr(0), fc.weights_memory()};
        if (instance.get_impl_params()->typed_desc<fully_connected>()->bias.is_valid()) {
            args.inputs.push_back(fc.bias_memory());
        }
        args.outputs = {instance.output_memory_ptr(0)};
        return args;
    }
};

#endif  // OV_GPU_WITH_ONEDNN_MICROKERNELS

}  // namespace

bool FullyConnectedGegluMicro::supports(const fully_connected_node& node, const swiglu& glu) {
#ifdef OV_GPU_WITH_ONEDNN_MICROKERNELS
    auto& engine = node.get_program().get_engine();
    const auto& device_info = engine.get_device_info();
    if (!device_info.supports_immad || device_info.arch < gpu_arch::xe_hpg || engine.runtime_type() != runtime_types::ocl ||
        !query_microkernels_supported(engine, node.get_program().get_config()))
        return false;
    if (glu.glu_type != ov::op::internal::GLU::GluType::Gelu && glu.glu_type != ov::op::internal::GLU::GluType::Gelu_Tanh)
        return false;

    const auto& prim = node.get_primitive();
    if (prim->compressed_weights || !prim->weights_transposed || prim->weights_layout != ov::intel_gpu::op::FcWeightsLayout::NK || prim->hadamard_block != 0)
        return false;

    const auto& in_layout = node.get_input_layout(0);
    const auto& out_layout = node.get_output_layout(false);
    if (in_layout.is_dynamic() || out_layout.is_dynamic() || in_layout.data_type != data_types::f16 || out_layout.data_type != data_types::f16 ||
        in_layout.format != format::get_default_format(in_layout.get_rank()) || in_layout.data_padding || out_layout.data_padding)
        return false;
    if (!node.weights().is_type<data>())
        return false;
    const auto& wei_layout = node.weights().get_output_layout(false);
    size_t n2 = 0;
    size_t k = 0;
    if (wei_layout.data_type != data_types::f16 || !get_nk(wei_layout, n2, k) || n2 % 2 != 0)
        return false;
    const size_t n = n2 / 2;
    // Legacy 4D layouts pad the FC input shape with trailing 1s
    const auto& in_shape = in_layout.get_partial_shape();
    size_t in_last = in_shape.size() - 1;
    while (in_last > 0 && in_shape[in_last].get_length() == 1) {
        --in_last;
    }
    if (in_shape[in_last].get_length() != static_cast<int64_t>(k))
        return false;
    const auto& out_shape = out_layout.get_partial_shape();
    int64_t out_last = static_cast<int64_t>(out_shape.size()) - 1;
    while (out_last > 0 && out_shape[out_last].get_length() == 1) {
        --out_last;
    }
    if ((glu.axis != -1 && glu.axis != out_last) || glu.glu_stride != static_cast<int64_t>(n) || glu.gate_idx > 1)
        return false;
    // 16-byte aligned weight rows and up half, whole 16-wide feature blocks.
    if (k % 16 != 0 || n % 16 != 0)
        return false;
    const size_t m = in_layout.count() / k;
    if (m * n2 > static_cast<size_t>(std::numeric_limits<int32_t>::max()))
        return false;

    if (prim->bias.is_valid()) {
        if (node.get_dependencies().size() < 3 || !node.bias().is_type<data>())
            return false;
        const auto& bias_layout = node.bias().get_output_layout(false);
        if (bias_layout.data_type != data_types::f16 || bias_layout.count() != n2 || bias_layout.data_padding)
            return false;
    }
    return true;
#else
    return false;
#endif
}

bool FullyConnectedGegluMicro::validate_impl(const program_node& node) const {
    OPENVINO_ASSERT(node.is_type<fully_connected>(), "[GPU] fc_geglu_micro expects a fully_connected node");
    const auto& fused = node.get_fused_primitives();
    if (fused.size() != 1 || !fused[0].is_type<swiglu>()) {
        return false;
    }
    const auto& out_layout = node.get_output_layout(0);
    if (out_layout.format != format::get_default_format(out_layout.get_rank())) {
        return false;
    }
    return supports(node.as<fully_connected>(), *fused[0].typed_desc<swiglu>());
}

std::unique_ptr<primitive_impl> FullyConnectedGegluMicro::create_impl(const program_node& node, const RuntimeParams& params) const {
    OPENVINO_ASSERT(node.is_type<fully_connected>(), "[GPU] fc_geglu_micro expects a fully_connected node");
#ifdef OV_GPU_WITH_ONEDNN_MICROKERNELS
    return std::make_unique<FCGegluMicroImpl>(node, params);
#else
    OPENVINO_THROW("[GPU] fc_geglu_micro requires oneDNN microkernels");
#endif
}

}  // namespace ov::intel_gpu::ocl

#ifdef OV_GPU_WITH_ONEDNN_MICROKERNELS
BIND_BINARY_BUFFER_WITH_TYPE(ov::intel_gpu::ocl::FCGegluMicroImpl)
#endif
