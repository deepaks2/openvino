// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
#include "group_normalization_fsv16.hpp"

#include "common_utils/jitter.hpp"
#include "common_utils/kernel_generator_base.hpp"
#include "intel_gpu/graph/kernel_impl_params.hpp"
#include "intel_gpu/primitives/group_normalization.hpp"
#include "intel_gpu/runtime/utils.hpp"
#include "ocl_v2/utils/fused_ops_jitter.hpp"
#include "ocl_v2/utils/jitter.hpp"
#include "primitive_inst.h"
#include "primitive_ocl_base.hpp"
#include "utils/kernel_generator.hpp"

namespace ov::intel_gpu::ocl {
namespace {

constexpr size_t fsv = 16;
// Minimal number of work groups per EU and of items per work item for the split spatial reduction.
constexpr size_t min_work_groups_per_eu = 4;
constexpr size_t min_items_per_worker = 16;

size_t get_batch_block_size(const format& fmt) {
    for (const auto& [dim, block_size] : format::block_sizes(fmt)) {
        if (dim == 0) {
            return static_cast<size_t>(block_size);
        }
    }
    return 1;
}

// Number of neighboring batches of a batch-blocked layout which are processed by one work group, so that the work group
// accesses contiguous memory. The batch is the innermost index of the second dispatch dimension.
size_t get_batch_group_size(const format& fmt, size_t feature_num, size_t batch_num, size_t max_wgs) {
    const size_t data_sets = ceil_div(feature_num, fsv) * batch_num;
    for (size_t lb = std::min(get_batch_block_size(fmt), max_wgs / fsv); lb > 1; --lb) {
        if (data_sets % lb == 0) {
            return lb;
        }
    }
    return 1;
}

// Batch-blocked layouts are used at large batches with big spatial sizes, where one work group per
// (batch, feature block) data set does not provide enough parallelism to saturate memory bandwidth.
// In that case the spatial reduction of each data set is split between several work groups.
size_t get_spatial_split_num(const layout& in_layout, const device_info& info) {
    if (in_layout.is_dynamic() || get_batch_block_size(in_layout.format) == 1) {
        return 1;
    }

    const auto dims = in_layout.get_padded_dims();
    const size_t max_wgs = static_cast<size_t>(info.max_work_group_size);
    const size_t batch_group = get_batch_group_size(in_layout.format, dims[1], dims[0], max_wgs);
    const size_t work_groups = ceil_div(dims[1], fsv) * dims[0] / batch_group;
    const size_t workers_per_work_group = max_wgs / fsv / batch_group;
    const size_t data_set_size = dims[2] * dims[3];
    const size_t min_work_groups = static_cast<size_t>(info.execution_units_count) * min_work_groups_per_eu;

    size_t split_num = 1;
    while (work_groups * split_num < min_work_groups && data_set_size / (split_num * 2 * workers_per_work_group) >= min_items_per_worker) {
        split_num *= 2;
    }
    return split_num;
}

ov::element::Type get_activation_type(const RuntimeParams& params) {
    if (params.get_input_layout(0).data_type == ov::element::f16) {
        return ov::element::f16;
    }
    return ov::element::f32;
}

ov::element::Type get_accumulator_type(const RuntimeParams& params) {
    auto in_dt = params.get_input_layout(0).data_type;
    switch (in_dt) {
    case ov::element::u8:
    case ov::element::i8:
        return ov::element::i32;
    default:
        return ov::element::f32;
    }
}

bool allow_fused_kernel(const program_node& node) {
    const auto& in0_layout = node.get_input_layout(0);
    const auto& out_layout = node.get_output_layout(0);

    if (in0_layout.data_padding != padding() || out_layout.data_padding != padding()) {
        return false;
    }

    // The fused kernel writes the output with the same memory strides as it reads the input.
    if (in0_layout.format != out_layout.format) {
        return false;
    }

    if (get_spatial_split_num(in0_layout, node.get_program().get_engine().get_device_info()) > 1) {
        return false;
    }

    auto feature_dim = extract_dim(ChannelName::FEATURE, in0_layout);
    if (feature_dim.is_dynamic() || feature_dim.get_length() % fsv != 0) {
        return false;
    }

    int64_t num_groups = node.as<group_normalization>().get_primitive()->num_groups;
    int64_t group_size = feature_dim.get_length() / num_groups;
    return fsv % group_size == 0;
}

class GroupNormalizationGeneratorBase : public KernelGenerator {
public:
    explicit GroupNormalizationGeneratorBase(std::string_view name, std::string_view suffix) : KernelGenerator(name, suffix) {}
    [[nodiscard]] JitConstants get_jit_constants(const RuntimeParams& params) const override {
        auto get_max_simd_size = [](const RuntimeParams& params) {
            size_t max_simd_size = fsv;
            for (const auto& simd_size : params.get_device_info().supported_simd_sizes) {
                max_simd_size = std::max(max_simd_size, simd_size);
            }
            return max_simd_size;
        };

        auto jit = KernelGenerator::get_jit_constants(params);
        auto desc = params.typed_desc<group_normalization>();
        jit.make("EPSILON", static_cast<float>(desc->epsilon));
        jit.make("NUM_GROUPS", desc->num_groups);
        jit.make("SIMD", get_max_simd_size(params));
        jit.make("FSV", fsv);
        jit.make("INPUT0_BATCH_BLOCK", get_batch_block_size(params.get_input_layout(0).format));
        jit.make("OUTPUT_BATCH_BLOCK", get_batch_block_size(params.get_output_layout(0).format));
        const auto& in_l = params.get_input_layout(0);
        jit.make("SPATIAL_SPLIT_NUM", get_spatial_split_num(in_l, params.get_device_info()));
        if (!in_l.is_dynamic()) {
            // Distance between the partial results of neighboring spatial splits in the internal buffers.
            jit.make("SPLIT_STRIDE", extract_channel(ChannelName::BATCH, in_l) * extract_channel(ChannelName::FEATURE, in_l));
        } else {
            jit.make("SPLIT_STRIDE", 0);
        }

        if (params.is_dynamic()) {
            jit.make("GWS0", "get_global_size(0)");
            jit.make("LWS0", "get_local_size(0)");
            jit.make("SLM_SIZE", params.get_device_info().max_work_group_size);
        } else {
            KernelData kd;
            get_dispatch_data_func()(params, kd);
            const auto& wgs = kd.params.workGroups;

            jit.make("GWS0", wgs.global[0]);
            jit.make("LWS0", wgs.local[0]);
            jit.make("LWS1", wgs.local[1]);
            jit.make("SLM_SIZE", wgs.local[0]);
        }

        auto activation_type = get_activation_type(params);
        jit.add(make_type_jit_constants("ACTIVATION", activation_type));
        jit.add(make_type_jit_constants("ACCUMULATOR", get_accumulator_type(params)));

        return jit;
    }
};

class GroupNormalizationGeneratorFused : public GroupNormalizationGeneratorBase {
public:
    GroupNormalizationGeneratorFused() : GroupNormalizationGeneratorBase("group_normalization_fsv16", "group_norm_fused") {}

protected:
    [[nodiscard]] JitConstants get_jit_constants(const RuntimeParams& params) const override {
        auto jit = GroupNormalizationGeneratorBase::get_jit_constants(params);
        jit.make("GROUP_NORM_KERNEL_FUSED", 1);

        if (params.has_fused_primitives()) {
            const auto& out_l = params.get_output_layout(0);
            FusedOpsConfiguration conf = {"", std::vector<std::string>{"(b)", "(f)", "(y)", "(x)"}, "normalized", out_l.data_type};
            jit.add(make_fused_ops_jit_constants(params, {conf}));
        }

        return jit;
    }

    [[nodiscard]] Arguments get_arguments_desc(const RuntimeParams& params) const override {
        Arguments args;

        if (params.is_dynamic()) {
            args.push_back({ArgumentDescriptor::Types::SHAPE_INFO, 0});
        }

        args.push_back({ArgumentDescriptor::Types::INPUT, 0});
        args.push_back({ArgumentDescriptor::Types::INPUT, 1});
        args.push_back({ArgumentDescriptor::Types::INPUT, 2});
        add_fused_ops_arguments(args, params);
        args.push_back({ArgumentDescriptor::Types::OUTPUT, 0});

        return args;
    }

    [[nodiscard]] DispatchDataFunc get_dispatch_data_func() const override {
        return DispatchDataFunc{[](const RuntimeParams& params, KernelData& kd, ImplRuntimeParams* rt_params) {
            assert(!params.is_dynamic());
            auto& wgs = kd.params.workGroups;

            auto padded_dims = params.input_layouts[0].get_padded_dims();
            auto x = padded_dims[3];
            auto y = padded_dims[2];
            auto f = padded_dims[1];
            auto b = padded_dims[0];

            wgs.global[0] = x * y;
            wgs.global[1] = ceil_div(f, fsv) * b;
            wgs.global[2] = 1;

            wgs.local[0] = x * y;
            wgs.local[1] = 1;
            wgs.local[2] = 1;

            auto max_wgs = params.get_device_info().max_work_group_size;

            size_t divisor = 2;
            while (wgs.local[0] > (max_wgs / fsv)) {
                if (wgs.global[0] % divisor == 0) {
                    wgs.local[0] = wgs.global[0] / divisor;
                }
                divisor += 1;
            }
            wgs.local[0] *= fsv;
            wgs.global[0] = wgs.local[0];
        }};
    }
};

class GroupNormalizationGeneratorCalcSQRMean : public GroupNormalizationGeneratorBase {
public:
    GroupNormalizationGeneratorCalcSQRMean() : GroupNormalizationGeneratorBase("group_normalization_fsv16", "calc_sqr_mean") {}

protected:
    [[nodiscard]] JitConstants get_jit_constants(const RuntimeParams& params) const override {
        auto jit = GroupNormalizationGeneratorBase::get_jit_constants(params);
        jit.make("GROUP_NORM_KERNEL_FEATURE_MEAN_SQR_MEAN", 1);
        return jit;
    }

    [[nodiscard]] Arguments get_arguments_desc(const RuntimeParams& params) const override {
        Arguments args;

        if (params.is_dynamic()) {
            args.push_back({ArgumentDescriptor::Types::SHAPE_INFO, 0});
        }

        args.push_back({ArgumentDescriptor::Types::INPUT, 0});
        args.push_back({ArgumentDescriptor::Types::INTERNAL_BUFFER, 0});
        args.push_back({ArgumentDescriptor::Types::INTERNAL_BUFFER, 1});

        return args;
    }

    [[nodiscard]] DispatchDataFunc get_dispatch_data_func() const override {
        return DispatchDataFunc{[](const RuntimeParams& params, KernelData& kd, ImplRuntimeParams* rt_params) {
            assert(!params.is_dynamic());
            auto& wgs = kd.params.workGroups;

            auto padded_dims = params.input_layouts[0].get_padded_dims();
            auto x = padded_dims[3];
            auto y = padded_dims[2];
            auto f = padded_dims[1];
            auto b = padded_dims[0];

            wgs.global[0] = x * y;
            wgs.global[1] = ceil_div(f, fsv) * b;
            wgs.global[2] = 1;

            wgs.local[0] = x * y;
            wgs.local[1] = 1;
            wgs.local[2] = 1;

            auto max_wgs = params.get_device_info().max_work_group_size;

            size_t divisor = 2;
            while (wgs.local[0] > (max_wgs / fsv)) {
                if (wgs.global[0] % divisor == 0) {
                    wgs.local[0] = wgs.global[0] / divisor;
                }
                divisor += 1;
            }
            wgs.local[0] *= fsv;
            wgs.global[0] = wgs.local[0];

            const auto& in_l = params.get_input_layout(0);
            if (get_batch_block_size(in_l.format) > 1) {
                wgs.local[1] = get_batch_group_size(in_l.format, f, b, max_wgs);
                wgs.local[0] = max_wgs / fsv / wgs.local[1] * fsv;
                wgs.global[0] = wgs.local[0] * get_spatial_split_num(in_l, params.get_device_info());
            }
        }};
    }
};

class GroupNormalizationGeneratorCalcMeanVariance : public GroupNormalizationGeneratorBase {
public:
    GroupNormalizationGeneratorCalcMeanVariance() : GroupNormalizationGeneratorBase("group_normalization_fsv16", "calc_mean_variance") {}

protected:
    [[nodiscard]] JitConstants get_jit_constants(const RuntimeParams& params) const override {
        auto jit = GroupNormalizationGeneratorBase::get_jit_constants(params);
        jit.make("GROUP_NORM_KERNEL_GROUP_MEAN_VARIANCE", 1);
        return jit;
    }

    [[nodiscard]] Arguments get_arguments_desc(const RuntimeParams& params) const override {
        Arguments args;
        args.push_back({ArgumentDescriptor::Types::INTERNAL_BUFFER, 0});
        args.push_back({ArgumentDescriptor::Types::INTERNAL_BUFFER, 1});
        return args;
    }

    [[nodiscard]] DispatchDataFunc get_dispatch_data_func() const override {
        return DispatchDataFunc{[](const RuntimeParams& params, KernelData& kd, ImplRuntimeParams* rt_params) {
            assert(!params.is_dynamic());
            auto& wgs = kd.params.workGroups;
            const auto& ol = params.output_layouts[0];
            auto desc = params.typed_desc<group_normalization>();
            auto num_groups = static_cast<size_t>(desc->num_groups);
            auto f = extract_channel(ChannelName::FEATURE, ol);
            auto b = extract_channel(ChannelName::BATCH, ol);

            wgs.global[0] = f;
            wgs.global[1] = b;
            wgs.global[2] = 1;

            wgs.local[0] = f / num_groups;
            wgs.local[1] = 1;
            wgs.local[2] = 1;

            auto max_wgs = params.get_device_info().max_work_group_size;

            size_t divisor = 2;
            while (wgs.local[0] > max_wgs) {
                if ((f / num_groups) % divisor == 0) {
                    wgs.local[0] = (f / num_groups) / divisor;
                }
                divisor += 1;
            }
        }};
    }
};

class GroupNormalizationGeneratorFinalKernel : public GroupNormalizationGeneratorBase {
public:
    GroupNormalizationGeneratorFinalKernel() : GroupNormalizationGeneratorBase("group_normalization_fsv16", "final") {}

protected:
    [[nodiscard]] JitConstants get_jit_constants(const RuntimeParams& params) const override {
        auto jit = GroupNormalizationGeneratorBase::get_jit_constants(params);
        jit.make("GROUP_NORM_KERNEL_FINAL", 1);

        if (params.has_fused_primitives()) {
            const auto& out_l = params.get_output_layout(0);
            FusedOpsConfiguration conf = {"", std::vector<std::string>{"(b)", "(f)", "(y)", "(x)"}, "normalized", out_l.data_type};
            jit.add(make_fused_ops_jit_constants(params, {conf}));
        }

        return jit;
    }

    [[nodiscard]] Arguments get_arguments_desc(const RuntimeParams& params) const override {
        Arguments args;

        if (params.is_dynamic()) {
            args.push_back({ArgumentDescriptor::Types::SHAPE_INFO, 0});
        }

        args.push_back({ArgumentDescriptor::Types::INPUT, 0});
        args.push_back({ArgumentDescriptor::Types::INPUT, 1});
        args.push_back({ArgumentDescriptor::Types::INPUT, 2});
        args.push_back({ArgumentDescriptor::Types::OUTPUT, 0});
        add_fused_ops_arguments(args, params);
        args.push_back({ArgumentDescriptor::Types::INTERNAL_BUFFER, 0});
        args.push_back({ArgumentDescriptor::Types::INTERNAL_BUFFER, 1});

        return args;
    }

    [[nodiscard]] DispatchDataFunc get_dispatch_data_func() const override {
        return DispatchDataFunc{[](const RuntimeParams& params, KernelData& kd, ImplRuntimeParams* rt_params) {
            assert(!params.is_dynamic());
            auto& wgs = kd.params.workGroups;
            const auto& ol = params.output_layouts[0];
            auto desc = params.typed_desc<group_normalization>();

            auto x = extract_channel(ChannelName::X, ol);
            auto y = extract_channel(ChannelName::Y, ol);
            auto f = extract_channel(ChannelName::FEATURE, ol);
            auto b = extract_channel(ChannelName::BATCH, ol);

            auto max_wgs = params.get_program().get_engine().get_device_info().max_work_group_size;

            wgs.global[0] = x * y;
            wgs.global[1] = ceil_div(f, fsv) * b;
            wgs.global[2] = 1;

            wgs.local[0] = x * y;
            wgs.local[1] = ceil_div(f, fsv) * b;
            wgs.local[2] = 1;

            // For batch-blocked layouts the batch is the innermost index of global[1], so grouping the batches of one
            // block in a work group makes it access contiguous memory.
            size_t max_local0 = max_wgs / fsv;
            if (get_batch_block_size(ol.format) > 1) {
                wgs.local[1] = get_batch_group_size(ol.format, f, b, max_wgs);
                max_local0 /= wgs.local[1];
            }

            size_t divisor = 2;
            while (wgs.local[0] > max_local0) {
                if (wgs.global[0] % divisor == 0) {
                    wgs.local[0] = wgs.global[0] / divisor;
                }
                divisor += 1;
            }

            wgs.local[0] *= fsv;
            wgs.global[0] *= fsv;

            divisor = 2;
            while ((wgs.local[0] * wgs.local[1]) > max_wgs) {
                if (wgs.global[1] % divisor == 0) {
                    wgs.local[1] = wgs.global[1] / divisor;
                }
                divisor += 1;
            }
        }};
    }
};

class GroupNormalizationFsv16OptImpl : public PrimitiveImplOCL {
public:
    DECLARE_OBJECT_TYPE_SERIALIZATION(ov::intel_gpu::ocl::GroupNormalizationFsv16OptImpl)

    Stage::Ptr fused_calc = make_stage<GroupNormalizationGeneratorFused>();
    Stage::Ptr calc_sqr_mean = make_stage<GroupNormalizationGeneratorCalcSQRMean>();
    Stage::Ptr calc_mean_variance = make_stage<GroupNormalizationGeneratorCalcMeanVariance>();
    Stage::Ptr final_normalize = make_stage<GroupNormalizationGeneratorFinalKernel>();

    GroupNormalizationFsv16OptImpl() : PrimitiveImplOCL(GroupNormalizationFsv16Opt::get_type_info_static()) {}
    GroupNormalizationFsv16OptImpl(const program_node& node, const RuntimeParams& params) : GroupNormalizationFsv16OptImpl() {
        if (allow_fused_kernel(node)) {
            add_stage(fused_calc, params);
        } else {
            add_stage(calc_sqr_mean, params);
            add_stage(calc_mean_variance, params);
            add_stage(final_normalize, params);
        }
    }

    std::unique_ptr<primitive_impl> clone() const override {
        return make_deep_copy<GroupNormalizationFsv16OptImpl>(this);
    }

    std::vector<BufferDescriptor> get_internal_buffer_descs(const RuntimeParams& params) const override {
        // Use get_max_shape() for upper bounded dynamic shape. This is not called for non upper bounded dynamic shape.
        const auto& shape = params.output_layouts[0].get_partial_shape().get_max_shape();
        const auto split_num = get_spatial_split_num(params.get_input_layout(0), params.get_device_info());
        auto buf = BufferDescriptor{shape[0] * align_to(shape[1], fsv) * split_num, ov::element::f32};
        return {buf, buf};
    }
};

}  // namespace

std::unique_ptr<primitive_impl> GroupNormalizationFsv16Opt::create_impl(const program_node& node, const RuntimeParams& params) const {
    assert(node.is_type<group_normalization>());
    return std::make_unique<GroupNormalizationFsv16OptImpl>(node, params);
}

}  // namespace ov::intel_gpu::ocl

BIND_BINARY_BUFFER_WITH_TYPE(ov::intel_gpu::ocl::GroupNormalizationFsv16OptImpl)
