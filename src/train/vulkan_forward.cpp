#include "vulkan_forward.hpp"
#include "parallel.hpp"

#include <algorithm>
#include <cmath>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <functional>
#include <future>
#include <limits>
#include <thread>
#include <utility>
#include <vector>

namespace instantgs {
namespace {

struct GpuGaussianProjection {
    float mean_conic_a_b[4];
    float conic_c_depth_radius_opacity[4];
    float color_visible[4];
    float opacity_factor[4];
};

struct CameraPushConstants {
    float world_to_view[16];
    float intrinsics[4];
    float viewport[4];
    std::uint32_t gaussian_count;
};

struct CompositePushConstants {
    std::uint32_t width;
    std::uint32_t height;
    std::uint32_t gaussian_count;
    std::uint32_t tile_cols;
    std::uint32_t tile_rows;
    std::uint32_t index_offset;
    std::uint32_t bucket_shift;
    float background_r;
    float background_g;
    float background_b;
};

struct BinningPushConstants {
    std::uint32_t gaussian_count;
    std::uint32_t tile_cols;
    std::uint32_t tile_rows;
    std::uint32_t width, height, emit;
    float compact_box_mult;
};

struct BackwardPushConstants {
    std::uint32_t width;
    std::uint32_t height;
    std::uint32_t gaussian_count;
    std::uint32_t tile_cols;
    std::uint32_t tile_rows;
    std::uint32_t tile_words_offset;
    std::uint32_t image_offset;
    std::uint32_t bucket_shift;
    std::uint32_t use_retained_state;
    std::uint32_t work_offset;
    float background_r;
    float background_g;
    float background_b;
    std::uint32_t live_offsets, bucket_count, gather;
};

using Buffer = ComputeBuffer;

bool fail(std::string &error, std::string message) {
    error = std::move(message);
    return false;
}

std::string result_message(const char *operation, VkResult result) {
    return std::string(operation) + " failed with Vulkan code " + std::to_string(result);
}

#include "embedded.hpp"

void destroy_buffer(VulkanContext &context, Buffer &buffer) noexcept;

bool create_buffer(VulkanContext &context, VkDeviceSize size, VkBufferUsageFlags usage,
                   VkMemoryPropertyFlags properties, Buffer &out, std::string &error) {
    const VkDevice device = context.device();
    if (out.capacity >= size && out.usage == usage && out.properties == properties) {
        out.size = size;
        return true;
    }
    destroy_buffer(context, out);
    VkBufferCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    info.size = size;
    info.usage = usage;
    info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VkResult result = vkCreateBuffer(device, &info, nullptr, &out.handle);
    if (result != VK_SUCCESS) {
        out.handle = VK_NULL_HANDLE;
        return fail(error, result_message("vkCreateBuffer", result));
    }
    out.size = size;

    VkMemoryRequirements requirements{};
    vkGetBufferMemoryRequirements(device, out.handle, &requirements);
    VkPhysicalDeviceMemoryProperties memory_properties{};
    vkGetPhysicalDeviceMemoryProperties(context.physical_device(), &memory_properties);
    std::uint32_t memory_type = UINT32_MAX;
    for (std::uint32_t i = 0; i < memory_properties.memoryTypeCount; ++i) {
        if ((requirements.memoryTypeBits & (1u << i)) &&
            (memory_properties.memoryTypes[i].propertyFlags & properties) == properties) {
            memory_type = i;
            break;
        }
    }
    if (memory_type == UINT32_MAX) return fail(error, "no compatible Vulkan buffer memory type");

    VkMemoryAllocateInfo allocation{};
    allocation.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    allocation.allocationSize = requirements.size;
    allocation.memoryTypeIndex = memory_type;
    result = vkAllocateMemory(device, &allocation, nullptr, &out.memory);
    if (result != VK_SUCCESS) {
        out.memory = VK_NULL_HANDLE;
        destroy_buffer(context, out);
        return fail(error, result_message("vkAllocateMemory", result));
    }
    result = vkBindBufferMemory(device, out.handle, out.memory, 0);
    if (result != VK_SUCCESS) return fail(error, result_message("vkBindBufferMemory", result));
    out.allocation_bytes = requirements.size;
    out.local = (memory_properties.memoryTypes[memory_type].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0;
    context.allocated_bytes += out.allocation_bytes;
    if (out.local) context.local_bytes += out.allocation_bytes;
    out.capacity = size;
    out.usage = usage;
    out.properties = properties;
    return true;
}

void destroy_buffer(VulkanContext &context, Buffer &buffer) noexcept {
    const auto device = context.device();
    context.allocated_bytes -= buffer.allocation_bytes;
    if (buffer.local) context.local_bytes -= buffer.allocation_bytes;
    if (buffer.handle != VK_NULL_HANDLE) vkDestroyBuffer(device, buffer.handle, nullptr);
    if (buffer.memory != VK_NULL_HANDLE) vkFreeMemory(device, buffer.memory, nullptr);
    buffer = {};
}

bool transfer_buffer(VkDevice device, const Buffer &buffer, void *data, VkDeviceSize size,
                     bool upload, std::string &error) {
    if (size > buffer.size) return fail(error, "Vulkan buffer transfer exceeds allocation");
    void *mapped = nullptr;
    const VkResult result = vkMapMemory(device, buffer.memory, 0, size, 0, &mapped);
    if (result != VK_SUCCESS) return fail(error, result_message("vkMapMemory", result));
    if (upload)
        std::memcpy(mapped, data, static_cast<std::size_t>(size));
    else
        std::memcpy(data, mapped, static_cast<std::size_t>(size));
    vkUnmapMemory(device, buffer.memory);
    return true;
}

bool create_pipeline(VulkanComputePipeline &pipeline, const std::string &shader_path,
                     std::uint32_t push_size, std::string &error) {
    const auto code = embedded_shader(shader_path);
    if (!code.data) return fail(error, "unknown embedded shader: " + shader_path);
    VulkanContext &context = *pipeline.context;
    const VkDevice device = context.device();
    pipeline.push_constant_size = push_size;

    VkShaderModuleCreateInfo shader_info{};
    shader_info.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    shader_info.codeSize = code.bytes;
    shader_info.pCode = code.data;
    VkResult result = vkCreateShaderModule(device, &shader_info, nullptr, &pipeline.shader);
    if (result != VK_SUCCESS) return fail(error, result_message("vkCreateShaderModule", result));

    const std::uint32_t binding_count =
        (shader_path == "adam.comp.spv" || shader_path == "adam_subgroup.comp.spv") ? 3u :
        shader_path.find("forward_composite_backward.comp.spv") != std::string::npos ? 4u :
        shader_path.find("forward_composite.comp.spv") != std::string::npos ? 4u : 2u;
    pipeline.descriptor_binding_count = binding_count;
    VkDescriptorSetLayoutBinding bindings[4]{};
    for (std::uint32_t i = 0; i < binding_count; ++i) {
        bindings[i].binding = i;
        bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[i].descriptorCount = 1;
        bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo set_info{};
    set_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    set_info.bindingCount = binding_count;
    set_info.pBindings = bindings;
    result = vkCreateDescriptorSetLayout(device, &set_info, nullptr, &pipeline.set_layout);
    if (result != VK_SUCCESS)
        return fail(error, result_message("vkCreateDescriptorSetLayout", result));

    VkPushConstantRange push{};
    push.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    push.offset = 0;
    push.size = push_size;
    VkPipelineLayoutCreateInfo layout_info{};
    layout_info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    layout_info.setLayoutCount = 1;
    layout_info.pSetLayouts = &pipeline.set_layout;
    layout_info.pushConstantRangeCount = 1;
    layout_info.pPushConstantRanges = &push;
    result = vkCreatePipelineLayout(device, &layout_info, nullptr, &pipeline.layout);
    if (result != VK_SUCCESS) return fail(error, result_message("vkCreatePipelineLayout", result));

    VkPipelineShaderStageCreateInfo stage{};
    stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    stage.module = pipeline.shader;
    stage.pName = "main";
    VkComputePipelineCreateInfo pipeline_info{};
    pipeline_info.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    pipeline_info.stage = stage;
    pipeline_info.layout = pipeline.layout;
    result = vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &pipeline_info, nullptr,
                                      &pipeline.pipeline);
    if (result != VK_SUCCESS) return fail(error, result_message("vkCreateComputePipelines", result));

    VkDescriptorPoolSize pool_size{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, binding_count};
    VkDescriptorPoolCreateInfo pool_info{};
    pool_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    pool_info.maxSets = 1;
    pool_info.poolSizeCount = 1;
    pool_info.pPoolSizes = &pool_size;
    result = vkCreateDescriptorPool(device, &pool_info, nullptr, &pipeline.descriptor_pool);
    if (result != VK_SUCCESS) return fail(error, result_message("vkCreateDescriptorPool", result));
    return true;
}

bool allocate_descriptor(VulkanComputePipeline &pipeline, const Buffer &input, const Buffer &output,
                         VkDescriptorSet &set, std::string &error, const Buffer *extra = nullptr,
                         const Buffer *extra2 = nullptr, const Buffer *extra3 = nullptr) {
    const VkDevice device = pipeline.context->device();
    VkResult reset_result = vkResetDescriptorPool(device, pipeline.descriptor_pool, 0);
    if (reset_result != VK_SUCCESS)
        return fail(error, result_message("vkResetDescriptorPool", reset_result));
    VkDescriptorSetAllocateInfo allocation{};
    allocation.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    allocation.descriptorPool = pipeline.descriptor_pool;
    allocation.descriptorSetCount = 1;
    allocation.pSetLayouts = &pipeline.set_layout;
    VkResult result = vkAllocateDescriptorSets(pipeline.context->device(), &allocation, &set);
    if (result != VK_SUCCESS) return fail(error, result_message("vkAllocateDescriptorSets", result));
    const Buffer *extras[3] = {extra, extra2, extra3};
    VkDescriptorBufferInfo buffers[4] = {{input.handle, 0, input.size},
                                         {output.handle, 0, output.size}};
    const std::uint32_t binding_count = 2u + (extra ? 1u : 0u) +
        (extra2 ? 1u : 0u) + (extra3 ? 1u : 0u);
    if (binding_count != pipeline.descriptor_binding_count) {
        error = "Vulkan descriptor binding count does not match the shader";
        return false;
    }
    for (std::uint32_t i = 2; i < binding_count; ++i) {
        const Buffer *buffer = extras[i - 2];
        buffers[i] = {buffer->handle, 0, buffer->size};
    }
    VkWriteDescriptorSet writes[4]{};
    for (std::uint32_t i = 0; i < binding_count; ++i) {
        writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet = set;
        writes[i].dstBinding = i;
        writes[i].descriptorCount = 1;
        writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[i].pBufferInfo = &buffers[i];
    }
    vkUpdateDescriptorSets(pipeline.context->device(), binding_count, writes, 0, nullptr);
    return true;
}

struct Dispatch {
    VulkanComputePipeline &pipeline;
    VkDescriptorSet set;
    const void *push;
    std::uint32_t x, y;
};

struct ResidentCopy {
    const Buffer &staging, &state;
    VkDeviceSize read_offset, write_offset;
    bool seed, compact;
};

// Each distinct pipeline owns one descriptor set. Repeat a pipeline only with the same set.
bool submit_compute(std::initializer_list<Dispatch> passes, std::string &error,
                    const Buffer *clear = nullptr, const ResidentCopy *copy = nullptr,
                    const std::function<bool()> &while_pending = {}) {
    VulkanContext &context = *passes.begin()->pipeline.context;
    const VkDevice device = context.device();
    auto &owner = passes.begin()->pipeline;
    auto &command_pool = owner.command_pool;
    auto &command = owner.command;
    VkResult result;
    if (command_pool) {
        result = vkResetCommandPool(device, command_pool, 0);
        if (result != VK_SUCCESS) return fail(error, result_message("vkResetCommandPool", result));
    } else {
        VkCommandPoolCreateInfo pool_info{};
        pool_info.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        pool_info.queueFamilyIndex = context.compute_queue_family();
        result = vkCreateCommandPool(device, &pool_info, nullptr, &command_pool);
        if (result != VK_SUCCESS) {
            command_pool = VK_NULL_HANDLE;
            return fail(error, result_message("vkCreateCommandPool", result));
        }

        VkCommandBufferAllocateInfo allocation{};
        allocation.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        allocation.commandPool = command_pool;
        allocation.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        allocation.commandBufferCount = 1;
        result = vkAllocateCommandBuffers(device, &allocation, &command);
        if (result != VK_SUCCESS) {
            vkDestroyCommandPool(device, command_pool, nullptr);
            command_pool = VK_NULL_HANDLE;
            return fail(error, result_message("vkAllocateCommandBuffers", result));
        }
    }

    VkCommandBufferBeginInfo begin{};
    begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    result = vkBeginCommandBuffer(command, &begin);
    if (result == VK_SUCCESS) {
        auto barrier = [&](VkPipelineStageFlags src, VkAccessFlags writes,
                           VkPipelineStageFlags dst, VkAccessFlags reads) {
            VkMemoryBarrier memory{};
            memory.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
            memory.srcAccessMask = writes;
            memory.dstAccessMask = reads;
            vkCmdPipelineBarrier(command, src, dst, 0, 1, &memory, 0, nullptr, 0, nullptr);
        };
        constexpr auto compute = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
        constexpr auto shader_access = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        if (copy && copy->seed) {
            VkBufferCopy region{0, copy->read_offset, copy->staging.size};
            vkCmdCopyBuffer(command, copy->staging.handle, copy->state.handle, 1, &region);
            barrier(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, compute, shader_access);
        }
        if (clear) vkCmdFillBuffer(command, clear->handle, 0, clear->size, 0);
        for (const auto &pass : passes) {
            if (&pass != passes.begin())
                barrier(compute, VK_ACCESS_SHADER_WRITE_BIT, compute, shader_access);
            // Clear retained states concurrently with binning and sorting.
            if (clear && &pass == passes.end() - 1)
                barrier(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, compute, shader_access);
            const auto &pipeline = pass.pipeline;
            vkCmdBindPipeline(command, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline.pipeline);
            vkCmdBindDescriptorSets(command, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline.layout, 0, 1,
                                    &pass.set, 0, nullptr);
            vkCmdPushConstants(command, pipeline.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                               pipeline.push_constant_size, pass.push);
            vkCmdDispatch(command, pass.x, pass.y, 1);
        }
        if (clear) {
            // Forward bucket checkpoints may be consumed directly by a later backward submission.
            barrier(compute | VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                    compute, VK_ACCESS_SHADER_READ_BIT);
        }
        if (copy) {
            barrier(compute, VK_ACCESS_SHADER_WRITE_BIT, compute | VK_PIPELINE_STAGE_TRANSFER_BIT,
                    VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT);
            if (!copy->compact) {
                VkBufferCopy region{copy->write_offset, 0, copy->staging.size};
                vkCmdCopyBuffer(command, copy->state.handle, copy->staging.handle, 1, &region);
            }
        }
        barrier(compute | VK_PIPELINE_STAGE_TRANSFER_BIT,
                VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
        result = vkEndCommandBuffer(command);
    }
    if (result == VK_SUCCESS) {
        VkSubmitInfo submit{};
        submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        submit.commandBufferCount = 1;
        submit.pCommandBuffers = &command;
        if (!owner.fence) {
            VkFenceCreateInfo info{};
            info.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
            result = vkCreateFence(device, &info, nullptr, &owner.fence);
            if (result != VK_SUCCESS) {
                owner.fence = VK_NULL_HANDLE;
                return fail(error, result_message("vkCreateFence", result));
            }
        } else {
            result = vkResetFences(device, 1, &owner.fence);
            if (result != VK_SUCCESS) return fail(error, result_message("vkResetFences", result));
        }
        const auto start = std::chrono::steady_clock::now();
        result = vkQueueSubmit(context.compute_queue(), 1, &submit, owner.fence);
        if (result == VK_SUCCESS) {
            const auto submitted = std::chrono::steady_clock::now();
            // All submitted resources must outlive the fence, even if host work fails.
            bool ok = true;
            try {
                if (while_pending) ok = while_pending();
            } catch (...) {
                vkWaitForFences(device, 1, &owner.fence, VK_TRUE, UINT64_MAX);
                throw;
            }
            const auto waiting = std::chrono::steady_clock::now();
            result = vkWaitForFences(device, 1, &owner.fence, VK_TRUE, UINT64_MAX);
            context.submit_ms += std::chrono::duration<double, std::milli>(
                (submitted - start) + (std::chrono::steady_clock::now() - waiting)).count();
            if (!ok) return false;
        }
    }
    if (result != VK_SUCCESS) return fail(error, result_message("Vulkan compute submission", result));
    return true;
}

std::uint32_t packed_depth_key(float depth, float depth_scale, int depth_bits) {
    const std::uint64_t max_key = (std::uint64_t(1) << depth_bits) - 1u;
    if (!std::isfinite(depth)) return 0u;
    const double q = static_cast<double>(depth) /
                     (static_cast<double>(depth) + static_cast<double>(depth_scale));
    if (!(q > 0.0)) return 0u;
    const double scaled = q * static_cast<double>(std::uint64_t(1) << depth_bits);
    return scaled >= static_cast<double>(max_key) ? static_cast<std::uint32_t>(max_key)
                                                 : static_cast<std::uint32_t>(scaled);
}

void pack_sorted_inputs(const gaussian_cloud &cloud, const camera &cam, int sh_degree,
                        float depth_scale, std::vector<GpuGaussianInput> &inputs,
                        std::vector<std::size_t> &order) {
    const std::size_t count = cloud.items.size();
    inputs.resize(count);
    order.resize(count);
    const vec3 forward = v3normalize(v3sub(cam.target, cam.eye));
    const std::uint64_t tiles = static_cast<std::uint64_t>((cam.width + 15) / 16) *
                                static_cast<std::uint64_t>((cam.height + 7) / 8);
    int packed_begin_bit = 0;
    for (std::uint64_t remaining = tiles; remaining; remaining >>= 1) ++packed_begin_bit;
    const int depth_bits = 32 - packed_begin_bit;
    const bool pack_keys = count <= static_cast<std::size_t>(UINT32_MAX);
    // Descending (depth key, source index) is one descending 64-bit key.
    std::vector<std::uint64_t> keys(pack_keys ? count : 0);
    std::vector<std::uint32_t> depth_keys(pack_keys ? 0 : count, 0u);
    parallel_ranges(count, [&](std::size_t begin, std::size_t end) {
        for (std::size_t i = begin; i < end; ++i) {
            const gaussian &g = cloud.items[i];
            GpuGaussianInput &dst = inputs[i];
            dst.position_opacity[0] = g.position.x;
            dst.position_opacity[1] = g.position.y;
            dst.position_opacity[2] = g.position.z;
            dst.position_opacity[3] = i < cloud.raw_opacity.size() ? cloud.raw_opacity[i] : logit_f(g.opacity);
            const std::array<float, 3> dc = i < cloud.raw_dc.size() ? cloud.raw_dc[i] :
                std::array<float, 3>{{(g.color.x - 0.5f) / 0.2820947918f,
                                     (g.color.y - 0.5f) / 0.2820947918f,
                                     (g.color.z - 0.5f) / 0.2820947918f}};
            vec3 activated = v3(g.color.x, g.color.y, g.color.z);
            if (i < cloud.raw_dc.size()) {
                activated = v3(0.5f + 0.2820947918f * dc[0], 0.5f + 0.2820947918f * dc[1],
                               0.5f + 0.2820947918f * dc[2]);
            }
            if (sh_degree > 0)
                activated = gaussian_sh_color(cloud, i, cam.eye, sh_degree);
            dst.color_override[0] = activated.x;
            dst.color_override[1] = activated.y;
            dst.color_override[2] = activated.z;
            dst.color_override[3] = sh_degree > 0 ? 1.0f : 0.0f;
            dst.dc_scale_x[0] = dc[0]; dst.dc_scale_x[1] = dc[1]; dst.dc_scale_x[2] = dc[2];
            const std::array<float, 3> scale = i < cloud.raw_scale.size() ? cloud.raw_scale[i] :
                std::array<float, 3>{{std::log(std::max(g.scale.x, 1e-30f)),
                                     std::log(std::max(g.scale.y, 1e-30f)),
                                     std::log(std::max(g.scale.z, 1e-30f))}};
            dst.dc_scale_x[3] = scale[0];
            dst.scale_yz[0] = scale[1]; dst.scale_yz[1] = scale[2];
            const std::array<float, 4> rotation = i < cloud.raw_rotation.size() ? cloud.raw_rotation[i] :
                std::array<float, 4>{{g.rotation.w, g.rotation.x, g.rotation.y, g.rotation.z}};
            for (int k = 0; k < 4; ++k) dst.rotation_wxyz[k] = rotation[k];
            const float depth = v3dot(v3sub(g.position, cam.eye), forward);
            const std::uint32_t depth_key = depth_bits > 0 && depth_bits < 32
                ? packed_depth_key(depth, depth_scale, depth_bits) : 0u;
            if (pack_keys) keys[i] = (static_cast<std::uint64_t>(depth_key) << 32) | i;
            else { depth_keys[i] = depth_key; order[i] = i; }
        }
    });
    std::vector<GpuGaussianInput> sorted(count);
    if (pack_keys) {
        std::sort(keys.begin(), keys.end(), std::greater<std::uint64_t>());
        parallel_ranges(count, [&](std::size_t begin, std::size_t end) {
            for (std::size_t i = begin; i < end; ++i) {
                const std::size_t source = static_cast<std::size_t>(keys[i] & 0xffffffffu);
                order[i] = source;
                sorted[i] = inputs[source];
            }
        });
    } else {
        std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
            if (depth_keys[a] != depth_keys[b]) return depth_keys[a] > depth_keys[b];
            return a > b;
        });
        parallel_ranges(count, [&](std::size_t begin, std::size_t end) {
            for (std::size_t i = begin; i < end; ++i) sorted[i] = inputs[order[i]];
        });
    }
    inputs.swap(sorted);
}

struct RawGaussianParams {
    vec3 position{};
    float opacity_logit = 0.0f;
    vec3 dc{};
    vec3 log_scale{};
    std::array<float, 4> rotation{};
};

RawGaussianParams read_gaussian_params(const gaussian_cloud &cloud, std::size_t i) {
    const gaussian &g = cloud.items[i];
    RawGaussianParams raw;
    raw.position = g.position;
    raw.opacity_logit = i < cloud.raw_opacity.size() ? cloud.raw_opacity[i] : logit_f(g.opacity);
    raw.dc = i < cloud.raw_dc.size() ? v3(cloud.raw_dc[i][0], cloud.raw_dc[i][1], cloud.raw_dc[i][2])
                                     : v3((g.color.x - 0.5f) / 0.2820947918f,
                                          (g.color.y - 0.5f) / 0.2820947918f,
                                          (g.color.z - 0.5f) / 0.2820947918f);
    raw.log_scale = i < cloud.raw_scale.size() ? v3(cloud.raw_scale[i][0], cloud.raw_scale[i][1], cloud.raw_scale[i][2])
                                              : v3(std::log(std::max(g.scale.x, 1e-30f)),
                                                   std::log(std::max(g.scale.y, 1e-30f)),
                                                   std::log(std::max(g.scale.z, 1e-30f)));
    raw.rotation = i < cloud.raw_rotation.size() ? cloud.raw_rotation[i]
                                                 : std::array<float, 4>{{g.rotation.w, g.rotation.x,
                                                                         g.rotation.y, g.rotation.z}};
    return raw;
}

void rotation_from_quat(const std::array<float, 4> &q, float R[9]) {
    const float w = q[0], x = q[1], y = q[2], z = q[3];
    R[0] = 1.0f - 2.0f * (y * y + z * z);
    R[1] = 2.0f * (x * y - w * z);
    R[2] = 2.0f * (x * z + w * y);
    R[3] = 2.0f * (x * y + w * z);
    R[4] = 1.0f - 2.0f * (x * x + z * z);
    R[5] = 2.0f * (y * z - w * x);
    R[6] = 2.0f * (x * z - w * y);
    R[7] = 2.0f * (y * z + w * x);
    R[8] = 1.0f - 2.0f * (x * x + y * y);
}

// Chains gradient from activated projected values back to raw Gaussian parameters
// for the prototype projection shader (DC color only, no SH-rest).
void chain_projection_gradient(const RawGaussianParams &raw, const CameraPushConstants &cam,
                               const ForwardGaussian &projected, const ProjectedGradient &grad,
                               bool sh_enabled, GaussianParameterGradient &out) {
    const float qnorm = std::sqrt(raw.rotation[0] * raw.rotation[0] +
                                  raw.rotation[1] * raw.rotation[1] +
                                  raw.rotation[2] * raw.rotation[2] +
                                  raw.rotation[3] * raw.rotation[3]);
    if (!(qnorm > 1.0e-12f) || !std::isfinite(qnorm)) return;
    std::array<float, 4> q{};
    for (int k = 0; k < 4; ++k) q[k] = raw.rotation[k] / qnorm;

    const float *m = cam.world_to_view;
    vec3 right = v3normalize(v3(m[0], m[4], m[8]));
    vec3 down = v3normalize(v3(m[1], m[5], m[9]));
    vec3 forward = v3normalize(v3(m[2], m[6], m[10]));
    const float vx = m[0] * raw.position.x + m[4] * raw.position.y + m[8] * raw.position.z + m[12];
    const float vy = m[1] * raw.position.x + m[5] * raw.position.y + m[9] * raw.position.z + m[13];
    const float vz = m[2] * raw.position.x + m[6] * raw.position.y + m[10] * raw.position.z + m[14];
    if (!(vz > 0.2f) || !std::isfinite(vz)) return;
    if (std::fabs(vx / vz) > 1.3f * cam.viewport[2] ||
        std::fabs(vy / vz) > 1.3f * cam.viewport[3])
        return;
    const float sigmoid = clamp_f(sigmoid_f(raw.opacity_logit), 0.0f, 1.0f);
    const float opacity = projected.opacity;
    if (!(sigmoid > 1.0f / 255.0f) || !(opacity > 1.0f / 255.0f)) return;

    float R[9];
    rotation_from_quat(q, R);
    const vec3 scale = v3(std::exp(raw.log_scale.x), std::exp(raw.log_scale.y), std::exp(raw.log_scale.z));
    const float fx = cam.intrinsics[0], fy = cam.intrinsics[1];
    const float invz = 1.0f / vz;
    const float invz2 = invz * invz;
    const float invz3 = invz2 * invz;
    const vec3 t0 = v3add(v3mul(right, fx * invz), v3mul(forward, -fx * vx * invz2));
    const vec3 t1 = v3add(v3mul(down, fy * invz), v3mul(forward, -fy * vy * invz2));
    const vec3 w0 = v3(scale.x * t0.x, scale.y * t0.y, scale.z * t0.z);
    const vec3 w1 = v3(scale.x * t1.x, scale.y * t1.y, scale.z * t1.z);
    auto apply_rt = [&](vec3 w) {
        return v3(R[0] * w.x + R[3] * w.y + R[6] * w.z,
                  R[1] * w.x + R[4] * w.y + R[7] * w.z,
                  R[2] * w.x + R[5] * w.y + R[8] * w.z);
    };
    auto apply_r = [&](vec3 u) {
        return v3(R[0] * u.x + R[1] * u.y + R[2] * u.z,
                  R[3] * u.x + R[4] * u.y + R[5] * u.z,
                  R[6] * u.x + R[7] * u.y + R[8] * u.z);
    };
    const vec3 u0 = apply_rt(w0), u1 = apply_rt(w1);
    constexpr float kLowPassVariance = 0.1f;
    const float c00 = v3dot(u0, u0) + kLowPassVariance;
    const float c01 = v3dot(u0, u1);
    const float c11 = v3dot(u1, u1) + kLowPassVariance;
    const float det = c00 * c11 - c01 * c01;
    const float raw_unfiltered_det = v3dot(u0, u0) * v3dot(u1, u1) -
                                     v3dot(u0, u1) * v3dot(u0, u1);
    const float unfiltered_det = std::max(1.0e-6f, raw_unfiltered_det);
    if (!(det > 1.0e-8f) || !std::isfinite(det)) return;
    const float opacity_factor = std::sqrt(unfiltered_det / det);
    const float raw_sigmoid = clamp_f(sigmoid_f(raw.opacity_logit), 0.0f, 1.0f);
    const float unclamped_opacity = raw_sigmoid * opacity_factor;
    const bool opacity_clamped = unclamped_opacity >= 255.0f / 256.0f;
    const float opacity_chain = opacity_clamped ? 0.0f : opacity_factor;
    const float inv_det = 1.0f / det;
    const float a = c11 * inv_det, b = -c01 * inv_det, c = c00 * inv_det;
    (void)projected;

    const float ga = grad.conic_a, gb = grad.conic_b, gc = grad.conic_c;
    const float g_c00 = -ga * a * a - gb * a * b - gc * b * b;
    const float g_c01 = -2.0f * ga * a * b - gb * (a * c + b * b) - 2.0f * gc * b * c;
    const float g_c11 = -ga * b * b - gb * b * c - gc * c * c;
    const vec3 gu0 = v3add(v3mul(u0, 2.0f * g_c00), v3mul(u1, g_c01));
    const vec3 gu1 = v3add(v3mul(u0, g_c01), v3mul(u1, 2.0f * g_c11));
    const vec3 gw0 = apply_r(gu0), gw1 = apply_r(gu1);
    const vec3 g_t0 = v3(gw0.x * scale.x, gw0.y * scale.y, gw0.z * scale.z);
    const vec3 g_t1 = v3(gw1.x * scale.x, gw1.y * scale.y, gw1.z * scale.z);
    const vec3 g_scale = v3add(v3(gw0.x * t0.x, gw0.y * t0.y, gw0.z * t0.z),
                               v3(gw1.x * t1.x, gw1.y * t1.y, gw1.z * t1.z));
    out.log_scale = v3(g_scale.x * scale.x, g_scale.y * scale.y, g_scale.z * scale.z);

    float gvx = 0.0f, gvy = 0.0f, gvz = 0.0f;
    const float fx_invz2 = fx * invz2, fy_invz2 = fy * invz2;
    gvx += v3dot(g_t0, forward) * (-fx_invz2);
    gvz += v3dot(g_t0, right) * (-fx_invz2) +
           v3dot(g_t0, forward) * (2.0f * fx * vx * invz3);
    gvy += v3dot(g_t1, forward) * (-fy_invz2);
    gvz += v3dot(g_t1, down) * (-fy_invz2) +
           v3dot(g_t1, forward) * (2.0f * fy * vy * invz3);
    gvx += grad.mean_x * fx * invz;
    gvz += grad.mean_x * (-fx * vx * invz2);
    gvy += grad.mean_y * fy * invz;
    gvz += grad.mean_y * (-fy * vy * invz2);
    out.position = v3(gvx * right.x + gvy * down.x + gvz * forward.x,
                      gvx * right.y + gvy * down.y + gvz * forward.y,
                      gvx * right.z + gvy * down.z + gvz * forward.z);

    // Rotation gradient: u = R^T w, so dL/dR[row][col] = gu[col] * w[row].
    float gR[9] = {};
    for (int row = 0; row < 3; ++row) {
        const float w0r = row == 0 ? w0.x : row == 1 ? w0.y : w0.z;
        const float w1r = row == 0 ? w1.x : row == 1 ? w1.y : w1.z;
        gR[row * 3 + 0] = gu0.x * w0r + gu1.x * w1r;
        gR[row * 3 + 1] = gu0.y * w0r + gu1.y * w1r;
        gR[row * 3 + 2] = gu0.z * w0r + gu1.z * w1r;
    }
    const float w = q[0], x = q[1], y = q[2], z = q[3];
    const float gq_w = -2.0f * z * gR[1] + 2.0f * y * gR[2] + 2.0f * z * gR[3] -
                       2.0f * x * gR[5] - 2.0f * y * gR[6] + 2.0f * x * gR[7];
    const float gq_x = 2.0f * y * gR[1] + 2.0f * z * gR[2] + 2.0f * y * gR[3] -
                       4.0f * x * gR[4] - 2.0f * w * gR[5] + 2.0f * z * gR[6] +
                       2.0f * w * gR[7] - 4.0f * x * gR[8];
    const float gq_y = -4.0f * y * gR[0] + 2.0f * x * gR[1] + 2.0f * w * gR[2] +
                       2.0f * x * gR[3] + 2.0f * z * gR[5] - 2.0f * w * gR[6] +
                       2.0f * z * gR[7] - 4.0f * y * gR[8];
    const float gq_z = -4.0f * z * gR[0] - 2.0f * w * gR[1] + 2.0f * x * gR[2] +
                       2.0f * w * gR[3] - 4.0f * z * gR[4] + 2.0f * y * gR[5] +
                       2.0f * x * gR[6] + 2.0f * y * gR[7];
    const float dot_gq_q = gq_w * q[0] + gq_x * q[1] + gq_y * q[2] + gq_z * q[3];
    out.rotation[0] = (gq_w - q[0] * dot_gq_q) / qnorm;
    out.rotation[1] = (gq_x - q[1] * dot_gq_q) / qnorm;
    out.rotation[2] = (gq_y - q[2] * dot_gq_q) / qnorm;
    out.rotation[3] = (gq_z - q[3] * dot_gq_q) / qnorm;

    constexpr float kShC0 = 0.2820947918f;
    const float grad_rgb[] = {
        projected.color_r > 0.0f ? grad.color_r : 0.0f,
        projected.color_g > 0.0f ? grad.color_g : 0.0f,
        projected.color_b > 0.0f ? grad.color_b : 0.0f};
    out.dc = v3(grad_rgb[0] * kShC0, grad_rgb[1] * kShC0, grad_rgb[2] * kShC0);
    out.opacity_logit = grad.opacity * opacity_chain * raw_sigmoid * (1.0f - raw_sigmoid);

    if (!opacity_clamped && opacity_factor > 0.0f) {
        const float grad_factor = grad.opacity * raw_sigmoid;
        const float grad_unfiltered_det = raw_unfiltered_det > 1.0e-6f
            ? grad_factor * 0.5f / std::sqrt(unfiltered_det * det) : 0.0f;
        const float grad_det = -grad_factor * opacity_factor * 0.5f / det;
        const float raw_u00 = v3dot(u0, u0), raw_u01 = v3dot(u0, u1), raw_u11 = v3dot(u1, u1);
        const float opacity_cov00 = grad_unfiltered_det * raw_u11 + grad_det * c11;
        const float opacity_cov01 = -2.0f * grad_unfiltered_det * raw_u01 - 2.0f * grad_det * c01;
        const float opacity_cov11 = grad_unfiltered_det * raw_u00 + grad_det * c00;
        const vec3 opacity_gu0 = v3add(v3mul(u0, 2.0f * opacity_cov00),
                                       v3mul(u1, opacity_cov01));
        const vec3 opacity_gu1 = v3add(v3mul(u0, opacity_cov01),
                                       v3mul(u1, 2.0f * opacity_cov11));
        const vec3 opacity_gw0 = apply_r(opacity_gu0);
        const vec3 opacity_gw1 = apply_r(opacity_gu1);
        const vec3 opacity_gscale = v3add(
            v3(opacity_gw0.x * t0.x, opacity_gw0.y * t0.y, opacity_gw0.z * t0.z),
            v3(opacity_gw1.x * t1.x, opacity_gw1.y * t1.y, opacity_gw1.z * t1.z));
        out.log_scale = v3add(out.log_scale,
                              v3(opacity_gscale.x * scale.x, opacity_gscale.y * scale.y,
                                 opacity_gscale.z * scale.z));
        const vec3 opacity_g_t0 = v3(opacity_gw0.x * scale.x, opacity_gw0.y * scale.y,
                                     opacity_gw0.z * scale.z);
        const vec3 opacity_g_t1 = v3(opacity_gw1.x * scale.x, opacity_gw1.y * scale.y,
                                     opacity_gw1.z * scale.z);
        float ogvx = v3dot(opacity_g_t0, forward) * (-fx_invz2);
        float ogvy = v3dot(opacity_g_t1, forward) * (-fy_invz2);
        float ogvz = v3dot(opacity_g_t0, right) * (-fx_invz2) +
                     v3dot(opacity_g_t0, forward) * (2.0f * fx * vx * invz3) +
                     v3dot(opacity_g_t1, down) * (-fy_invz2) +
                     v3dot(opacity_g_t1, forward) * (2.0f * fy * vy * invz3);
        out.position = v3add(out.position,
            v3(ogvx * right.x + ogvy * down.x + ogvz * forward.x,
               ogvx * right.y + ogvy * down.y + ogvz * forward.y,
               ogvx * right.z + ogvy * down.z + ogvz * forward.z));
        float opacity_gR[9] = {};
        for (int row = 0; row < 3; ++row) {
            const float a0 = row == 0 ? w0.x : row == 1 ? w0.y : w0.z;
            const float a1 = row == 0 ? w1.x : row == 1 ? w1.y : w1.z;
            opacity_gR[row * 3] = opacity_gu0.x * a0 + opacity_gu1.x * a1;
            opacity_gR[row * 3 + 1] = opacity_gu0.y * a0 + opacity_gu1.y * a1;
            opacity_gR[row * 3 + 2] = opacity_gu0.z * a0 + opacity_gu1.z * a1;
        }
        const float ogqw = -2.0f * z * opacity_gR[1] + 2.0f * y * opacity_gR[2] +
                            2.0f * z * opacity_gR[3] - 2.0f * x * opacity_gR[5] -
                            2.0f * y * opacity_gR[6] + 2.0f * x * opacity_gR[7];
        const float ogqx = 2.0f * y * opacity_gR[1] + 2.0f * z * opacity_gR[2] +
                            2.0f * y * opacity_gR[3] - 4.0f * x * opacity_gR[4] -
                            2.0f * w * opacity_gR[5] + 2.0f * z * opacity_gR[6] +
                            2.0f * w * opacity_gR[7] - 4.0f * x * opacity_gR[8];
        const float ogqy = -4.0f * y * opacity_gR[0] + 2.0f * x * opacity_gR[1] +
                            2.0f * w * opacity_gR[2] + 2.0f * x * opacity_gR[3] +
                            2.0f * z * opacity_gR[5] - 2.0f * w * opacity_gR[6] +
                            2.0f * z * opacity_gR[7] - 4.0f * y * opacity_gR[8];
        const float ogqz = -4.0f * z * opacity_gR[0] - 2.0f * w * opacity_gR[1] +
                            2.0f * x * opacity_gR[2] + 2.0f * w * opacity_gR[3] -
                            4.0f * z * opacity_gR[4] + 2.0f * y * opacity_gR[5] +
                            2.0f * x * opacity_gR[6] + 2.0f * y * opacity_gR[7];
        const float oqdot = ogqw * q[0] + ogqx * q[1] + ogqy * q[2] + ogqz * q[3];
        out.rotation[0] += (ogqw - q[0] * oqdot) / qnorm;
        out.rotation[1] += (ogqx - q[1] * oqdot) / qnorm;
        out.rotation[2] += (ogqy - q[2] * oqdot) / qnorm;
        out.rotation[3] += (ogqz - q[3] * oqdot) / qnorm;
    }
}

struct ShTerm {
    float value = 0.0f;
    vec3 derivative{};
};

ShTerm sh_basis(int k, vec3 d) {
    constexpr float c1 = 0.4886025119029199f;
    constexpr float c2_0 = 1.0925484305920792f, c2_1 = -1.0925484305920792f;
    constexpr float c2_2 = 0.31539156525252005f, c2_3 = -1.0925484305920792f;
    constexpr float c2_4 = 0.5462742152960396f;
    constexpr float c3_0 = -0.5900435899266435f, c3_1 = 2.890611442640554f;
    constexpr float c3_2 = -0.4570457994644658f, c3_3 = 0.3731763325901154f;
    constexpr float c3_4 = -0.4570457994644658f, c3_5 = 1.445305721320277f;
    constexpr float c3_6 = -0.5900435899266435f;
    const float xx = d.x * d.x, yy = d.y * d.y, zz = d.z * d.z;
    const float xy = d.x * d.y, yz = d.y * d.z, xz = d.x * d.z;
    switch (k) {
    case 0: return {c1 * -d.y, v3(0.0f, -c1, 0.0f)};
    case 1: return {c1 * d.z, v3(0.0f, 0.0f, c1)};
    case 2: return {c1 * -d.x, v3(-c1, 0.0f, 0.0f)};
    case 3: return {c2_0 * xy, v3(c2_0 * d.y, c2_0 * d.x, 0.0f)};
    case 4: return {c2_1 * yz, v3(0.0f, c2_1 * d.z, c2_1 * d.y)};
    case 5: return {c2_2 * (2.0f * zz - xx - yy),
                    v3(c2_2 * -2.0f * d.x, c2_2 * -2.0f * d.y, c2_2 * 4.0f * d.z)};
    case 6: return {c2_3 * xz, v3(c2_3 * d.z, 0.0f, c2_3 * d.x)};
    case 7: return {c2_4 * (xx - yy), v3(c2_4 * 2.0f * d.x, c2_4 * -2.0f * d.y, 0.0f)};
    case 8: return {c3_0 * d.y * (3.0f * xx - yy),
                    v3(c3_0 * 6.0f * xy, c3_0 * 3.0f * (xx - yy), 0.0f)};
    case 9: return {c3_1 * xy * d.z, v3(c3_1 * yz, c3_1 * xz, c3_1 * xy)};
    case 10: return {c3_2 * d.y * (4.0f * zz - xx - yy),
                     v3(c3_2 * -2.0f * xy, c3_2 * (4.0f * zz - xx - 3.0f * yy),
                        c3_2 * 8.0f * yz)};
    case 11: return {c3_3 * d.z * (2.0f * zz - 3.0f * xx - 3.0f * yy),
                     v3(c3_3 * -6.0f * xz, c3_3 * -6.0f * yz,
                        c3_3 * 3.0f * (2.0f * zz - xx - yy))};
    case 12: return {c3_4 * d.x * (4.0f * zz - xx - yy),
                     v3(c3_4 * (4.0f * zz - 3.0f * xx - yy), c3_4 * -2.0f * xy,
                        c3_4 * 8.0f * xz)};
    case 13: return {c3_5 * d.z * (xx - yy),
                     v3(c3_5 * 2.0f * xz, c3_5 * -2.0f * yz, c3_5 * (xx - yy))};
    default: return {c3_6 * d.x * (xx - 3.0f * yy),
                     v3(c3_6 * 3.0f * (xx - yy), c3_6 * -6.0f * xy, 0.0f)};
    }
}

void chain_sh_gradient(const gaussian_cloud &cloud, std::size_t index, const camera &cam,
                       int sh_degree, const ForwardGaussian &projected,
                       const ProjectedGradient &grad, GaussianParameterGradient &out) {
    if (sh_degree <= 0) return;
    constexpr float kShC0 = 0.2820947918f;
    const float grad_rgb[] = {
        projected.color_r > 0.0f ? grad.color_r : 0.0f,
        projected.color_g > 0.0f ? grad.color_g : 0.0f,
        projected.color_b > 0.0f ? grad.color_b : 0.0f};
    const RawGaussianParams raw = read_gaussian_params(cloud, index);
    out.dc = v3(grad_rgb[0] * kShC0, grad_rgb[1] * kShC0, grad_rgb[2] * kShC0);

    const int coefficients = (sh_degree + 1) * (sh_degree + 1) - 1;
    const bool has_rest = index < cloud.sh_rest.size() && index / 32 < cloud.sh_rest_exponent.size();
    const vec3 delta = v3sub(raw.position, cam.eye);
    const float length = v3len(delta);
    if (!(length > 0.0f) || !std::isfinite(length)) return;
    const vec3 d = v3mul(delta, 1.0f / length);

    vec3 basis_dir_sum{};
    for (int k = 0; k < coefficients; ++k) {
        const ShTerm term = sh_basis(k, d);
        for (int channel = 0; channel < 3; ++channel) {
            float decoded = 0.0f;
            if (has_rest) {
                const float scale = std::ldexp(
                    1.0f, static_cast<int>(cloud.sh_rest_exponent[index / 32][channel * 15 + k]));
                decoded = static_cast<float>(cloud.sh_rest[index][channel * 15 + k]) * scale;
            }
            out.sh_rest[channel * 15 + k] += grad_rgb[channel] * term.value;
            basis_dir_sum = v3add(basis_dir_sum,
                                  v3mul(term.derivative, grad_rgb[channel] * decoded));
        }
    }
    if (length > 0.0f) {
        const vec3 projected_dir = v3mul(d, v3dot(d, basis_dir_sum));
        out.position = v3add(out.position, v3mul(v3sub(basis_dir_sum, projected_dir), 1.0f / length));
    }
}

// Builds the shared compact tile layout: [tile*3 start, count, bucket base] ranges followed by
// far-to-near candidate indices.
constexpr std::uint32_t kRetainedBucketShift = 4;
constexpr std::uint32_t kTilePixels = 16u * 8u;
constexpr float kLog2e = 1.4426950408889634f;
constexpr float kCutoffMarginBase = 0.0625f;
constexpr float kCutoffMarginTerms = 1.0f / 262144.0f;
constexpr std::uint32_t kTileWidth = 16u;
constexpr std::uint32_t kTileHeight = 8u;

// Mirror of the reference compact-box tile walk (tile_walk.cuh) in host code.
struct TileWalkGeometry {
    bool valid = false;
    bool along_y = false;
    float disc = 0.0f;
    float t = 0.0f;
    float inv_a_v = 0.0f;
    float lo[2]{}, hi[2]{};
    float u_at_v_lo = 0.0f, u_at_v_hi = 0.0f;
    int rect_lo[2]{}, rect_hi[2]{}, cut_lo[2]{}, cut_hi[2]{};
};

void ellipse_intersection(float conic_a, float conic_b, float conic_c, float disc, float t,
                          const float p[2], bool along_y, float u_line, float inv_a_v,
                          float out[2]) {
    const float h = u_line - (along_y ? p[1] : p[0]);
    const float a_v = along_y ? conic_a : conic_c;
    const float root = std::sqrt(std::max(0.0f, disc * h * h + t * a_v));
    const float p_v = along_y ? p[0] : p[1];
    out[0] = (-conic_b * h - root) * inv_a_v + p_v;
    out[1] = (-conic_b * h + root) * inv_a_v + p_v;
}

TileWalkGeometry prepare_tile_walk(const float p[2], float conic_a, float conic_b,
                                   float conic_c, float opacity, std::uint32_t tile_cols,
                                   std::uint32_t tile_rows, const float last_pixel[2],
                                   float compact_box_mult) {
    TileWalkGeometry g;
    const float a = 0.5f * kLog2e * conic_a;
    const float b = 0.5f * kLog2e * conic_b;
    const float c = 0.5f * kLog2e * conic_c;
    g.disc = b * b - a * c;
    const float t_full = std::log2(opacity * 256.0f);
    g.t = compact_box_mult * t_full;
    if (!(a > 0.0f && g.disc < 0.0f && std::isfinite(g.disc) && g.t >= 0.0f &&
          std::isfinite(g.t)))
        return g;
    const float inv_neg_disc = 1.0f / -g.disc;
    const float scale = g.t * inv_neg_disc;
    const float radius_x = std::sqrt(scale * c);
    const float radius_y = std::sqrt(scale * a);
    const float lo[2] = {p[0] - radius_x, p[1] - radius_y};
    const float hi[2] = {p[0] + radius_x, p[1] + radius_y};
    const int rect_lo[2] = {
        std::max(0, std::min(static_cast<int>(tile_cols),
                             static_cast<int>(lo[0] / static_cast<float>(kTileWidth)))),
        std::max(0, std::min(static_cast<int>(tile_rows),
                             static_cast<int>(lo[1] / static_cast<float>(kTileHeight))))};
    const int rect_hi[2] = {
        std::max(0, std::min(static_cast<int>(tile_cols),
                             static_cast<int>(hi[0] / static_cast<float>(kTileWidth) + 1.0f))),
        std::max(0, std::min(static_cast<int>(tile_rows),
                             static_cast<int>(hi[1] / static_cast<float>(kTileHeight) + 1.0f)))};
    if (rect_hi[0] <= rect_lo[0] || rect_hi[1] <= rect_lo[1]) return g;
    const float cut_t = t_full + kCutoffMarginBase + kCutoffMarginTerms *
        (8.0f * a * c * inv_neg_disc * t_full + 256.0f * a + 64.0f * c);
    const float half_x = std::sqrt(cut_t * c * inv_neg_disc);
    const float half_y = std::sqrt(cut_t * a * inv_neg_disc);
    const int pix_min[2] = {
        static_cast<int>(std::max(std::ceil(p[0] - half_x), 0.0f)),
        static_cast<int>(std::max(std::ceil(p[1] - half_y), 0.0f))};
    const int pix_max[2] = {
        static_cast<int>(std::min(std::floor(p[0] + half_x), last_pixel[0])),
        static_cast<int>(std::min(std::floor(p[1] + half_y), last_pixel[1]))};
    const int cut_lo[2] = {
        std::max(rect_lo[0], pix_min[0] >> 4), std::max(rect_lo[1], pix_min[1] >> 3)};
    int cut_hi[2] = {
        std::min(rect_hi[0], (pix_max[0] >> 4) + 1),
        std::min(rect_hi[1], (pix_max[1] >> 3) + 1)};
    if (pix_min[0] > pix_max[0] || pix_min[1] > pix_max[1]) cut_hi[0] = cut_lo[0];
    const bool along_y = (rect_hi[1] - rect_lo[1]) < (rect_hi[0] - rect_lo[0]);
    const float u = along_y ? p[1] : p[0];
    const float radius_v = along_y ? radius_x : radius_y;
    const float inv_a_u = 1.0f / (along_y ? c : a);
    const float shift = b * radius_v * inv_a_u;
    const auto uv2 = [along_y](const float xy[2], float out[2]) {
        out[0] = along_y ? xy[1] : xy[0];
        out[1] = along_y ? xy[0] : xy[1];
    };
    const auto uv2i = [along_y](const int xy[2], int out[2]) {
        out[0] = along_y ? xy[1] : xy[0];
        out[1] = along_y ? xy[0] : xy[1];
    };
    g.along_y = along_y;
    g.inv_a_v = 1.0f / (along_y ? a : c);
    g.u_at_v_lo = u + shift;
    g.u_at_v_hi = u - shift;
    uv2(lo, g.lo);
    uv2(hi, g.hi);
    uv2i(rect_lo, g.rect_lo);
    uv2i(rect_hi, g.rect_hi);
    uv2i(cut_lo, g.cut_lo);
    uv2i(cut_hi, g.cut_hi);
    g.valid = true;
    return g;
}

template <typename Filter>
void for_each_walk_tile(const TileWalkGeometry &g, float conic_a, float conic_b,
                        float conic_c, const float p[2], std::uint32_t tile_cols,
                        Filter &&filter) {
    const float tile_u = g.along_y ? static_cast<float>(kTileHeight) : static_cast<float>(kTileWidth);
    const float inv_tile_v = 1.0f / (g.along_y ? static_cast<float>(kTileWidth)
                                               : static_cast<float>(kTileHeight));
    const float a = 0.5f * kLog2e * conic_a;
    const float b = 0.5f * kLog2e * conic_b;
    const float c = 0.5f * kLog2e * conic_c;
    const float empty_span[2] = {g.hi[1], g.lo[1]};
    float u0 = static_cast<float>(g.cut_lo[0]) * tile_u;
    float lower[2] = {empty_span[0], empty_span[1]};
    float upper[2] = {empty_span[0], empty_span[1]};
    if (g.lo[0] <= u0)
        ellipse_intersection(a, b, c, g.disc, g.t, p, g.along_y, u0, g.inv_a_v, lower);
    for (int u = g.cut_lo[0]; u < g.cut_hi[0]; ++u) {
        const float u1 = u0 + tile_u;
        if (u1 <= g.hi[0])
            ellipse_intersection(a, b, c, g.disc, g.t, p, g.along_y, u1, g.inv_a_v, upper);
        const bool holds_v_lo = u0 <= g.u_at_v_lo && g.u_at_v_lo < u1;
        const bool holds_v_hi = u0 <= g.u_at_v_hi && g.u_at_v_hi < u1;
        const float v_lo = holds_v_lo ? g.lo[1] : std::min(lower[0], upper[0]);
        const float v_hi = holds_v_hi ? g.hi[1] : std::max(lower[1], upper[1]);
        const int tile_v_lo = std::max(g.cut_lo[1], std::min(g.cut_hi[1],
            static_cast<int>(v_lo * inv_tile_v)));
        const int tile_v_hi = std::min(g.cut_hi[1], std::max(g.cut_lo[1],
            static_cast<int>(v_hi * inv_tile_v + 1.0f)));
        for (int v = tile_v_lo; v < tile_v_hi; ++v) {
            const std::uint32_t tile = g.along_y
                ? static_cast<std::uint32_t>(u) * tile_cols + static_cast<std::uint32_t>(v)
                : static_cast<std::uint32_t>(v) * tile_cols + static_cast<std::uint32_t>(u);
            filter(tile);
        }
        lower[0] = upper[0];
        lower[1] = upper[1];
        u0 = u1;
    }
}

template <typename Getter, typename Filter>
void walk_splat_tiles(std::uint32_t width, std::uint32_t height, std::size_t count,
                      Getter &get, Filter &&filter, float compact_box_mult = 1.0f) {
    const std::uint32_t tile_cols = (width + kTileWidth - 1u) / kTileWidth;
    const std::uint32_t tile_rows = (height + kTileHeight - 1u) / kTileHeight;
    const float last_pixel[2] = {static_cast<float>(width - 1u), static_cast<float>(height - 1u)};
    for (std::size_t i = 0; i < count; ++i) {
        float mean_x = 0.0f, mean_y = 0.0f, conic_a = 0.0f, conic_b = 0.0f, conic_c = 0.0f,
              opacity = 0.0f;
        if (!get(i, mean_x, mean_y, conic_a, conic_b, conic_c, opacity)) continue;
        const float mean[2] = {mean_x - 0.5f, mean_y - 0.5f};
        const TileWalkGeometry geometry = prepare_tile_walk(
            mean, conic_a, conic_b, conic_c, opacity, tile_cols, tile_rows, last_pixel, compact_box_mult);
        if (!geometry.valid) continue;
        for_each_walk_tile(geometry, conic_a, conic_b, conic_c, mean, tile_cols,
                           [&](std::uint32_t tile) { filter(i, tile); });
    }
}

template <typename Getter>
std::vector<std::uint32_t> build_tile_words(std::uint32_t width, std::uint32_t height,
                                            std::size_t count, Getter get,
                                            std::uint32_t &total_buckets,
                                            std::vector<std::uint32_t> *bucket_offsets = nullptr,
                                            float compact_box_mult = 1.0f) {
    const std::uint32_t tile_cols = (width + kTileWidth - 1u) / kTileWidth;
    const std::uint32_t tile_rows = (height + kTileHeight - 1u) / kTileHeight;
    const std::uint32_t tile_count = tile_cols * tile_rows;
    const std::uint32_t index_offset = tile_count * 3u;
    const std::uint32_t bucket_span = 1u << kRetainedBucketShift;
    std::vector<std::uint32_t> counts(tile_count, 0u);
    walk_splat_tiles(width, height, count, get,
                     [&](std::size_t, std::uint32_t tile) { ++counts[tile]; });
    std::vector<std::uint32_t> starts(tile_count + 1u, 0u);
    for (std::uint32_t tile = 0; tile < tile_count; ++tile)
        starts[tile + 1u] = starts[tile] + counts[tile];
    const std::size_t total_pairs = starts[tile_count];
    std::vector<std::uint32_t> words(static_cast<std::size_t>(index_offset) + total_pairs, 0u);
    if (bucket_offsets) bucket_offsets->assign(tile_count, 0u);
    total_buckets = 0;
    for (std::uint32_t tile = 0; tile < tile_count; ++tile) {
        words[tile * 3u] = starts[tile];
        words[tile * 3u + 1u] = counts[tile];
        words[tile * 3u + 2u] = total_buckets;
        if (bucket_offsets) (*bucket_offsets)[tile] = total_buckets;
        total_buckets += (counts[tile] + bucket_span - 1u) >> kRetainedBucketShift;
    }
    std::vector<std::uint32_t> cursors = starts;
    walk_splat_tiles(width, height, count, get,
                     [&](std::size_t gaussian, std::uint32_t tile) {
                         words[index_offset + cursors[tile]++] = static_cast<std::uint32_t>(gaussian);
                     });
    return words;
}

bool make_camera_push(const camera &cam, std::size_t count, CameraPushConstants &push,
                      std::string &error) {
    if (count > UINT32_MAX) return fail(error, "Gaussian count exceeds Vulkan shader range");
    if (cam.width <= 0 || cam.height <= 0 || !(cam.fov_y > 0.0f) || !(cam.fov_y < 3.1415926f))
        return fail(error, "invalid camera dimensions or field of view");
    const vec3 forward = v3normalize(v3sub(cam.target, cam.eye));
    const vec3 right = v3normalize(v3cross(forward, cam.up));
    if (!(v3dot(right, right) > 0.0f))
        return fail(error, "camera up vector is parallel to view direction");
    const vec3 down = v3cross(forward, right);
    const float tan_y = std::tan(cam.fov_y * 0.5f);
    const float focal_y = static_cast<float>(cam.height) * 0.5f / tan_y;
    const float tan_x = cam.fov_x > 0.0f ? std::tan(cam.fov_x * 0.5f) : tan_y * static_cast<float>(cam.width) / cam.height;
    const float focal_x = static_cast<float>(cam.width) * 0.5f / tan_x;
    const float r[3] = {right.x, right.y, right.z};
    const float d[3] = {down.x, down.y, down.z};
    const float f[3] = {forward.x, forward.y, forward.z};
    for (int col = 0; col < 3; ++col) {
        push.world_to_view[col * 4 + 0] = r[col];
        push.world_to_view[col * 4 + 1] = d[col];
        push.world_to_view[col * 4 + 2] = f[col];
        push.world_to_view[col * 4 + 3] = 0.0f;
    }
    push.world_to_view[12] = -v3dot(right, cam.eye);
    push.world_to_view[13] = -v3dot(down, cam.eye);
    push.world_to_view[14] = -v3dot(forward, cam.eye);
    push.world_to_view[15] = 1.0f;
    push.intrinsics[0] = focal_x;
    push.intrinsics[1] = focal_y;
    push.intrinsics[2] = static_cast<float>(cam.width) * 0.5f;
    push.intrinsics[3] = static_cast<float>(cam.height) * 0.5f;
    push.viewport[0] = static_cast<float>(cam.width);
    push.viewport[1] = static_cast<float>(cam.height);
    push.viewport[2] = tan_x;
    push.viewport[3] = tan_y;
    push.gaussian_count = static_cast<std::uint32_t>(count);
    return true;
}

bool run_compute(VulkanComputePipeline &pipeline, const Buffer &input, const Buffer &output,
                 const void *push, std::uint32_t groups_x, std::uint32_t groups_y,
                 std::string &error, const Buffer *extra = nullptr,
                 const Buffer *extra2 = nullptr, const Buffer *extra3 = nullptr) {
    VkDescriptorSet set = VK_NULL_HANDLE;
    return allocate_descriptor(pipeline, input, output, set, error, extra, extra2, extra3) &&
           submit_compute({{pipeline, set, push, groups_x, groups_y}}, error);
}

} // namespace

bool dispatch_words(VulkanComputePipeline &pipeline, std::vector<std::uint32_t> &input,
                    std::vector<std::uint32_t> &output, const void *push,
                    std::uint32_t groups, std::string &error, std::uint32_t channels) {
    if (!pipeline.context || !pipeline.context->ready() || !pipeline.pipeline || !push ||
        !groups || input.empty() || output.empty()) return fail(error, "invalid Vulkan dispatch");
    auto &context = *pipeline.context;
    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(context.physical_device(), &props);
    if (!channels || channels > props.limits.maxComputeWorkGroupCount[1] ||
        groups > props.limits.maxComputeWorkGroupCount[0] ||
        std::max(input.size(), output.size()) > props.limits.maxStorageBufferRange / 4)
        return fail(error, "Vulkan dispatch exceeds device limits");
    auto &src = pipeline.scratch[0], &dst = pipeline.scratch[1];
    constexpr auto memory = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    const auto device = context.device();
    const bool ok = create_buffer(context, input.size() * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, memory, src, error) &&
                    create_buffer(context, output.size() * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, memory, dst, error) &&
                    transfer_buffer(device, src, input.data(), src.size, true, error) &&
                    run_compute(pipeline, src, dst, push, groups, channels, error,
                                pipeline.descriptor_binding_count == 3 ? &dst : nullptr) &&
                    transfer_buffer(device, dst, output.data(), dst.size, false, error);
    return ok;
}

void release_resident(VulkanComputePipeline &pipeline, std::size_t keep_batches) {
    while (pipeline.resident.size() > keep_batches) {
        destroy_buffer(*pipeline.context, pipeline.resident.back());
        pipeline.resident.pop_back();
    }
}

bool dispatch_resident(VulkanComputePipeline &pipeline, std::size_t batch_index,
                       std::vector<std::uint32_t> &input, const std::vector<std::uint32_t> *seed,
                       std::vector<std::uint32_t> &output, bool write_second, const void *push,
                       std::uint32_t groups, std::uint32_t channels, std::string &error, bool &unavailable, bool compact) {
    unavailable = false;
    if (!pipeline.pipeline || !push || !groups || input.empty() || output.empty() ||
        (seed && seed->size() != output.size())) return fail(error, "invalid resident dispatch");
    auto &context = *pipeline.context;
    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(context.physical_device(), &props);
    if (!channels || channels > props.limits.maxComputeWorkGroupCount[1] ||
        groups > props.limits.maxComputeWorkGroupCount[0] || input.size() > props.limits.maxStorageBufferRange / 4 ||
        output.size() > props.limits.maxStorageBufferRange / 8) {
        unavailable = true;
        return fail(error, "resident dispatch exceeds device limits");
    }
    const VkDeviceSize bytes = output.size() * 4;
    if (batch_index >= pipeline.resident.size()) pipeline.resident.resize(batch_index + 1);
    auto &state = pipeline.resident[batch_index];
    if (!seed && (state.capacity < bytes * 2 || state.size != bytes * 2))
        return fail(error, "missing initial resident state");
    auto &src = pipeline.scratch[0], &staging = pipeline.scratch[2];
    constexpr auto host = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    constexpr auto transfer = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    if (!create_buffer(context, bytes * 2, transfer | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                       VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, state, error) ||
        !create_buffer(context, input.size() * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, host, src, error) ||
        !create_buffer(context, bytes, transfer | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, host, staging, error)) {
        unavailable = true;
        return false;
    }
    const auto device = context.device();
    if (seed) {
        void *mapped = nullptr;
        const auto result = vkMapMemory(device, staging.memory, 0, bytes, 0, &mapped);
        if (result != VK_SUCCESS) return fail(error, result_message("vkMapMemory", result));
        std::memcpy(mapped, seed->data(), bytes);
        vkUnmapMemory(device, staging.memory);
    }
    VkDescriptorSet set{};
    const ResidentCopy copy{staging, state, write_second ? 0 : bytes, write_second ? bytes : 0, seed != nullptr, compact};
    return transfer_buffer(device, src, input.data(), src.size, true, error) &&
           allocate_descriptor(pipeline, src, state, set, error, &staging) &&
           submit_compute({{pipeline, set, push, groups, channels}}, error, nullptr, &copy) &&
           transfer_buffer(device, staging, output.data(), compact ? bytes / 5 : bytes, false, error);
}

VulkanComputePipeline::~VulkanComputePipeline() { reset(); }

void VulkanComputePipeline::reset() noexcept {
    if (context && context->ready()) {
        const VkDevice device = context->device();
        if (fence) vkDestroyFence(device, fence, nullptr);
        if (command_pool) vkDestroyCommandPool(device, command_pool, nullptr);
        for (auto &buffer : scratch) destroy_buffer(*context, buffer);
        release_resident(*this);
        if (descriptor_pool != VK_NULL_HANDLE) vkDestroyDescriptorPool(device, descriptor_pool, nullptr);
        if (pipeline != VK_NULL_HANDLE) vkDestroyPipeline(device, pipeline, nullptr);
        if (layout != VK_NULL_HANDLE) vkDestroyPipelineLayout(device, layout, nullptr);
        if (set_layout != VK_NULL_HANDLE) vkDestroyDescriptorSetLayout(device, set_layout, nullptr);
        if (shader != VK_NULL_HANDLE) vkDestroyShaderModule(device, shader, nullptr);
    }
    fence = VK_NULL_HANDLE;
    scratch = {};
    resident.clear();
    command_pool = VK_NULL_HANDLE;
    command = VK_NULL_HANDLE;
    descriptor_pool = VK_NULL_HANDLE;
    pipeline = VK_NULL_HANDLE;
    layout = VK_NULL_HANDLE;
    set_layout = VK_NULL_HANDLE;
    shader = VK_NULL_HANDLE;
    context = nullptr;
    push_constant_size = 0;
    descriptor_binding_count = 0;
}

bool VulkanComputePipeline::initialize(VulkanContext &vulkan, const std::string &shader_path,
                                       std::uint32_t push_size, std::string &error) {
    reset();
    if (!vulkan.ready()) return fail(error, "Vulkan context is not initialized");
    context = &vulkan;
    if (create_pipeline(*this, shader_path, push_size, error)) return true;
    reset();
    return false;
}

bool VulkanCompositeBackward::initialize(VulkanContext &context, std::string &error) {
    return pipeline.initialize(context, "forward_composite_backward.comp.spv",
                               static_cast<std::uint32_t>(sizeof(BackwardPushConstants)), error);
}

bool VulkanCompositeBackward::run_retained(
    const std::vector<ForwardGaussian> &splats, std::uint32_t width, std::uint32_t height,
    vec3 background, const std::vector<float> &pixel_gradient_chw,
    const VulkanForwardRetainedState &retained, std::vector<ProjectedGradient> &gradient,
    std::string &error) {
    if (retained.width != width || retained.height != height ||
        retained.tile_cols != (width + 15u) / 16u || retained.tile_rows != (height + 7u) / 8u ||
        retained.projected.size() != splats.size() || retained.tile_words.empty() ||
        retained.background.x != background.x || retained.background.y != background.y ||
        retained.background.z != background.z) {
        gradient.clear();
        return fail(error, "retained forward state does not match backward inputs");
    }
    if (retained.tile_words.size() < static_cast<std::size_t>(retained.tile_index_offset) ||
        retained.bucket_states.size() != static_cast<std::size_t>(retained.total_buckets) *
                                          kTilePixels * 2u) {
        gradient.clear();
        return fail(error, "retained forward tile state is truncated");
    }
    return run(splats, width, height, background, pixel_gradient_chw, gradient, error,
               retained.tile_cols, retained.tile_rows, &retained);
}

bool VulkanCompositeBackward::run(const std::vector<ForwardGaussian> &splats,
                                  std::uint32_t width, std::uint32_t height, vec3 background,
                                  const std::vector<float> &pixel_gradient_chw,
                                  std::vector<ProjectedGradient> &gradient, std::string &error) {
    const std::uint32_t tile_cols = (width + 15u) / 16u;
    const std::uint32_t tile_rows = (height + 7u) / 8u;
    return run(splats, width, height, background, pixel_gradient_chw, gradient, error,
               tile_cols, tile_rows, nullptr);
}

bool VulkanCompositeBackward::run(const std::vector<ForwardGaussian> &splats,
                                  std::uint32_t width, std::uint32_t height, vec3 background,
                                  const std::vector<float> &pixel_gradient_chw,
                                  std::vector<ProjectedGradient> &gradient, std::string &error,
                                  std::uint32_t tile_cols, std::uint32_t tile_rows,
                                  const VulkanForwardRetainedState *retained,
                                  const ComputeBuffer *device_buckets, const ComputeBuffer *device_projection) {
    const float backward_compact_box_mult = retained ? retained->compact_box_mult : 1.0f;
    processed_buckets = queued_buckets = 0;
    gradient.clear();
    error.clear();
    if (!pipeline.context || !pipeline.context->ready() || pipeline.pipeline == VK_NULL_HANDLE)
        return fail(error, "Vulkan composite backward pipeline is not initialized");
    if (retained && (retained->width != width || retained->height != height ||
                     retained->tile_cols != tile_cols || retained->tile_rows != tile_rows ||
                     retained->background.x != background.x || retained->background.y != background.y ||
                     retained->background.z != background.z))
        return fail(error, "retained forward state does not match backward dimensions");
    if (width == 0 || height == 0 ||
        static_cast<std::uint64_t>(width) * height > UINT32_MAX)
        return fail(error, "Vulkan backward image dimensions are invalid or too large");
    if (splats.size() > UINT32_MAX)
        return fail(error, "Gaussian count exceeds Vulkan shader range");
    if (!std::isfinite(background.x) || !std::isfinite(background.y) ||
        !std::isfinite(background.z))
        return fail(error, "background contains non-finite values");
    if (tile_cols != (width + 15u) / 16u || tile_rows != (height + 7u) / 8u)
        return fail(error, "backward tile grid does not match image dimensions");
    const std::uint64_t pixel_count_64 = static_cast<std::uint64_t>(width) * height;
    const std::uint64_t tile_count_64 = static_cast<std::uint64_t>(tile_cols) * tile_rows;
    if (tile_count_64 > UINT32_MAX / 2u ||
        pixel_count_64 > std::numeric_limits<std::size_t>::max() / 3 ||
        pixel_gradient_chw.size() != static_cast<std::size_t>(pixel_count_64) * 3)
        return fail(error, "pixel gradient must contain exactly three planar RGB channels");
    if (splats.size() > (std::numeric_limits<std::size_t>::max() / sizeof(float) -
                         pixel_gradient_chw.size()) / 14 ||
        splats.size() > std::numeric_limits<std::size_t>::max() / 9)
        return fail(error, "Vulkan backward model is too large");
    // When device_projection is provided, the projections came straight from this frame's
    // forward_project.comp run and are never uploaded from host memory.
    if (!device_projection) {
        for (const ForwardGaussian &g : splats) {
            const float values[] = {g.mean_x, g.mean_y, g.conic_a, g.conic_b, g.conic_c,
                                    g.radius, g.opacity, g.color_r, g.color_g, g.color_b};
            for (float value : values)
                if (!std::isfinite(value)) return fail(error, "Gaussian projection contains non-finite values");
            if (g.radius < 0.0f || g.opacity < 0.0f || g.opacity > 1.0f)
                return fail(error, "Gaussian radius or opacity is outside the supported range");
        }
    }
    for (float value : pixel_gradient_chw)
        if (!std::isfinite(value)) return fail(error, "pixel gradient contains non-finite values");

    constexpr std::size_t kPackedGaussianFloats = 14;
    const std::uint32_t tile_count = static_cast<std::uint32_t>(tile_count_64);
    const std::size_t tile_range_words = static_cast<std::size_t>(tile_count) * 3u;
    if (device_projection && (!retained || device_projection->size != splats.size() * sizeof(GpuGaussianProjection)))
        return fail(error, "invalid retained projection buffer");
    const std::size_t gaussian_words = device_projection ? 0 : splats.size() * kPackedGaussianFloats;
    const std::size_t pixel_gradient_offset = gaussian_words;
    const std::size_t state_offset = gaussian_words + pixel_gradient_chw.size();
    const std::size_t state_words = retained ? ((height + 1ull) / 2) * 2 * width : 0;
    const std::size_t tile_words_offset = state_offset + state_words + (retained ? pixel_gradient_chw.size() : 0);
    if (tile_words_offset + tile_range_words > UINT32_MAX)
        return fail(error, "Vulkan backward packed data exceeds shader limits");
    std::vector<std::uint32_t> packed(tile_words_offset);
    auto store_float = [&](std::size_t offset, float value) {
        std::uint32_t bits = 0;
        std::memcpy(&bits, &value, sizeof(bits));
        packed[offset] = bits;
    };
    if (!device_projection) for (std::size_t i = 0; i < splats.size(); ++i) {
        const ForwardGaussian &g = splats[i];
        const std::size_t base = i * kPackedGaussianFloats;
        const float values[] = {g.mean_x, g.mean_y, g.conic_a, g.conic_b, g.conic_c,
                                g.depth, g.radius, g.opacity, g.color_r, g.color_g,
                                g.color_b, g.visible ? 1.0f : 0.0f, g.opacity_factor,
                                g.opacity_factor > 0.0f ? g.opacity / g.opacity_factor : 0.0f};
        for (std::size_t k = 0; k < kPackedGaussianFloats; ++k)
            store_float(base + k, values[k]);
    }
    for (std::size_t k = 0; k < pixel_gradient_chw.size(); ++k)
        store_float(pixel_gradient_offset + k, pixel_gradient_chw[k]);
    std::uint32_t total_buckets = 0;
    std::vector<std::uint32_t> tile_words;
    std::vector<std::uint32_t> backward_states;
    if (retained) {
        if (retained->tile_index_offset != tile_range_words ||
            retained->bucket_shift != kRetainedBucketShift ||
            retained->contributors.size() != state_words ||
            retained->image_chw.size() != pixel_gradient_chw.size() ||
            retained->tile_words.size() < tile_range_words ||
            retained->projected.size() != splats.size() ||
            (device_buckets ? device_buckets->size / sizeof(std::uint32_t) : retained->bucket_states.size()) !=
                static_cast<std::size_t>(retained->total_buckets) * kTilePixels * 2u) {
            return fail(error, "retained forward tile or bucket state is invalid");
        }
        const auto &words = retained->tile_words;
        std::size_t pairs = 0, buckets = 0;
        for (std::size_t t = 0; t < tile_range_words; t += 3) {
            const auto count = words[t + 1];
            if (words[t] != pairs || words[t + 2] != buckets || count > splats.size())
                return fail(error, "invalid retained tile range");
            pairs += count;
            buckets += (count + 15ull) >> kRetainedBucketShift;
        }
        if (words.size() != tile_range_words + pairs || buckets != retained->total_buckets ||
            std::any_of(words.begin() + tile_range_words, words.end(),
                        [&](auto id) { return id >= splats.size(); }))
            return fail(error, "invalid retained tile indices");
        std::vector<std::uint32_t> maxima(tile_count);
        for (std::size_t i = 0; i < state_words; ++i) {
            const auto x = (i / 2) % width, y = (i / 2 / width) * 2 + i % 2;
            const auto last = retained->contributors[i] & 0x1ffffu;
            if (y < height) {
                auto &maximum = maxima[(y / 8) * tile_cols + x / 16];
                maximum = std::max(maximum, last);
            }
            if (last == 0x1ffffu || (y >= height ? last != 0 :
                last > words[3 * ((y / 8) * tile_cols + x / 16) + 1]))
                return fail(error, "invalid retained contributor");
        }
        if (maxima != retained->tile_max_contributor)
            return fail(error, "invalid tile contributor maximum");
        std::copy(retained->contributors.begin(), retained->contributors.end(), packed.begin() + state_offset);
        std::memcpy(packed.data() + state_offset + state_words, retained->image_chw.data(),
                    retained->image_chw.size() * sizeof(float));
        if (!device_buckets) backward_states = retained->bucket_states;
    } else {
        tile_words = build_tile_words(
            width, height, splats.size(),
            [&](std::size_t i, float &mean_x, float &mean_y, float &conic_a, float &conic_b,
                float &conic_c, float &opacity) {
                const ForwardGaussian &g = splats[i];
                if (!g.visible) return false;
                mean_x = g.mean_x; mean_y = g.mean_y;
                conic_a = g.conic_a; conic_b = g.conic_b; conic_c = g.conic_c;
                opacity = g.opacity;
                return true;
            }, total_buckets, nullptr, backward_compact_box_mult);
    }
    const auto &ranges = retained ? retained->tile_words : tile_words;
    if (ranges.size() > UINT32_MAX - tile_words_offset)
        return fail(error, "Vulkan backward tile data exceeds shader limits");
    packed.insert(packed.end(), ranges.begin(), ranges.end());
    // Transpose the live tile lists so each gradient has one writer without float atomics.
    const auto work_offset = static_cast<std::uint32_t>(packed.size());
    std::vector<std::uint32_t> cursor(splats.size() + 1);
    auto visit_live = [&](auto emit) {
        for (std::uint32_t tile = 0; tile < tile_count; ++tile) {
            const auto count = ranges[3 * tile + 1];
            const auto live = retained ? retained->tile_max_contributor[tile] : count;
            for (std::uint32_t step = 0; step < live; ++step) {
                const auto id = ranges[tile_range_words + ranges[3 * tile] + count - 1 - step];
                emit(id, tile, step);
            }
        }
    };
    visit_live([&](auto id, auto, auto) { ++cursor[id + 1]; });
    for (std::size_t i = 1; i < cursor.size(); ++i) cursor[i] += cursor[i - 1];
    // Retained gather needs only a partial index, not the tile/step pair.
    const std::size_t job_words = retained ? 1 : 2;
    if (packed.size() + cursor.size() + job_words * cursor.back() > UINT32_MAX)
        return fail(error, "backward work list exceeds shader limits");
    packed.insert(packed.end(), cursor.begin(), cursor.end());
    const auto base = packed.size();
    packed.resize(base + job_words * cursor.back());
    std::uint32_t partial_index = 0;
    visit_live([&](auto id, auto tile, auto step) {
        const auto slot = base + job_words * cursor[id]++;
        if (retained) packed[slot] = partial_index++;
        else {
            packed[slot] = tile;
            packed[slot + 1] = step;
        }
    });
    const auto live_offsets = static_cast<std::uint32_t>(packed.size());
    std::uint32_t live_pairs = 0, live_buckets = 0;
    if (retained) {
        if (packed.size() + tile_count + 1ull > UINT32_MAX)
            return fail(error, "backward queue exceeds shader limits");
        for (auto maximum : retained->tile_max_contributor) {
            packed.push_back(live_pairs);
            live_pairs += maximum;
            live_buckets += (maximum + 15u) >> kRetainedBucketShift;
        }
        packed.push_back(live_pairs);
        if (!live_buckets) {
            gradient.resize(splats.size());
            return true;
        }
    }
    VulkanContext &context = *pipeline.context;
    auto &[input_buffer, output_buffer, retained_buffer] = pipeline.scratch;
    const VkMemoryPropertyFlags host_memory = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                              VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(context.physical_device(), &props);
    // Only pay for a job list if it removes at least half the dispatches.
    const bool compact = retained && live_buckets <= retained->total_buckets / 2 &&
        packed.size() + 2ull * live_buckets <= props.limits.maxStorageBufferRange / 4;
    if (compact) {
        for (std::uint32_t tile = 0; tile < tile_count; ++tile) {
            for (std::uint32_t step = 0; step < retained->tile_max_contributor[tile];
                 step += 1u << kRetainedBucketShift) {
                packed.push_back(tile);
                packed.push_back(step);
            }
        }
    }
    const VkDeviceSize input_size = packed.size() * sizeof(std::uint32_t);
    // Two queue counters, final gradients, then one partial per live pair.
    const VkDeviceSize result_size = (2 + splats.size() * 11) * sizeof(float);
    const VkDeviceSize output_size = result_size + 44ull * live_pairs;
    if (input_size == 0 || splats.empty()) {
        if (splats.empty()) return true;
        return fail(error, "Vulkan backward buffer size is zero");
    }
    if (!device_buckets && backward_states.empty()) backward_states.resize(2);
    const VkDeviceSize retained_size = device_buckets ? device_buckets->size : backward_states.size() * sizeof(std::uint32_t);
    if (std::max({input_size, output_size, retained_size}) > props.limits.maxStorageBufferRange ||
        (splats.size()+127)/128 > props.limits.maxComputeWorkGroupCount[0])
        return fail(error, "backward queue exceeds Vulkan device limits");
    std::uint32_t counters[2]{};
    if (!create_buffer(context, input_size, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, host_memory,
                       input_buffer, error) ||
        !create_buffer(context, output_size, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, host_memory,
                       output_buffer, error) ||
        (!device_buckets && !create_buffer(context, retained_size, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                            host_memory, retained_buffer, error)) ||
        !transfer_buffer(context.device(), output_buffer, counters, sizeof(counters), true, error) ||
        !transfer_buffer(context.device(), input_buffer, packed.data(), input_size, true, error) ||
        (!device_buckets && !transfer_buffer(context.device(), retained_buffer, backward_states.data(),
                                              retained_size, true, error))) {
        return false;
    }

    BackwardPushConstants push{width, height, static_cast<std::uint32_t>(splats.size()),
                               tile_cols, tile_rows, static_cast<std::uint32_t>(tile_words_offset),
                               static_cast<std::uint32_t>(pixel_gradient_offset), kRetainedBucketShift,
                               compact ? 2u : retained ? 1u : 0u, work_offset, background.x, background.y, background.z,
                               live_offsets, retained && !compact ? retained->total_buckets : live_buckets, 0u};
    queued_buckets = push.bucket_count;
    auto gather = push;
    gather.gather = 1;
    const auto groups = retained ? std::clamp(push.bucket_count, 1u, props.limits.maxComputeWorkGroupCount[0])
                                 : (push.gaussian_count + 127u) / 128u;
    VkDescriptorSet set = VK_NULL_HANDLE;
    std::vector<float> values(2 + splats.size() * 11);
    bool ok = allocate_descriptor(pipeline, input_buffer, output_buffer, set, error,
                                  device_buckets ? device_buckets : &retained_buffer,
                                  device_projection ? device_projection : &input_buffer);
    const Dispatch backward{pipeline, set, &push, groups, 1};
    const Dispatch reduce{pipeline, set, &gather, (push.gaussian_count + 127u) / 128u, 1};
    ok = ok && (retained ? submit_compute({backward, reduce}, error) : submit_compute({backward}, error)) &&
        transfer_buffer(context.device(), output_buffer, values.data(), result_size, false, error);
    if (!ok) return false;
    std::memcpy(&processed_buckets, values.data() + 1, sizeof(processed_buckets));
    if (processed_buckets != live_buckets) return fail(error, "incomplete Vulkan backward bucket queue: " +
        std::to_string(processed_buckets) + " of " + std::to_string(live_buckets));

    gradient.resize(splats.size());
    for (std::size_t i = 0; i < gradient.size(); ++i) {
        const float *src = values.data() + 2 + i * 11;
        ProjectedGradient &dst = gradient[i];
        dst.color_r = src[0]; dst.color_g = src[1]; dst.color_b = src[2];
        dst.opacity = src[3]; dst.mean_x = src[4]; dst.mean_y = src[5];
        dst.conic_a = src[6]; dst.conic_b = src[7]; dst.conic_c = src[8];
        dst.abs_x = src[9]; dst.abs_y = src[10];
    }
    return true;
}

VulkanForwardPipeline::~VulkanForwardPipeline() { reset(); }

void VulkanForwardPipeline::reset() noexcept {
    bucket_token_.reset();
    composite_backward.pipeline.reset();
    binning_emit.reset();
    binning.reset();
    composite.reset();
    projection.reset();
    cpu_fallback_ = false;
    backend_status_.clear();
}

bool VulkanForwardPipeline::initialize(VulkanContext &vulkan, std::string &error) {
    reset();
    if (!vulkan.ready()) {
        cpu_fallback_ = true;
        backend_status_ = "CPU reference selected: no Vulkan device is available";
        error = backend_status_;
        return true;
    }
    if (!projection.initialize(vulkan, "forward_project.comp.spv",
                               static_cast<std::uint32_t>(sizeof(CameraPushConstants)), error)) {
        const std::string reason = "CPU reference selected: Vulkan projection setup failed: " + error;
        reset();
        cpu_fallback_ = true;
        backend_status_ = reason;
        error = backend_status_;
        return true;
    }
    if (!binning.initialize(vulkan, "forward_binning.comp.spv",
                            sizeof(BinningPushConstants), error) ||
        !binning_emit.initialize(vulkan, "forward_binning_emit.comp.spv",
                                 sizeof(BinningPushConstants), error)) {
        const std::string reason = "CPU reference selected: Vulkan binning setup failed: " + error;
        reset();
        cpu_fallback_ = true;
        backend_status_ = reason;
        error = reason;
        return true;
    }
    if (!composite.initialize(vulkan, "forward_composite.comp.spv",
                              static_cast<std::uint32_t>(sizeof(CompositePushConstants)), error)) {
        const std::string reason = "CPU reference selected: Vulkan compositing setup failed: " + error;
        reset();
        cpu_fallback_ = true;
        backend_status_ = reason;
        error = reason;
        return true;
    }
    if (!composite_backward.pipeline.initialize(
            vulkan, "forward_composite_backward.comp.spv",
            static_cast<std::uint32_t>(sizeof(BackwardPushConstants)), error)) {
        const std::string reason = "CPU reference selected: Vulkan compositing backward setup failed: " + error;
        reset();
        cpu_fallback_ = true;
        backend_status_ = reason;
        error = reason;
        return true;
    }
    backend_status_ = "Vulkan compute enabled";
    error.clear();
    return true;
}

bool VulkanForwardPipeline::project(const gaussian_cloud &cloud, const camera &cam,
                                    std::vector<ProjectedSplat> &projected,
                                    std::string &error, float depth_scale) {
    return project(cloud, cam, default_sh_degree_, projected, error, depth_scale);
}

bool VulkanForwardPipeline::project(const gaussian_cloud &cloud, const camera &cam, int sh_degree,
                                    std::vector<ProjectedSplat> &projected,
                                    std::string &error, float depth_scale) {
    bucket_token_.reset();
    projected.clear();
    error.clear();
    if (cpu_fallback_ || !projection.context || !projection.context->ready() ||
        projection.pipeline == VK_NULL_HANDLE)
        return fail(error, "Vulkan projection is unavailable; training backward cannot use CPU fallback");
    if (cloud.items.size() > UINT32_MAX ||
        cloud.items.size() > std::numeric_limits<std::size_t>::max() / sizeof(GpuGaussianInput))
        return fail(error, "Gaussian model is too large for Vulkan projection");
    CameraPushConstants camera_push{};
    if (!make_camera_push(cam, cloud.items.size(), camera_push, error)) return false;
    std::vector<GpuGaussianInput> inputs;
    std::vector<std::size_t> order;
    pack_sorted_inputs(cloud, cam, sh_degree, depth_scale, inputs, order);
    const std::size_t count = inputs.size();
    if (count == 0) return true;
    VulkanContext &context = *projection.context;
    auto &input_buffer = projection.scratch[0], &output_buffer = projection.scratch[1];
    const VkMemoryPropertyFlags host_memory = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                              VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    const VkDeviceSize input_size = count * sizeof(GpuGaussianInput);
    const VkDeviceSize output_size = count * sizeof(GpuGaussianProjection);
    if (!create_buffer(context, input_size, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, host_memory,
                       input_buffer, error) ||
        !create_buffer(context, output_size, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, host_memory,
                       output_buffer, error) ||
        !transfer_buffer(context.device(), input_buffer, inputs.data(), input_size, true, error)) {
        return false;
    }
    if (!run_compute(projection, input_buffer, output_buffer, &camera_push,
                     static_cast<std::uint32_t>((count + 63) / 64), 1, error)) {
        return false;
    }
    std::vector<GpuGaussianProjection> gpu(count);
    if (!transfer_buffer(context.device(), output_buffer, gpu.data(), output_size, false, error)) {
        return false;
    }

    projected.reserve(count);
    for (std::size_t sorted_index = 0; sorted_index < count; ++sorted_index) {
        const GpuGaussianProjection &src = gpu[sorted_index];
        ProjectedSplat item;
        item.source_index = order[sorted_index];
        item.value.mean_x = src.mean_conic_a_b[0];
        item.value.mean_y = src.mean_conic_a_b[1];
        item.value.conic_a = src.mean_conic_a_b[2];
        item.value.conic_b = src.mean_conic_a_b[3];
        item.value.conic_c = src.conic_c_depth_radius_opacity[0];
        item.value.depth = src.conic_c_depth_radius_opacity[1];
        item.value.radius = src.conic_c_depth_radius_opacity[2];
        item.value.opacity = src.conic_c_depth_radius_opacity[3];
        item.value.opacity_factor = src.opacity_factor[0];
        item.value.color_r = src.color_visible[0];
        item.value.color_g = src.color_visible[1];
        item.value.color_b = src.color_visible[2];
        item.value.visible = src.color_visible[3] > 0.5f ? 1u : 0u;
        projected.push_back(item);
    }
    return true;
}

bool VulkanForwardPipeline::backward_parameters(
    const gaussian_cloud &cloud, const camera &cam,
    const std::vector<float> &pixel_gradient_chw,
    std::vector<GaussianParameterGradient> &gradient, std::string &error) {
    gradient.clear();
    return backward_parameters(cloud, cam, pixel_gradient_chw, default_sh_degree_, gradient, error);
}

bool VulkanForwardPipeline::backward_parameters(
    const gaussian_cloud &cloud, const camera &cam,
    const std::vector<float> &pixel_gradient_chw, int sh_degree,
    std::vector<GaussianParameterGradient> &gradient, std::string &error) {
    return backward_parameters_impl(cloud, cam, pixel_gradient_chw, sh_degree, nullptr,
                                    gradient, error);
}

bool VulkanForwardPipeline::backward_parameters_retained(
    const gaussian_cloud &cloud, const camera &cam, int sh_degree,
    const VulkanForwardRetainedState &retained,
    const std::vector<float> &pixel_gradient_chw,
    std::vector<GaussianParameterGradient> &gradient, std::string &error) {
    return backward_parameters_impl(cloud, cam, pixel_gradient_chw, sh_degree, &retained,
                                    gradient, error);
}

bool VulkanForwardPipeline::backward_parameters_impl(
    const gaussian_cloud &cloud, const camera &cam,
    const std::vector<float> &pixel_gradient_chw, int sh_degree,
    const VulkanForwardRetainedState *retained,
    std::vector<GaussianParameterGradient> &gradient, std::string &error) {
    gradient.clear();
    std::vector<ProjectedSplat> recomputed;
    std::vector<ProjectedGradient> partials;
    return backward_projected(cloud, cam, pixel_gradient_chw, sh_degree, retained, recomputed, partials, error) &&
           chain_gradients(cloud, cam, sh_degree, retained ? retained->projected : recomputed, partials, gradient, error);
}

bool VulkanForwardPipeline::backward_projected(
    const gaussian_cloud &cloud, const camera &cam,
    const std::vector<float> &pixel_gradient_chw, int sh_degree,
    const VulkanForwardRetainedState *retained, std::vector<ProjectedSplat> &recomputed,
    std::vector<ProjectedGradient> &projected_gradient, std::string &error) {
    if (sh_degree < 0 || sh_degree > 3) {
        return fail(error, "SH degree must be between zero and three");
    }
    default_sh_degree_ = sh_degree;
    const auto &projected = retained ? retained->projected : recomputed;
    if (retained) {
        if (cam.width <= 0 || cam.height <= 0 ||
            retained->width != static_cast<std::uint32_t>(cam.width) ||
            retained->height != static_cast<std::uint32_t>(cam.height) ||
            retained->projected.size() != cloud.items.size() ||
            retained->background.x != clamp_f(cam.background.x, 0.0f, 1.0f) ||
            retained->background.y != clamp_f(cam.background.y, 0.0f, 1.0f) ||
            retained->background.z != clamp_f(cam.background.z, 0.0f, 1.0f)) {
            return fail(error, "retained forward state does not match the camera or model");
        }
        if (retained->bucket_token && retained->bucket_token != bucket_token_)
            return fail(error, "training view expired after another render, projection or pipeline reset");
    } else if (!project(cloud, cam, recomputed, error)) {
        return false;
    }
    if (projected.empty()) {
        const std::size_t pixels = cam.width > 0 && cam.height > 0
            ? static_cast<std::size_t>(cam.width) * static_cast<std::size_t>(cam.height) : 0;
        if (pixels == 0 || pixel_gradient_chw.size() != 3 * pixels)
            return fail(error, "pixel gradient must contain exactly three planar RGB channels");
        projected_gradient.clear();
        return true;
    }
    std::vector<ForwardGaussian> splats;
    splats.reserve(projected.size());
    for (const ProjectedSplat &item : projected) splats.push_back(item.value);
    const vec3 background = v3(clamp_f(cam.background.x, 0.0f, 1.0f),
                               clamp_f(cam.background.y, 0.0f, 1.0f),
                               clamp_f(cam.background.z, 0.0f, 1.0f));
    const std::uint32_t tile_cols = (static_cast<std::uint32_t>(cam.width) + 15u) / 16u;
    const std::uint32_t tile_rows = (static_cast<std::uint32_t>(cam.height) + 7u) / 8u;
    if (!composite_backward.pipeline.context ||
        !composite_backward.run(splats, static_cast<std::uint32_t>(cam.width),
                                static_cast<std::uint32_t>(cam.height), background,
                                pixel_gradient_chw, projected_gradient, error,
                                tile_cols, tile_rows, retained,
                                retained && retained->bucket_token ? &composite.scratch[1] : nullptr,
                                retained && retained->bucket_token ? &projection.scratch[1] : nullptr))
        return false;

    return true;
}

bool VulkanForwardPipeline::chain_gradients(
    const gaussian_cloud &cloud, const camera &cam, int sh_degree,
    const std::vector<ProjectedSplat> &projected, const std::vector<ProjectedGradient> &projected_gradient,
    std::vector<GaussianParameterGradient> &gradient, std::string &error) {
    if (projected.size() != cloud.items.size() || projected_gradient.size() != projected.size() ||
        sh_degree < 0 || sh_degree > 3) return fail(error, "invalid projected gradients");
    CameraPushConstants camera_push{};
    if (!make_camera_push(cam, cloud.items.size(), camera_push, error)) return false;
    gradient.assign(cloud.items.size(), {});
    std::vector<std::uint8_t> seen(cloud.items.size(), 0);
    for (const auto &item : projected) {
        if (item.source_index >= cloud.items.size() || seen[item.source_index]) {
            gradient.clear();
            return fail(error, "projection returned an invalid source Gaussian index");
        }
        seen[item.source_index] = 1;
    }
    auto process_range = [&](std::size_t begin, std::size_t end) {
        for (std::size_t i = begin; i < end; ++i) {
            const std::size_t source = projected[i].source_index;
            const auto &g = projected_gradient[i];
            const bool parameter_signal = g.mean_x || g.mean_y || g.conic_a || g.conic_b || g.conic_c ||
                                          g.color_r || g.color_g || g.color_b || g.opacity;
            using Mask = GaussianParameterGradient::RenderMask;
            gradient[source].render_mask = projected[i].value.visible && parameter_signal
                ? Mask::Active : Mask::Inactive;
            gradient[source].projected_mean_magnitude = std::hypot(
                0.5f * cam.width * g.mean_x, 0.5f * cam.height * g.mean_y);
            gradient[source].projected_mean_abs_magnitude = std::hypot(
                0.5f * cam.width * g.abs_x, 0.5f * cam.height * g.abs_y);
            if (!parameter_signal) continue;
            chain_projection_gradient(read_gaussian_params(cloud, source), camera_push,
                                      projected[i].value, g, sh_degree > 0, gradient[source]);
            chain_sh_gradient(cloud, source, cam, sh_degree, projected[i].value, g, gradient[source]);
        }
    };
    parallel_ranges(projected.size(), process_range, sh_degree > 0);
    error.clear();
    return true;
}

bool VulkanForwardPipeline::run(const gaussian_cloud &cloud, const camera &cam,
                                rgb_image &out, std::string &error, float depth_scale) {
    return run(cloud, cam, default_sh_degree_, out, error, depth_scale);
}

bool VulkanForwardPipeline::run(const gaussian_cloud &cloud, const camera &cam,
                                int sh_degree, rgb_image &out, std::string &error, float depth_scale) {
    if (cpu_fallback_) return render_cloud(cloud, cam, out, error);
    std::vector<float> rendered;
    if (!render_float(cloud, cam, sh_degree, rendered, error, depth_scale)) return false;
    out.width = cam.width;
    out.height = cam.height;
    out.rgb.resize(rendered.size());
    for (std::size_t i = 0; i < rendered.size(); ++i)
        out.rgb[i] = static_cast<unsigned char>(clamp_f(rendered[i], 0.0f, 1.0f) * 255.0f + 0.5f);
    return true;
}

bool VulkanForwardPipeline::render_float(const gaussian_cloud &cloud, const camera &cam,
                                         int sh_degree, std::vector<float> &rgb,
                                         std::string &error, float depth_scale) {
    VulkanForwardRetainedState retained;
    return render_float_retained(cloud, cam, sh_degree, rgb, retained, error, depth_scale);
}

PreparedProjection prepare_projection(const gaussian_cloud &cloud, const camera &cam,
                                      int sh_degree, float depth_scale) {
    PreparedProjection result;
    pack_sorted_inputs(cloud, cam, sh_degree, depth_scale, result.inputs, result.order);
    return result;
}

bool VulkanForwardPipeline::render_float_retained(const gaussian_cloud &cloud, const camera &cam,
                                                  int sh_degree, std::vector<float> &rgb,
                                                  VulkanForwardRetainedState &retained,
                                                  std::string &error, float depth_scale,
                                                  PreparedProjection *prepared) {
    return render_impl(cloud, cam, sh_degree, &rgb, retained, error, depth_scale, prepared);
}

bool VulkanForwardPipeline::render_training_view(const gaussian_cloud &cloud, const camera &cam,
                                                 int sh_degree, VulkanForwardRetainedState &retained,
                                                 std::string &error, float depth_scale, PreparedProjection *prepared) {
    return render_impl(cloud, cam, sh_degree, nullptr, retained, error, depth_scale, prepared);
}

bool VulkanForwardPipeline::render_impl(const gaussian_cloud &cloud, const camera &cam, int sh_degree,
                                        std::vector<float> *rgb, VulkanForwardRetainedState &retained,
                                        std::string &error, float depth_scale, PreparedProjection *prepared) {
    bucket_token_.reset();
    if (sh_degree < 0 || sh_degree > 3) return fail(error, "SH degree must be between zero and three");
    if (cpu_fallback_) return fail(error, "full-precision Vulkan render requires a Vulkan compute device");
    if (rgb) rgb->clear();
    retained = {};
    if (!projection.context || !projection.context->ready() ||
        projection.pipeline == VK_NULL_HANDLE || composite.pipeline == VK_NULL_HANDLE)
        return fail(error, "Vulkan forward pipeline is not initialized");
    VulkanContext &context = *projection.context;
    if (cam.width <= 0 || cam.height <= 0 ||
        static_cast<std::uint64_t>(cam.width) * static_cast<std::uint64_t>(cam.height) >
            std::numeric_limits<std::uint32_t>::max())
        return fail(error, "Vulkan render dimensions are invalid or too large");
    if (cloud.items.size() > UINT32_MAX ||
        cloud.items.size() > std::numeric_limits<std::size_t>::max() / sizeof(GpuGaussianInput))
        return fail(error, "Gaussian model is too large for Vulkan projection");

    const std::size_t pixel_count = static_cast<std::size_t>(cam.width) * cam.height;
    if (rgb) rgb->resize(pixel_count * 3);
    retained.width = static_cast<std::uint32_t>(cam.width);
    retained.height = static_cast<std::uint32_t>(cam.height);
    retained.background = v3(clamp_f(cam.background.x, 0.0f, 1.0f),
                             clamp_f(cam.background.y, 0.0f, 1.0f),
                             clamp_f(cam.background.z, 0.0f, 1.0f));
    retained.compact_box_mult = compact_box_mult;
    retained.tile_cols = (static_cast<std::uint32_t>(cam.width) + 15u) / 16u;
    retained.tile_rows = (static_cast<std::uint32_t>(cam.height) + 7u) / 8u;
    retained.tile_index_offset = retained.tile_cols * retained.tile_rows * 3u;
    retained.total_buckets = 0;
    if (cloud.items.empty()) {
        retained.image_chw.resize(pixel_count * 3);
        const float channels[] = {cam.background.x, cam.background.y, cam.background.z};
        for (std::size_t i = 0; i < pixel_count; ++i)
            for (int c = 0; c < 3; ++c) {
                const float value = clamp_f(channels[c], 0.0f, 1.0f);
                if (rgb) (*rgb)[i * 3 + c] = value;
                retained.image_chw[c * pixel_count + i] = value;
            }
        return true;
    }

    CameraPushConstants camera_push{};
    if (!make_camera_push(cam, cloud.items.size(), camera_push, error)) return false;
    PreparedProjection local;
    if (!prepared) {
        local = prepare_projection(cloud, cam, sh_degree, depth_scale);
        prepared = &local;
    }
    auto &inputs = prepared->inputs;
    const auto &order = prepared->order;
    if (inputs.size() != cloud.items.size() || order.size() != inputs.size())
        return fail(error, "prepared projection does not match model");

    auto &[input_buffer, projected_buffer, scratch] = projection.scratch;
    auto &[tile_buffer, retained_buffer, image_buffer] = composite.scratch;
    const VkMemoryPropertyFlags host_memory = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                              VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    const VkDeviceSize input_size = inputs.size() * sizeof(GpuGaussianInput);
    const VkDeviceSize projected_size = inputs.size() * sizeof(GpuGaussianProjection);
    const VkDeviceSize image_size = pixel_count * 4 * sizeof(float);
    if (!create_buffer(context, input_size, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, host_memory,
                       input_buffer, error) ||
        !create_buffer(context, projected_size, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, host_memory,
                       projected_buffer, error) ||
        !create_buffer(context, image_size, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, host_memory,
                       image_buffer, error) ||
        !transfer_buffer(context.device(), input_buffer, inputs.data(), input_size, true, error)) {
        return false;
    }

    VkDescriptorSet project_set{}, count_set{}, emit_set{}, sort_set{}, composite_set{};
    const std::uint32_t tile_cols = (static_cast<std::uint32_t>(cam.width) + 15u) / 16u;
    const std::uint32_t tile_rows = (static_cast<std::uint32_t>(cam.height) + 7u) / 8u;
    const std::uint32_t tile_count = tile_cols * tile_rows;
    BinningPushConstants bins{static_cast<std::uint32_t>(inputs.size()), tile_cols, tile_rows,
                              retained.width, retained.height, 0u, compact_box_mult};
    const auto groups = static_cast<std::uint32_t>((inputs.size() + 63) / 64);
    std::vector<std::uint32_t> tile_words(3ull * tile_count);
    const auto header_size = tile_words.size() * sizeof(std::uint32_t);
    if (!create_buffer(context, header_size, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, host_memory, scratch, error) ||
        !transfer_buffer(context.device(), scratch, tile_words.data(), header_size, true, error) ||
        !allocate_descriptor(projection, input_buffer, projected_buffer, project_set, error) ||
        !allocate_descriptor(binning, projected_buffer, scratch, count_set, error) ||
        !submit_compute({{projection, project_set, &camera_push, groups, 1},
                         {binning, count_set, &bins, groups, 1}}, error) ||
        !transfer_buffer(context.device(), scratch, tile_words.data(), header_size, false, error)) {
        return false;
    }
    std::uint64_t pairs = 0, buckets = 0;
    for (std::size_t t = 0; t < tile_words.size(); t += 3) {
        const auto count = tile_words[t + 1];
        tile_words[t] = static_cast<std::uint32_t>(pairs);
        tile_words[t + 1] = 0;
        tile_words[t + 2] = static_cast<std::uint32_t>(buckets);
        pairs += count;
        buckets += (count + 15ull) >> kRetainedBucketShift;
    }
    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(context.physical_device(), &props);
    const auto tile_size = header_size + pairs * sizeof(std::uint32_t);
    if (tile_size > props.limits.maxStorageBufferRange ||
        buckets * kTilePixels * 8u > props.limits.maxStorageBufferRange) {
        return fail(error, "compact tile buffers exceed Vulkan storage range");
    }
    const auto total_buckets = static_cast<std::uint32_t>(buckets);
    const VkDeviceSize retained_size = static_cast<VkDeviceSize>(total_buckets) *
                                       kTilePixels * sizeof(std::uint32_t) * 2u;
    const VkDeviceSize retained_allocation = std::max<VkDeviceSize>(retained_size, 8);
    bins.emit = 1;
    tile_words.resize(tile_words.size() + pairs);
    if (!create_buffer(context, std::max<VkDeviceSize>(4, pairs * 4), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                       host_memory, scratch, error) ||
        !create_buffer(context, tile_size, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, host_memory,
                       tile_buffer, error) ||
        !create_buffer(context, retained_allocation, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                       rgb ? host_memory : VkMemoryPropertyFlags(VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT),
                       retained_buffer, error) ||
        !transfer_buffer(context.device(), tile_buffer, tile_words.data(), header_size, true, error) ||
        !allocate_descriptor(binning, projected_buffer, tile_buffer, emit_set, error) ||
        !allocate_descriptor(binning_emit, tile_buffer, scratch, sort_set, error) ||
        !allocate_descriptor(composite, projected_buffer, image_buffer, composite_set, error,
                             &tile_buffer, &retained_buffer)) {
        return false;
    }
    CompositePushConstants composite_push{
        static_cast<std::uint32_t>(cam.width), static_cast<std::uint32_t>(cam.height),
        static_cast<std::uint32_t>(inputs.size()), tile_cols, tile_rows, tile_cols * tile_rows * 3u,
        kRetainedBucketShift, clamp_f(cam.background.x, 0.0f, 1.0f),
        clamp_f(cam.background.y, 0.0f, 1.0f), clamp_f(cam.background.z, 0.0f, 1.0f)};
    std::vector<GpuGaussianProjection> projected(inputs.size());
    // The preceding projection fence made this buffer host-readable. The three
    // following passes only read it, so unpack it while they run.
    auto unpack = [&] {
        if (!transfer_buffer(context.device(), projected_buffer, projected.data(), projected_size, false, error))
            return false;
        retained.projected.clear();
        retained.projected.reserve(projected.size());
        for (std::size_t sorted_index = 0; sorted_index < projected.size(); ++sorted_index) {
            const GpuGaussianProjection &src = projected[sorted_index];
            ProjectedSplat item;
            item.source_index = order[sorted_index];
            item.value.mean_x = src.mean_conic_a_b[0];
            item.value.mean_y = src.mean_conic_a_b[1];
            item.value.conic_a = src.mean_conic_a_b[2];
            item.value.conic_b = src.mean_conic_a_b[3];
            item.value.conic_c = src.conic_c_depth_radius_opacity[0];
            item.value.depth = src.conic_c_depth_radius_opacity[1];
            item.value.radius = src.conic_c_depth_radius_opacity[2];
            item.value.opacity = src.conic_c_depth_radius_opacity[3];
            item.value.opacity_factor = src.opacity_factor[0];
            item.value.color_r = src.color_visible[0];
            item.value.color_g = src.color_visible[1];
            item.value.color_b = src.color_visible[2];
            item.value.visible = src.color_visible[3] > 0.5f ? 1u : 0u;
            retained.projected.push_back(item);
        }
        return true;
    };
    if (!submit_compute({{binning, emit_set, &bins, groups, 1},
                         {binning_emit, sort_set, &bins, tile_cols, tile_rows},
                         {composite, composite_set, &composite_push, tile_cols, tile_rows}}, error,
                        &retained_buffer, nullptr, unpack) ||
        !transfer_buffer(context.device(), tile_buffer, tile_words.data(), tile_size, false, error)) {
        return false;
    }

    std::vector<float> pixels(pixel_count * 4);
    std::vector<std::uint32_t> retained_states(
        rgb ? static_cast<std::size_t>(retained_size / sizeof(std::uint32_t)) : 0);
    if (!transfer_buffer(context.device(), image_buffer, pixels.data(), image_size, false, error) ||
        (retained_states.size() != 0 &&
         !transfer_buffer(context.device(), retained_buffer, retained_states.data(),
                          retained_size, false, error))) {
        return false;
    }
    if (rgb) {
        for (std::size_t i = 0; i < pixel_count; ++i)
            for (int c = 0; c < 3; ++c)
                (*rgb)[i * 3 + c] = pixels[i * 4 + c];
    } else if (total_buckets) {
        retained.bucket_token = bucket_token_ = std::make_shared<const int>(0);
    }
    retained.tile_max_contributor.assign(tile_count, 0u);
    retained.contributors.assign((cam.height + 1u) / 2u * 2ull * cam.width, 0u);
    retained.image_chw.resize(pixel_count * 3);
    // Single pass over pixels to populate contributors, tile maxima, and planar image_chw.
    for (std::size_t i = 0; i < pixel_count; ++i) {
        const auto y = i / cam.width;
        const auto x = i % cam.width;
        auto &word = retained.contributors[2 * ((y / 2) * cam.width + x) + y % 2];
        std::memcpy(&word, &pixels[4 * i + 3], sizeof(word));
        auto &maximum = retained.tile_max_contributor[(y / 8) * tile_cols + x / 16];
        const auto count = word & 0x1ffffu;
        maximum = std::max(maximum, count);
        if (count == 0x1ffffu) return fail(error, "pixel contributor overflow");
        const std::size_t src = i * 4;
        retained.image_chw[i] = pixels[src];
        retained.image_chw[pixel_count + i] = pixels[src + 1];
        retained.image_chw[2 * pixel_count + i] = pixels[src + 2];
    }
    retained.bucket_states = std::move(retained_states);
    retained.tile_words = std::move(tile_words);
    retained.total_buckets = total_buckets;
    return true;
}

} // namespace instantgs
