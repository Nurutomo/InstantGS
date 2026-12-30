#ifndef INSTANTGS_TRAIN_VULKAN_FORWARD_HPP
#define INSTANTGS_TRAIN_VULKAN_FORWARD_HPP

#include "renderer.hpp"
#include "adam.hpp"
#include "vulkan_context.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <memory>
#include <vector>

namespace instantgs {

// Per-Gaussian values computed by the Vulkan projection stage for one camera.
struct ForwardGaussian {
    float mean_x = 0.0f, mean_y = 0.0f;   // pixel coordinates
    float conic_a = 0.0f, conic_b = 0.0f, conic_c = 0.0f;
    float depth = 0.0f;
    float radius = 0.0f;
    float color_r = 0.0f, color_g = 0.0f, color_b = 0.0f;
    float opacity = 0.0f; // projected opacity after determinant compensation
    std::uint32_t visible = 0;
    float opacity_factor = 1.0f; // sqrt(unfiltered determinant / filtered determinant)
};

struct ComputeBuffer {
    VkBuffer handle = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkDeviceSize size = 0, capacity = 0, allocation_bytes = 0;
    bool local = false;
    VkBufferUsageFlags usage = 0;
    VkMemoryPropertyFlags properties = 0;
};

struct VulkanComputePipeline {
    // Dispatches are synchronous; these allocations are idle before each reuse.
    std::array<ComputeBuffer, 3> scratch{};
    std::vector<ComputeBuffer> resident;
    VkFence fence = VK_NULL_HANDLE;
    VkCommandPool command_pool = VK_NULL_HANDLE;
    VkCommandBuffer command = VK_NULL_HANDLE;
    VulkanContext *context = nullptr;
    VkPipeline pipeline = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkDescriptorSetLayout set_layout = VK_NULL_HANDLE;
    VkDescriptorPool descriptor_pool = VK_NULL_HANDLE;
    VkShaderModule shader = VK_NULL_HANDLE;
    std::uint32_t push_constant_size = 0;
    std::uint32_t descriptor_binding_count = 0;

    VulkanComputePipeline() = default;
    ~VulkanComputePipeline();
    VulkanComputePipeline(const VulkanComputePipeline &) = delete;
    VulkanComputePipeline &operator=(const VulkanComputePipeline &) = delete;

    bool initialize(VulkanContext &context, const std::string &shader_path,
                    std::uint32_t push_size, std::string &error);
    void reset() noexcept;
};

bool dispatch_words(VulkanComputePipeline &pipeline, std::vector<std::uint32_t> &input,
                    std::vector<std::uint32_t> &output, const void *push,
                    std::uint32_t groups, std::string &error, std::uint32_t channels = 1);

bool dispatch_resident(VulkanComputePipeline &pipeline, std::size_t batch_index,
                       std::vector<std::uint32_t> &input, const std::vector<std::uint32_t> *seed,
                       std::vector<std::uint32_t> &output, bool write_second, const void *push,
                       std::uint32_t groups, std::uint32_t channels, std::string &error, bool &unavailable, bool compact);
void release_resident(VulkanComputePipeline &pipeline, std::size_t keep_batches = 0);

struct ProjectedSplat {
    std::size_t source_index = 0;
    ForwardGaussian value;
};

struct VulkanForwardRetainedState {
    std::uint32_t width = 0, height = 0;
    std::uint32_t tile_cols = 0, tile_rows = 0;
    std::uint32_t tile_index_offset = 0;
    std::uint32_t bucket_shift = 4;
    std::vector<ProjectedSplat> projected;
    std::vector<std::uint32_t> tile_words;
    // Upstream-compatible uint2 bucket state: half T + half R in word 0, half G/B in word 1.
    std::vector<std::uint32_t> bucket_states;
    // Training views borrow the pipeline's buckets and projections until its next render or project call.
    std::shared_ptr<const int> bucket_token;
    // Vertical pixel pairs, low 17 bits: last blend ordinal, high 15: positive half T.
    std::vector<std::uint32_t> contributors;
    std::vector<std::uint32_t> tile_max_contributor;
    std::vector<float> image_chw;
    std::uint32_t total_buckets = 0;
    float compact_box_mult = 1.0f;
    vec3 background{};
};

struct ProjectedGradient {
    float abs_x = 0.0f, abs_y = 0.0f;
    float color_r = 0.0f, color_g = 0.0f, color_b = 0.0f;
    float opacity = 0.0f;
    float mean_x = 0.0f, mean_y = 0.0f;
    float conic_a = 0.0f, conic_b = 0.0f, conic_c = 0.0f;
};

struct VulkanCompositeBackward {
    std::uint32_t processed_buckets = 0, queued_buckets = 0;
    VulkanComputePipeline pipeline;
    bool initialize(VulkanContext &context, std::string &error);
    bool run(const std::vector<ForwardGaussian> &splats, std::uint32_t width,
             std::uint32_t height, vec3 background, const std::vector<float> &pixel_gradient_chw,
             std::vector<ProjectedGradient> &gradient, std::string &error);
    bool run(const std::vector<ForwardGaussian> &splats, std::uint32_t width,
             std::uint32_t height, vec3 background, const std::vector<float> &pixel_gradient_chw,
             std::vector<ProjectedGradient> &gradient, std::string &error,
             std::uint32_t tile_cols, std::uint32_t tile_rows,
             const VulkanForwardRetainedState *retained = nullptr,
             const ComputeBuffer *device_buckets = nullptr, const ComputeBuffer *device_projection = nullptr);
    bool run_retained(const std::vector<ForwardGaussian> &splats, std::uint32_t width,
                      std::uint32_t height, vec3 background,
                      const std::vector<float> &pixel_gradient_chw,
                      const VulkanForwardRetainedState &retained,
                      std::vector<ProjectedGradient> &gradient, std::string &error);
};

struct GpuGaussianInput {
    float position_opacity[4];
    float dc_scale_x[4];
    float scale_yz[4];
    float rotation_wxyz[4];
    float color_override[4]; // activated RGB + flag (SH degree > 0)
};

struct PreparedProjection {
    std::vector<GpuGaussianInput> inputs;
    std::vector<std::size_t> order;
};

PreparedProjection prepare_projection(const gaussian_cloud &cloud, const camera &cam,
                                      int sh_degree, float depth_scale);

struct VulkanForwardPipeline {
    float compact_box_mult = 1.0f;
    bool backward_projected(const gaussian_cloud &cloud, const camera &cam,
                            const std::vector<float> &pixel_gradient_chw, int sh_degree,
                            const VulkanForwardRetainedState *retained,
                            std::vector<ProjectedSplat> &recomputed,
                            std::vector<ProjectedGradient> &projected_gradient, std::string &error);
    static bool chain_gradients(const gaussian_cloud &cloud, const camera &cam, int sh_degree,
                                const std::vector<ProjectedSplat> &projected,
                                const std::vector<ProjectedGradient> &projected_gradient,
                                std::vector<GaussianParameterGradient> &gradient, std::string &error);
    bool backward_parameters_impl(const gaussian_cloud &cloud, const camera &cam,
                                  const std::vector<float> &pixel_gradient_chw, int sh_degree,
                                  const VulkanForwardRetainedState *retained,
                                  std::vector<GaussianParameterGradient> &gradient,
                                  std::string &error);
    VulkanComputePipeline projection;
    VulkanComputePipeline composite;
    VulkanComputePipeline binning;
    VulkanComputePipeline binning_emit;
    VulkanCompositeBackward composite_backward;
    bool cpu_fallback_ = false;
    int default_sh_degree_ = 0;
    std::string backend_status_;

    VulkanForwardPipeline() = default;
    ~VulkanForwardPipeline();
    VulkanForwardPipeline(const VulkanForwardPipeline &) = delete;
    VulkanForwardPipeline &operator=(const VulkanForwardPipeline &) = delete;

    bool initialize(VulkanContext &context, std::string &error);
    void reset() noexcept;
    bool using_cpu_fallback() const noexcept { return cpu_fallback_; }
    const std::string &backend_status() const noexcept { return backend_status_; }

    bool run(const gaussian_cloud &cloud, const camera &cam, rgb_image &out,
             std::string &error, float depth_scale = 1.0f);
    bool run(const gaussian_cloud &cloud, const camera &cam, int sh_degree, rgb_image &out,
             std::string &error, float depth_scale = 1.0f);
    bool render_float(const gaussian_cloud &cloud, const camera &cam, int sh_degree,
                      std::vector<float> &rgb, std::string &error,
                      float depth_scale = 1.0f);
    bool render_training_view(const gaussian_cloud &cloud, const camera &cam, int sh_degree,
                              VulkanForwardRetainedState &retained, std::string &error,
                              float depth_scale, PreparedProjection *prepared);
private:
    std::shared_ptr<const int> bucket_token_;
    bool render_impl(const gaussian_cloud &cloud, const camera &cam, int sh_degree,
                     std::vector<float> *rgb, VulkanForwardRetainedState &retained,
                     std::string &error, float depth_scale, PreparedProjection *prepared);
public:
    bool render_float_retained(const gaussian_cloud &cloud, const camera &cam, int sh_degree,
                               std::vector<float> &rgb, VulkanForwardRetainedState &retained,
                               std::string &error, float depth_scale = 1.0f,
                               PreparedProjection *prepared = nullptr);
    bool project(const gaussian_cloud &cloud, const camera &cam,
                 std::vector<ProjectedSplat> &projected, std::string &error,
                 float depth_scale = 1.0f);
    bool project(const gaussian_cloud &cloud, const camera &cam, int sh_degree,
                 std::vector<ProjectedSplat> &projected, std::string &error,
                 float depth_scale = 1.0f);
    bool backward_parameters(const gaussian_cloud &cloud, const camera &cam,
                             const std::vector<float> &pixel_gradient_chw,
                             std::vector<GaussianParameterGradient> &gradient,
                             std::string &error);
    bool backward_parameters(const gaussian_cloud &cloud, const camera &cam,
                             const std::vector<float> &pixel_gradient_chw, int sh_degree,
                             std::vector<GaussianParameterGradient> &gradient,
                             std::string &error);
    bool backward_parameters_retained(const gaussian_cloud &cloud, const camera &cam, int sh_degree,
                                      const VulkanForwardRetainedState &retained,
                                      const std::vector<float> &pixel_gradient_chw,
                                      std::vector<GaussianParameterGradient> &gradient,
                                      std::string &error);
};

} // namespace instantgs

#endif
