#include "renderer.h"
#include <cmath>
#include <cstring>
#include <vector>
#include "common/transfers.h"
#include "rasterizer/rasterizer.h"
#include "sh_rest_codes.h"

namespace {

using CudaRasterizer::Rasterizer;
using instantgs::Buffer;
using instantgs::Stream;

constexpr auto kVariant = FORWARD::Variant::kRender;
constexpr uint32_t kPixelThreads = 256;  // local_size_x of expand_rgba8.comp and adjust_scale.comp.

struct Kernel {
    VkDevice device;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;

    Kernel(VkDevice device, const char* name, uint32_t push_bytes) : device(device) {
        const igs::Shader shader(device, name);
        const VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT, 0, push_bytes};
        VkPipelineLayoutCreateInfo li{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        li.pushConstantRangeCount = 1;
        li.pPushConstantRanges = &range;
        igs::vk_check(vkCreatePipelineLayout(device, &li, nullptr, &layout), "vkCreatePipelineLayout");
        VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        ci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        ci.stage.module = shader.module;
        ci.stage.pName = "main";
        ci.layout = layout;
        igs::vk_check(vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &ci, nullptr, &pipeline),
                      "vkCreateComputePipelines");
    }
    ~Kernel() {
        vkDestroyPipeline(device, pipeline, nullptr);
        vkDestroyPipelineLayout(device, layout, nullptr);
    }

    template <class Push>
    void run(VkCommandBuffer cb, const Push& push, uint32_t x, uint32_t y) const {
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
        vkCmdPushConstants(cb, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(Push), &push);
        vkCmdDispatch(cb, x, y, 1);
    }
};

struct ExpandPush {
    VkDeviceAddress rgb, rgba;
    uint32_t pitch, W, H;
};

struct ScalePush {
    VkDeviceAddress source, result;
    uint32_t count;
    float delta;
};

}  // namespace

namespace igs {

struct Renderer::State {
    const instantgs::Gpu& gpu = instantgs::currentGpu();
    Stream& stream = instantgs::currentStream();
    std::shared_ptr<instantgs::StorageTensors> model = std::make_shared<instantgs::StorageTensors>();
    instantgs::ForwardScratch scratch{model};
    Kernel expand_rgba8{gpu.device, "expand_rgba8.comp.spv", sizeof(ExpandPush)};
    Kernel adjust_scale{gpu.device, "adjust_scale.comp.spv", sizeof(ScalePush)};

    int degree = 0;
    const ModelFolder* folder = nullptr;
    Buffer rgb;
    Buffer own_scale;
    float display_scale = 1;

    struct Pending {
        int slot = 0;
        uint64_t drawn = 0;
        RenderQueue* queue = nullptr;
        VkDeviceAddress rgba = 0;
        uint32_t pitch = 0;
        int w = 0, h = 0;
        IgsCamera cam{};
        float scale = 1;
    };
    static constexpr int kMaxPending = 2;
    Pending pending[kMaxPending];
    int n_pending = 0;
    struct Slot {
        instantgs::RecordedFrame frame;
        VkCommandBuffer expand_commands = VK_NULL_HANDLE, scale_commands = VK_NULL_HANDLE;
    };
    Slot slots[kMaxPending];
    int next_slot = 0;

    static uint32_t ring_slot(int slot) { return CudaRasterizer::kRenderSlot + 1 + slot; }

    void expand(const Pending& p);
    void set_scale(const Pending& p);
    void draw(Pending& p);
    ~State() {
        stream.waitIdle();
        for (Slot& s : slots)
            for (VkCommandBuffer cb : {s.frame.list, s.expand_commands, s.scale_commands})
                if (cb) vkFreeCommandBuffers(gpu.device, gpu.pool, 1, &cb);
        for (Buffer* buffer : {&rgb, &own_scale})
            instantgs::deviceHeap().give(gpu, *buffer);
    }
};

Renderer::~Renderer() = default;

Renderer::Renderer(const ModelFolder& model, const PlyGaussians& g, int device) {
    request_device(device);
    state_ = std::make_unique<State>();
    auto* r = state_.get();
    r->degree = g.sh_degree;
    r->folder = &model;
    for (State::Slot& s : r->slots)
        for (auto* cb : {&s.expand_commands, &s.scale_commands}) *cb = instantgs::makeCommands(r->gpu, r->gpu.pool);

    const size_t P = (size_t)g.count;
    if (!P) return;
    const auto sh = sh_rest_records(g);
    std::vector<float> pos_opacity(4 * P);
    for (size_t i = 0; i < P; ++i) {
        std::memcpy(&pos_opacity[4 * i], &g.xyz[3 * i], 3 * sizeof(float));
        pos_opacity[4 * i + 3] = g.opacity[i];
    }
    const struct { STORAGE::StorageTensor slot; const void* data; size_t bytes; } sources[] = {
        {STORAGE::kPosOpacity, pos_opacity.data(), 4 * P * sizeof(float)},
        {STORAGE::kRotation, g.rotation.data(), 4 * P * sizeof(float)},
        {STORAGE::kScale, g.scale.data(), 3 * P * sizeof(float)},
        {STORAGE::kDc, g.f_dc.data(), 3 * P * sizeof(float)}, {STORAGE::kRest, sh.data(), sh.size()}};
    for (const auto& [slot, data, bytes] : sources) {
        const auto buffer = r->model->copies[0][slot] = instantgs::sharedBuffer(r->gpu, bytes);
        instantgs::upload(*buffer, data, bytes);
    }
    r->model->P = (uint32_t)P;
    CudaRasterizer::computeBlockBounds(r->scratch, r->model);
}

void Renderer::State::expand(const Pending& p) {
    const VkCommandBuffer cb = slots[p.slot].expand_commands;
    instantgs::beginCommands(cb);
    const uint32_t W = p.w, H = p.h;
    if (!model->P) {  // One value for every channel: the background is black or white.
        const uint32_t level = std::lround(255 * folder->background[0]);
        vkCmdFillBuffer(cb, rgb.buffer, 0, VK_WHOLE_SIZE, 0x01010101u * level);
        Stream::barrier(cb);
    }
    expand_rgba8.run(cb, ExpandPush{rgb.address, p.rgba, p.pitch, W, H}, igs::blocksFor(W, kPixelThreads), H);
    Stream::barrier(cb);
    Stream::hostBarrier(cb);
    vk_check(vkEndCommandBuffer(cb), "vkEndCommandBuffer");
    p.queue->commands.push_back(cb);
}

void Renderer::State::set_scale(const Pending& p) {
    if (p.scale == display_scale) return;
    display_scale = p.scale;
    const Buffer& drawn = *model->copies[0][STORAGE::kScale];
    const bool first = !own_scale.buffer;
    if (first) own_scale = instantgs::deviceHeap().make(gpu, drawn.size);
    const VkCommandBuffer cb = slots[p.slot].scale_commands;
    instantgs::beginCommands(cb);
    Stream::barrier(cb);
    const VkBufferCopy region{0, 0, drawn.size};
    if (first) vkCmdCopyBuffer(cb, drawn.buffer, own_scale.buffer, 1, &region);
    Stream::barrier(cb);
    const uint32_t count = 3 * model->P, groups = igs::blocksFor(count, kPixelThreads), row = igs::kDispatchRow;
    adjust_scale.run(cb, ScalePush{own_scale.address, drawn.address, count, std::log(p.scale)},
                     std::min(groups, row), igs::blocksFor(groups, row));
    Stream::barrier(cb);
    CudaRasterizer::computeBlockBounds(scratch, model->P, ring_slot(p.slot), cb);
    Stream::barrier(cb);
    vk_check(vkEndCommandBuffer(cb), "vkEndCommandBuffer");
    p.queue->commands.push_back(cb);
}

void Renderer::State::draw(Pending& p) {
    if (model->P) {
        const auto frame = instantgs::frameOf(p.w, p.h, 1);
        scratch.growRooms(scratch.leastRooms(model->P, frame.tiles));
        set_scale(p);
        const CudaRasterizer::Cameras cams{
            1, p.cam.view, p.cam.campos, &p.cam.tan_fovx, &p.cam.tan_fovy, {}, (float)folder->cameras_extent};
        const CudaRasterizer::ImageSettings image{p.w, p.h, folder->background.data()};
        igs::Iteration block{};
        Rasterizer::describe(scratch, cams, {(int)model->P, degree, (float)folder->compact_box_mult}, image, block);
        block.pair_slot = ring_slot(p.slot);
        setAddress(block.cams[0].gt_lo, block.cams[0].gt_hi, rgb.address);
        p.queue->commands.push_back(
            CudaRasterizer::recordFrame(scratch, slots[p.slot].frame, ring_slot(p.slot), block, kVariant));
    }
    expand(p);
    p.drawn = stream.submitted + 1;
}

void Renderer::render(const SharedImage& target, int width, int height, RenderQueue& queue, const IgsCamera& camera,
                      float scale) {
    auto* r = state_.get();
    if (const size_t bytes = (3 * (size_t)width * height + 3) & ~size_t{3}; r->rgb.size < bytes) {
        r->stream.synchronize();
        instantgs::deviceHeap().give(r->gpu, r->rgb);
        r->rgb = instantgs::deviceHeap().make(r->gpu, bytes);
    }
    if (r->model->P) {
        CudaRasterizer::prepareRender(r->scratch, instantgs::frameOf(width, height, 1), kVariant);
        r->scratch.render_variant = kVariant;
    }
    State::Pending p{r->next_slot, 0, &queue, target.address, (uint32_t)target.pitch, width, height, camera, scale};
    r->next_slot = (r->next_slot + 1) % State::kMaxPending;
    r->draw(p);
    r->pending[r->n_pending++] = p;
}

bool Renderer::resolve() {
    auto* r = state_.get();
    if (!r->n_pending) return false;
    auto p = r->pending[0];
    if (--r->n_pending) r->pending[0] = r->pending[1];
    for (bool redrawn = false;; redrawn = true) {
        r->stream.waitFor(p.drawn);
        if (!r->model->P) return false;
        if (!r->scratch.consumeDraw(r->scratch.pairCount(r->ring_slot(p.slot)), instantgs::frameOf(p.w, p.h, 1),
                                  r->model->P))
            return redrawn;
        r->stream.synchronize();
        r->draw(p);
        p.queue->signal();
    }
}
}  // namespace igs
