#pragma once
#include <functional>
#include <vector>
#include "graphics.h"
#include "handover.h"

namespace igs {

struct FrameTiming {
    double render_ms = -1;
    uint64_t frame = 0;
};

using RenderFn = std::function<void(const SharedImage& target, int width, int height, RenderQueue& queue)>;
using OverlayFn = std::function<void(VkCommandBuffer cb)>;
// Called after the render's host work and before the frame is read (deferred pair count: waits, redraws on overflow).
// Returns true when it enqueued more work for the frame (a redraw).
using ResolveFn = std::function<bool()>;

// A window frame between its split steps (begin, acquire_record, submit, present).
struct WinFrame {
    uint64_t frame = 0;
    int slot = 0;
    uint32_t image = 0;
    bool out_of_date = false;
    uint64_t ready = 0;
};

class Presenter {
public:
    // The swapchain on surface at (width, height), in FIFO order (vertical sync).
    void init_window(VkCore& vk, VkSurfaceKHR surface, int width, int height);
    void destroy();

    // Begin N+1 before submitting N so its render overlaps the deferred count check.
    // Acquire waits for the old slot fence before recording new commands.
    void begin(WinFrame& f, const RenderFn& render);
    void acquire_record(WinFrame& f, const OverlayFn& overlay, const GraphicsFrame& draw);
    void submit(WinFrame& f, const ResolveFn& resolve);      // the renderer's resolve, then the copy's submit
    bool present(WinFrame& f);                               // false: out of date or suboptimal (resize)
    void drain();   // waits for every frame in flight
    bool resize(int width, int height);     // false: nothing changed, the window is minimized

    const FrameTiming& last_timing() const { return last_; }
    int width() const { return width_; }
    int height() const { return height_; }
    VkRenderPass render_pass() const { return render_pass_; }

private:
    VkCore* vk_ = nullptr;
    VkSurfaceKHR surface_ = VK_NULL_HANDLE;
    VkFormat format_ = VK_FORMAT_UNDEFINED;
    VkSwapchainKHR swapchain_ = VK_NULL_HANDLE;
    std::vector<VkImage> images_;
    std::vector<VkImageView> views_;
    std::vector<VkFramebuffer> framebuffers_;
    std::vector<VkSemaphore> render_done_;   // per swapchain image
    VkRenderPass render_pass_ = VK_NULL_HANDLE;

    GraphicsTarget graphics_target_;
    void record_scene(VkCommandBuffer cb, const WinFrame& f, VkImage target, const GraphicsFrame& draw);

    SharedImage shared_[kFrames];
    RenderQueue renders_;
    int width_ = 0, height_ = 0;

    struct Slot {
        VkCommandBuffer cb = VK_NULL_HANDLE;
        VkFence fence = VK_NULL_HANDLE;
        VkSemaphore acquired = VK_NULL_HANDLE;
        bool pending = false;
        bool rendered = false;
        uint64_t frame = 0;
    };
    Slot slots_[kFrames];
    uint64_t frame_ = 0;  // of the last begin; the first frame is 1
    FrameTiming last_;

    void create_frames();
    void create_swapchain(int width, int height);
    void destroy_swapchain();
    // Waits the slot's fence and harvests its timings.
    void retire(Slot& s);
    void record_copy(VkCommandBuffer cb, int slot, VkImage target);
};

}  // namespace igs
