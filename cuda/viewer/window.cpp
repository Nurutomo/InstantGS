#include "window.h"
#include <GLFW/glfw3.h>
#include <algorithm>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <functional>
#include <stdexcept>
#include "presenter.h"
#include "ui.h"
#include "common/platform.h"
#ifdef _WIN32
#include <imm.h>
#endif

namespace igs {
namespace {

// Register before ImGui so its backend chains the callbacks. Cache window geometry
// and cursor coordinates here to avoid per-frame window server queries.
struct Input {
    int w = 0, h = 0, fbw = 0, fbh = 0;
    int saved_x = 0, saved_y = 0, saved_w = 0, saved_h = 0;
    double x = 0, y = 0, wheel = 0;
    double last_x = 0, last_y = 0;
    bool dirty = true, resize = false, looking = false;
    std::vector<int> keys;
    std::function<void()> redraw;
    std::exception_ptr error;

    static Input& event(GLFWwindow* window) {
        auto& state = *static_cast<Input*>(glfwGetWindowUserPointer(window));
        state.dirty = true;
        return state;
    }

    void init(GLFWwindow* window) {
        glfwGetWindowSize(window, &w, &h);
        glfwGetFramebufferSize(window, &fbw, &fbh);
        glfwGetCursorPos(window, &x, &y);
        glfwSetWindowUserPointer(window, this);
        glfwSetWindowSizeCallback(window, [](GLFWwindow* win, int w, int h) {
            auto& i = event(win);
            i.w = w;
            i.h = h;
        });
        glfwSetFramebufferSizeCallback(window, [](GLFWwindow* win, int w, int h) {
            auto& i = event(win);
            i.fbw = w;
            i.fbh = h;
            i.resize = true;
        });
        glfwSetCursorPosCallback(window, [](GLFWwindow* win, double x, double y) {
            auto& i = event(win);
            i.x = x;
            i.y = y;
        });
        glfwSetKeyCallback(window, [](GLFWwindow* win, int key, int, int action, int mods) {
            auto& i = event(win);
            const int chord = GLFW_MOD_CONTROL | GLFW_MOD_ALT | GLFW_MOD_SUPER;
            if (action == GLFW_PRESS && !(mods & chord)) i.keys.push_back(key);
        });
        glfwSetScrollCallback(window, [](GLFWwindow* win, double, double dy) { event(win).wheel += dy; });
        glfwSetMouseButtonCallback(window, [](GLFWwindow* win, int, int, int) { event(win); });
        glfwSetWindowFocusCallback(window, [](GLFWwindow* win, int) { event(win); });
        glfwSetCursorEnterCallback(window, [](GLFWwindow* win, int) { event(win); });
#ifdef _WIN32
        // Windows keeps glfwPollEvents busy while a border is dragged. An exception must not cross its C code.
        glfwSetWindowRefreshCallback(window, [](GLFWwindow* win) {
            auto& i = event(win);
            if (!i.redraw || !i.drawable() || i.error) return;
            try {
                i.redraw();
            } catch (...) {
                i.error = std::current_exception();
            }
        });
#endif
    }

    void poll() {
        keep_pointer();
        glfwPollEvents();
        if (error) std::rethrow_exception(error);
    }

    void keep_pointer() {
        last_x = x;
        last_y = y;
    }

    void fullscreen(GLFWwindow* window) {
        if (glfwGetWindowMonitor(window)) {
            glfwSetWindowMonitor(window, nullptr, saved_x, saved_y, saved_w, saved_h, GLFW_DONT_CARE);
            return;
        }
        glfwGetWindowPos(window, &saved_x, &saved_y);
        glfwGetWindowSize(window, &saved_w, &saved_h);
        int count = 0;
        GLFWmonitor** monitors = glfwGetMonitors(&count);
        if (!count) return;
        auto overlap = [&](GLFWmonitor* monitor) {
            int mx, my, mw, mh;
            glfwGetMonitorWorkarea(monitor, &mx, &my, &mw, &mh);
            return std::max(std::min(saved_x + saved_w, mx + mw) - std::max(saved_x, mx), 0) *
                   std::max(std::min(saved_y + saved_h, my + mh) - std::max(saved_y, my), 0);
        };
        GLFWmonitor* monitor = *std::max_element(monitors, monitors + count, [&](GLFWmonitor* a, GLFWmonitor* b) {
            return overlap(a) < overlap(b);
        });
        if (const auto* mode = glfwGetVideoMode(monitor))
            glfwSetWindowMonitor(window, monitor, 0, 0, mode->width, mode->height, mode->refreshRate);
    }

    bool drawable() const { return w > 0 && h > 0 && fbw > 0 && fbh > 0; }
};

struct Navigation {
    FreeCamera free;
    FollowCamera follow;

    void apply(Action action, Panel& panel) {
        const bool following = panel.camera == CameraMode::Follow;
        switch (action) {
            case Action::ToggleCamera:
                if (following) free.set_pose(follow.pose());
                panel.camera = following ? CameraMode::Free : CameraMode::Follow;
                break;
            case Action::TogglePause:
                if (following) follow.paused = !follow.paused;
                break;
            case Action::Previous:
            case Action::Next:
            case Action::Snap:
                if (!following || action == Action::Snap) follow.snap_nearest(following ? follow.pose() : free.pose);
                if (action != Action::Snap) follow.step(action == Action::Next ? 1 : -1);
                panel.camera = CameraMode::Follow;
                break;
            case Action::Jump: follow.jump_to(panel.camera_index); break;
            case Action::None: break;
        }
    }

    void keys(GLFWwindow* window, Input& input, Panel& panel, Overlay& overlay) {
        for (int key : input.keys) {
            switch (key) {
                case GLFW_KEY_ESCAPE: {
                    const bool popup = overlay.close_popup();
                    if (!popup && glfwGetWindowMonitor(window)) input.fullscreen(window);
                    else glfwSetWindowShouldClose(window, !popup);
                    break;
                }
                case GLFW_KEY_F11: input.fullscreen(window); break;
                case GLFW_KEY_H: panel.hidden = !panel.hidden; break;
                case GLFW_KEY_C: panel.cameras = !panel.cameras; break;
                case GLFW_KEY_V: apply(Action::ToggleCamera, panel); break;
                case GLFW_KEY_SPACE: apply(Action::TogglePause, panel); break;
                case GLFW_KEY_P: apply(Action::Snap, panel); break;
                case GLFW_KEY_LEFT: apply(Action::Previous, panel); break;
                case GLFW_KEY_RIGHT: apply(Action::Next, panel); break;
            }
        }
        input.keys.clear();
    }

    void advance(GLFWwindow* window, Input& input, const Panel& panel, bool mouse_taken, double dt) {
        const bool looking = panel.camera == CameraMode::Free && (input.looking || !mouse_taken) &&
                             glfwGetMouseButton(window, GLFW_MOUSE_BUTTON_RIGHT) == GLFW_PRESS;
        if (looking != input.looking) {
            glfwSetInputMode(window, GLFW_CURSOR, looking ? GLFW_CURSOR_DISABLED : GLFW_CURSOR_NORMAL);
            glfwGetCursorPos(window, &input.x, &input.y);
            input.looking = looking;
        } else if (looking) {
            free.look(input.x - input.last_x, input.y - input.last_y);
        }
        if (looking && input.wheel) free.scale_speed(input.wheel);
        input.wheel = 0;
        if (panel.camera == CameraMode::Follow) {
            follow.advance(dt);
            return;
        }
        auto held = [&](int key) { return glfwGetKey(window, key) == GLFW_PRESS; };
        const bool chord = held(GLFW_KEY_LEFT_CONTROL) || held(GLFW_KEY_RIGHT_CONTROL) || held(GLFW_KEY_LEFT_ALT) ||
                           held(GLFW_KEY_RIGHT_ALT) || held(GLFW_KEY_LEFT_SUPER) || held(GLFW_KEY_RIGHT_SUPER);
        auto down = [&](int key) { return !chord && held(key); };
        free.move(down(GLFW_KEY_W) - down(GLFW_KEY_S), down(GLFW_KEY_D) - down(GLFW_KEY_A),
                  down(GLFW_KEY_E) - down(GLFW_KEY_Q), dt, down(GLFW_KEY_LEFT_SHIFT) || down(GLFW_KEY_RIGHT_SHIFT));
        const int roll = down(GLFW_KEY_O) - down(GLFW_KEY_U);
        if (roll) free.roll_by(roll * 0.8 * dt);
    }
};

[[noreturn]] void glfw_fail(const std::string& operation) {
    const char* text = nullptr;
    glfwGetError(&text);
    throw std::runtime_error(operation + ": " + text);
}

struct Window {
    GLFWwindow* handle = nullptr;
    VkCore vk;
    VkSurfaceKHR surface = VK_NULL_HANDLE;
    Presenter presenter;
    Graphics graphics;
    Overlay overlay;
    Input input;
    std::vector<Point> points;

    ~Window() {
        if (vk.device) vkDeviceWaitIdle(vk.device);
        overlay.shutdown();
        graphics.destroy();
        presenter.destroy();
        if (surface) vkDestroySurfaceKHR(vk.instance, surface, nullptr);
        vk.destroy();
        if (handle) glfwDestroyWindow(handle);
        glfwTerminate();
    }

    void init(const ModelFolder& model, const PlyGaussians& ply, int device, int width, int height) {
#ifdef _WIN32
        ImmDisableIME(0);  // An input method, as for Korean, would take the letter keys.
#endif
        if (!glfwInit()) glfw_fail("glfwInit");
        glfwWindowHint(GLFW_CLIENT_API, GLFW_NO_API);
        handle = glfwCreateWindow(width, height, "instantgs-viewer", nullptr, nullptr);
        if (!handle) glfw_fail("glfwCreateWindow");
        input.init(handle);
        uint32_t count = 0;
        const char** exts = glfwGetRequiredInstanceExtensions(&count);
        vk.create_instance(std::vector<const char*>(exts, exts + count));
        vk_check(glfwCreateWindowSurface(vk.instance, handle, nullptr, &surface), "glfwCreateWindowSurface");
        vk.create_device(device, surface);
        presenter.init_window(vk, surface, input.fbw, input.fbh);
        graphics.init(vk, model, ply, points);
        overlay.init(handle, vk, presenter.render_pass());
    }
};

struct RenderRate {
    uint64_t first = 0;
    double start = 0, ms = 0;
    int count = 0;

    void reset(Panel& panel, uint64_t next_frame) {
        panel.fps = 0;
        *this = {};
        first = next_frame;
        start = glfwGetTime();
    }

    void update(Panel& panel, const FrameTiming& timing, double now) {
        if (timing.frame >= first && timing.render_ms > 0) {
            first = timing.frame + 1;
            ms += timing.render_ms;
            ++count;
        }
        if (now - start >= .1) {
            if (count) panel.fps = 1000.0 * count / ms;
            start = now;
            ms = 0;
            count = 0;
        }
    }
};

class FrameLoop {
public:
    FrameLoop(const ModelFolder& model, const PlyGaussians& ply, Renderer& renderer, int device)
        : renderer_(renderer), points_path_(model.model_path + "/input.ply") {
        nav_.free.reset(model.train_cameras, model.cameras_extent);
        nav_.follow.build(model.train_cameras, model.cameras_extent);
        std::error_code ec;
        panel_.points_available = std::filesystem::is_regular_file(points_path_, ec);
        panel_.gaussians = ply.count;
        panel_.camera_count = model.train_cameras.size();
        window_.init(model, ply, device, nav_.free.pose.native_w, nav_.free.pose.native_h);
        input_.redraw = [this] {
            frame();
            finish();
            input_.keep_pointer();
        };
    }

    void run() {
        rate_.start = previous_ = last_ui_ = glfwGetTime();
        while (!glfwWindowShouldClose(window_.handle)) {
            input_.poll();
            nav_.keys(window_.handle, input_, panel_, window_.overlay);
            if (glfwWindowShouldClose(window_.handle)) break;
            if (!input_.drawable()) {
                finish();
                glfwWaitEvents();
                previous_ = glfwGetTime();
                continue;
            }
            frame();
        }
        finish();
        presenter_.drain();
    }

private:
    Renderer& renderer_;
    const std::string points_path_;
    Navigation nav_;
    Panel panel_;
    RenderRate rate_;
    Window window_;
    Input& input_ = window_.input;
    Presenter& presenter_ = window_.presenter;
    WinFrame current_;
    bool open_ = false;
    double previous_ = 0, last_ui_ = 0;

    void frame() {
        if (input_.resize && !resize()) return;
        const double now = glfwGetTime();
        nav_.advance(window_.handle, input_, panel_, !panel_.hidden && window_.overlay.wants_mouse(),
                     std::min(now - previous_, .1));
        previous_ = now;
        if (input_.dirty || now - last_ui_ >= 1.0 / 30) update_panel(now);
        draw();
        rate_.update(panel_, presenter_.last_timing(), now);
    }

    bool resize() {
        finish();
        // Windows minimizes the surface before its size event arrives.
        if (!presenter_.resize(input_.fbw, input_.fbh)) return false;
        rate_.reset(panel_, current_.frame + 1);
        input_.resize = false;
        input_.dirty = true;
        return true;
    }

    void update_panel(double now) {
        panel_.paused = nav_.follow.paused;
        const auto key = nav_.follow.paused ? nav_.follow.at_key() : -1;
        panel_.camera_index = key >= 0 ? size_t(key) : nav_.follow.key_before();
        const float scale = panel_.scale;
        const auto mode = panel_.mode;
        const auto action = window_.overlay.build(panel_, input_.w, input_.h, presenter_.width(), presenter_.height(),
                                                  now - last_ui_);
        nav_.apply(action, panel_);
        input_.dirty = action != Action::None;
        last_ui_ = now;
        if (panel_.scale == scale && panel_.mode == mode) return;
        if (panel_.mode == GraphicsMode::Points && !load_points_once()) panel_.mode = mode;
        rate_.reset(panel_, current_.frame + 1);
        input_.dirty = true;
    }

    bool load_points_once() {
        if (!window_.points.empty()) return true;
        try {
            window_.points = load_points(points_path_);
            return true;
        } catch (const std::exception& e) {
            std::fprintf(stderr, "instantgs-viewer: %s\n", e.what());
            panel_.points_available = false;
            return false;
        }
    }

    void draw() {
        const Pose pose = panel_.camera == CameraMode::Free ? nav_.free.pose : nav_.follow.pose();
        const GraphicsFrame scene{&window_.graphics, camera_of(pose, presenter_.width(), presenter_.height()),
                                  panel_.mode, panel_.cameras, panel_.scale};
        RenderFn render;
        if (scene.mode == GraphicsMode::Splats)
            render = [&](const SharedImage& target, int width, int height, RenderQueue& queue) {
                renderer_.render(target, width, height, queue, scene.camera, panel_.scale);
            };
        // Queue the next render before waiting for the previous pair count.
        WinFrame next;
        presenter_.begin(next, render);
        finish();
        presenter_.acquire_record(next, [&](VkCommandBuffer cb) { if (!panel_.hidden) window_.overlay.record(cb); },
                                  scene);
        current_ = next;
        open_ = true;
        if (current_.out_of_date || input_.resize) finish();
    }

    void finish() {
        if (!open_) return;
        presenter_.submit(current_, [&] { return renderer_.resolve(); });
        if (!presenter_.present(current_)) input_.resize = true;
        open_ = false;
    }
};

}  // namespace

void run_window(const ModelFolder& model, const PlyGaussians& ply, Renderer& renderer, int device) {
    FrameLoop(model, ply, renderer, device).run();
}

}  // namespace igs
