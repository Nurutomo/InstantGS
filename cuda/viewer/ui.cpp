#include "ui.h"
#include <GLFW/glfw3.h>
#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include "vulkan.h"
#include "backends/imgui_impl_glfw.h"
#include "backends/imgui_impl_vulkan.h"
#include "imgui.h"
#include "imgui_internal.h"
#include "common/platform.h"

namespace igs {
namespace {
using namespace ImGui;

constexpr ImU32 white = IM_COL32(248, 250, 253, 255), grey = IM_COL32(185, 194, 202, 255);
constexpr ImU32 mint = IM_COL32(123, 233, 205, 255);
constexpr ImU32 line = IM_COL32(255, 255, 255, 36), soft = IM_COL32(255, 255, 255, 19);

OverlayFonts load_overlay_fonts(const std::filesystem::path& dir) {
    auto load = [&](const char* file, float size) {
        const auto path = dir / file;
        const auto utf8 = path.u8string();
        if (std::filesystem::is_regular_file(path))
            if (auto* font = ImGui::GetIO().Fonts->AddFontFromFileTTF((const char*)utf8.c_str(), size)) return font;
        throw std::runtime_error(std::string(std::strerror(ENOENT)) + ": '" + path.string() + "'");
    };
    return {load("Inter-Regular.ttf", 13), load("Inter-SemiBold.ttf", 24)};
}

std::string grouped(int64_t value) {
    auto text = std::to_string(value);
    for (size_t i = text.size(); i > 3; i -= 3) text.insert(i - 3, ",");
    return text;
}

const char* mode_name(GraphicsMode mode) {
    switch (mode) {
        case GraphicsMode::Points: return "Initial Points";
        case GraphicsMode::Ellipsoids: return "Ellipsoids";
        default: return "Splats";
    }
}

class PanelLayout {
public:
    PanelLayout(const OverlayFonts& fonts, Panel& panel, int fb_width, int fb_height)
        : fonts_(fonts), panel_(panel), fb_width_(fb_width), fb_height_(fb_height) {}

    Action build() {
        SetNextWindowPos(at(-6, -6));
        SetNextWindowSize({226 * k_, (height_ + 14) * k_});
        PushStyleVar(ImGuiStyleVar_WindowPadding, {0, 0});
        Begin("InstantGS", nullptr, ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove |
              ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoBackground);
        PopStyleVar();
        list_ = GetWindowDrawList();
        background();
        header();
        camera_switch();
        if (panel_.expanded) {
            stroke(14, 107, 200, 107, line, 1);
            panel_.help ? help_page() : settings();
        }
        if (button("expand", 170, 5, 39, 36)) {
            panel_.expanded = !panel_.expanded;
            panel_.help = false;
        }
        End();
        return action_;
    }

private:
    const OverlayFonts& fonts_;
    Panel& panel_;
    const int fb_width_, fb_height_;
    const bool follow_ = panel_.camera == CameraMode::Follow;
    const float height_ = !panel_.expanded ? 107 : panel_.help ? 435 : follow_ ? 365 : 306;
    const ImVec2 screen_ = GetIO().DisplaySize;
    const float k_ = std::min({1.f, screen_.x / 246, screen_.y / (height_ + 32)});
    const float x_ = screen_.x - 230 * k_, y_ = 16 * k_;
    ImDrawList* list_ = nullptr;
    Action action_ = Action::None;

    ImVec2 at(float a, float b) const { return {x_ + a * k_, y_ + b * k_}; }

    bool button(const char* id, float a, float b, float w, float h) {
        SetCursorScreenPos(at(a, b));
        return InvisibleButton(id, {w * k_, h * k_});
    }

    void box(float a, float b, float w, float h, float r, ImU32 color) {
        list_->AddRectFilled(at(a, b), at(a + w, b + h), color, r * k_);
    }

    void text(float a, float b, const std::string& s, float size = 13, ImU32 color = white, int align = 0,
              bool bold = false) {
        auto* font = bold ? fonts_.semibold : fonts_.regular;
        const float len = font->CalcTextSizeA(size * k_, 999, 0, s.c_str()).x;
        ImVec2 pos = at(a, b - size * .5f);
        pos.x = std::round(pos.x - align * len * .5f);
        pos.y = std::round(pos.y);
        list_->AddText(font, size * k_, pos, color, s.c_str());
    }

    void stroke(float a, float b, float c, float d, ImU32 color = grey, float weight = 1.5f) {
        list_->AddLine(at(a, b), at(c, d), color, weight * k_);
    }

    void chevron(float a, float b, int dir) {
        stroke(a - 4, b - dir * 2, a, b + dir * 2);
        stroke(a, b + dir * 2, a + 4, b - dir * 2);
    }

    void slider_track(float b, float value) {
        box(15, b - 1, 182, 3, 1.5, line);
        box(15, b - 1, 182 * value, 3, 1.5, mint);
        list_->AddCircleFilled(at(15 + 182 * value, b), 5 * k_, white);
    }

    float slider_value() const { return std::clamp((GetIO().MousePos.x - x_ - 15 * k_) / (182 * k_), 0.f, 1.f); }

    void background() {
        for (int i = 6; i > 0; --i) box(-i, 2 - i, 214 + 2 * i, height_ + 2 * i, 13 + i, IM_COL32(0, 0, 0, 6));
        box(0, 0, 214, height_, 13, IM_COL32(15, 19, 25, 231));
        list_->AddRect(at(0, 0), at(214, height_), line, 13 * k_);
    }

    void header() {
        const bool timed = panel_.mode == GraphicsMode::Splats && panel_.fps > 0;
        const auto fps = timed ? grouped(std::llround(panel_.fps)) : "—";
        text(14, 23, fps, fps.size() > 5 ? 19 : 24, white, 0, true);
        text(fps.size() > 5 ? 86 : 78, 26, "Render FPS", 12, grey);
        box(176, 10, 26, 26, 7, soft);
        chevron(189, 23, panel_.expanded ? -1 : 1);
        text(14, 48, std::to_string(fb_width_) + " × " + std::to_string(fb_height_), 12, grey);
        text(200, 48, grouped(panel_.gaussians) + " Gaussians", panel_.gaussians >= 1000000 ? 11 : 12, grey, 2);
    }

    void camera_switch() {
        box(12, 64, 190, 31, 8, soft);
        box(follow_ ? 107 : 15, 67, 92, 25, 6, line);
        text(61, 79, "Free", 13, follow_ ? grey : white, 1, true);
        text(153, 79, "Follow", 13, follow_ ? white : grey, 1, true);
        if (button("free", 12, 64, 95, 31) && follow_) action_ = Action::ToggleCamera;
        if (button("follow", 107, 64, 95, 31) && !follow_) action_ = Action::ToggleCamera;
    }

    void help_page() {
        text(14, 130, "Controls", 15, white, 0, true);
        constexpr const char* rows[][2] = {
            {"Move", "W A S D"}, {"Down / up", "Q   E"}, {"Look", "RMB + drag"}, {"Speed", "RMB + wheel"},
            {"Faster", "Shift"}, {"Roll", "U   O"}, {"Free / Follow", "V"}, {"Pause follow", "Space"},
            {"Step camera", "Left / Right"}, {"Snap nearest", "P"}, {"Toggle cameras", "C"}, {"Hide UI", "H"},
            {"Fullscreen", "F11"}, {"Leave fullscreen / quit", "Esc"}
        };
        float row = 152;
        for (const auto& pair : rows) {
            text(14, row, pair[0], 12, grey);
            text(200, row, pair[1], 12, white, 2, true);
            row += 18;
        }
        text(14, 415, "Back to settings", 12, mint);
        if (button("back", 10, 402, 192, 26)) panel_.help = false;
    }

    void settings() {
        mode_menu();
        if (panel_.mode == GraphicsMode::Points)
            text(14, 181, "Initial SfM point cloud", 13, grey);
        else
            scale_slider();
        camera_buttons();
        if (follow_) follow_controls();
        text(14, height_ - 20, "Controls", 13, mint);
        text(200, height_ - 20, "?", 13, grey, 2, true);
        if (button("controls", 10, height_ - 33, 192, 26)) panel_.help = true;
    }

    void mode_menu() {
        text(14, 133, "Mode", 13, grey);
        box(73, 118, 128, 30, 6, soft);
        text(84, 133, mode_name(panel_.mode), 13, white, 0, true);
        chevron(187, 133, 1);
        if (button("mode", 73, 118, 128, 30)) OpenPopup("modes");
        SetNextWindowPos(at(73, 149));
        SetNextWindowSize({128 * k_, 0});
        PushFont(fonts_.regular, 13 * k_);
        PushStyleVar(ImGuiStyleVar_WindowPadding, {8 * k_, 8 * k_});
        PushStyleVar(ImGuiStyleVar_ItemSpacing, {8 * k_, 4 * k_});
        if (BeginPopup("modes")) {
            for (auto mode : {GraphicsMode::Splats, GraphicsMode::Points, GraphicsMode::Ellipsoids}) {
                BeginDisabled(mode == GraphicsMode::Points && !panel_.points_available);
                if (Selectable(mode_name(mode), panel_.mode == mode)) panel_.mode = mode;
                EndDisabled();
            }
            EndPopup();
        }
        PopStyleVar(2);
        PopFont();
    }

    void scale_slider() {
        button("scale", 10, 180, 194, 23);
        if (IsItemActive() && !panel_.resetting_scale)
            panel_.scale = std::max(slider_value(), .01f);
        if (IsItemHovered() && IsMouseDoubleClicked(0)) {
            panel_.resetting_scale = true;
            panel_.scale = 1;
        }
        if (!IsMouseDown(0)) panel_.resetting_scale = false;
        char value[16];
        std::snprintf(value, sizeof(value), "%.2f", panel_.scale);
        text(14, 169, "Scale", 13, grey);
        text(200, 169, value, 13, white, 2, true);
        slider_track(191, panel_.scale);
    }

    void camera_buttons() {
        text(14, 220, "Training cameras");
        if (button("cameras", 12, 205, 190, 30)) panel_.cameras = !panel_.cameras;
        box(169, 211, 31, 18, 9, panel_.cameras ? mint : IM_COL32(255, 255, 255, 53));
        list_->AddCircleFilled(at(panel_.cameras ? 191 : 178, 220), 6 * k_,
                               panel_.cameras ? IM_COL32(15, 19, 25, 255) : white);
        box(13, 241, 102, 26, 6, soft);
        text(64, 254, "Snap nearest", 12, white, 1, true);
        if (button("snap", 13, 241, 102, 26)) action_ = Action::Snap;
        for (int i : {-1, 1}) {
            const float a = 160 + 21 * i;
            box(a - 18, 241, 36, 26, 6, soft);
            stroke(a - 2 * i, 250, a + 2 * i, 254);
            stroke(a + 2 * i, 254, a - 2 * i, 258);
            if (button(i < 0 ? "prev" : "next", a - 18, 241, 36, 26))
                action_ = i < 0 ? Action::Previous : Action::Next;
        }
    }

    void follow_controls() {
        if (panel_.paused) {
            box(14, 279, 3, 11, 1, mint);
            box(20, 279, 3, 11, 1, mint);
        } else {
            list_->AddTriangleFilled(at(14, 279), at(14, 290), at(23, 284), mint);
        }
        text(30, 284, panel_.paused ? "Paused" : "Playing", 13, mint);
        text(200, 284, "Camera  " + std::to_string(panel_.camera_index + 1) + " / " +
             std::to_string(panel_.camera_count), 13, white, 2);
        if (button("pause", 10, 272, 192, 22)) action_ = Action::TogglePause;
        button("camera", 10, 296, 194, 23);
        if (IsItemActive()) {
            const size_t index = std::lround(slider_value() * (panel_.camera_count - 1));
            if (!panel_.paused || index != panel_.camera_index) action_ = Action::Jump;
            panel_.camera_index = index;
        }
        slider_track(307, float(panel_.camera_index) / (panel_.camera_count - 1));
    }
};
}  // namespace

void Overlay::init(GLFWwindow* window, VkCore& vk, VkRenderPass pass) {
    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGui::GetIO().IniFilename = nullptr;
    ImGui::StyleColorsDark();
    for (auto [id, color] : {std::pair{ImGuiCol_Text, white}, {ImGuiCol_PopupBg, IM_COL32(15, 19, 25, 250)},
                             {ImGuiCol_Border, line}, {ImGuiCol_Header, soft},
                             {ImGuiCol_HeaderHovered, line}, {ImGuiCol_HeaderActive, line}})
        ImGui::GetStyle().Colors[id] = ImGui::ColorConvertU32ToFloat4(color);
    fonts_ = load_overlay_fonts(executablePath().parent_path() / "fonts");
    ImGui_ImplGlfw_InitForVulkan(window, true);
    ImGui_ImplVulkan_InitInfo info{};
    info.ApiVersion = VK_API_VERSION_1_2;
    info.Instance = vk.instance;
    info.PhysicalDevice = vk.phys;
    info.Device = vk.device;
    info.QueueFamily = vk.queue_family;
    info.Queue = vk.queue;
    info.DescriptorPoolSize = IMGUI_IMPL_VULKAN_MINIMUM_IMAGE_SAMPLER_POOL_SIZE;
    info.MinImageCount = 2;
    info.ImageCount = kFrames;  // the backend's vertex buffers rotate per recorded frame
    info.PipelineInfoMain.RenderPass = pass;
    info.PipelineInfoMain.MSAASamples = VK_SAMPLE_COUNT_1_BIT;
    info.CheckVkResultFn = [](VkResult r) { vk_check(r, "ImGui Vulkan backend"); };
    ImGui_ImplVulkan_Init(&info);
}

Action Overlay::build(Panel& panel, int width, int height, int fb_width, int fb_height, double elapsed) {
    ImGui_ImplVulkan_NewFrame();
    // GLFW callbacks supply input and sizes without querying the window server every frame.
    ImGuiIO& io = ImGui::GetIO();
    io.DisplaySize = ImVec2(float(width), float(height));
    io.DisplayFramebufferScale = ImVec2(float(fb_width) / width, float(fb_height) / height);
    io.DeltaTime = float(std::max(elapsed, 1e-5));
    ImGui::NewFrame();
    const Action action = panel.hidden ? Action::None : PanelLayout(fonts_, panel, fb_width, fb_height).build();
    ImGui::Render();
    return action;
}

void Overlay::record(VkCommandBuffer cb) { ImGui_ImplVulkan_RenderDrawData(ImGui::GetDrawData(), cb); }

bool Overlay::wants_mouse() const { return ImGui::GetIO().WantCaptureMouse; }

bool Overlay::close_popup() {
    const bool open = !ImGui::GetCurrentContext()->OpenPopupStack.empty();
    ImGui::ClosePopupsOverWindow(nullptr, true);
    return open;
}

void Overlay::shutdown() {
    if (!ImGui::GetCurrentContext()) return;
    if (ImGui::GetIO().BackendRendererUserData) ImGui_ImplVulkan_Shutdown();
    if (ImGui::GetIO().BackendPlatformUserData) ImGui_ImplGlfw_Shutdown();
    ImGui::DestroyContext();
}

}  // namespace igs
