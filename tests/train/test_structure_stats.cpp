#include "structure_stats.hpp"
#include "loss.hpp"

#include <cassert>
#include <cmath>

using namespace instantgs;

int main() {
    constexpr int w = 48, h = 48, pixels = w * h;
    camera cam{{}, {0, 0, 1}, {0, -1, 0}, w, h, 1.570796327f, {}};
    TrainingModelState state;
    state.model.items.resize(2);
    auto &g = state.model.items[1];
    g.rotation = {1, 0, 0, 0};
    g.scale = {0.5f, 0.25f, 0.125f};
    g.opacity = 0.8f;
    VulkanForwardRetainedState view;
    view.width = w;
    view.height = h;
    ForwardGaussian p;
    p.visible = 1;
    p.depth = 2;
    p.mean_x = p.mean_y = 24;
    p.conic_a = p.conic_c = 1;
    p.opacity = 0.7f;
    view.projected.push_back({1, p});
    DensitySettings density;
    density.structure.probe_split_ratio_threshold = 0.6;
    std::vector<std::uint8_t> target(3 * pixels);
    std::vector<float> grad(3 * pixels);
    for (int i = 0; i < pixels; ++i) {
        grad[i] = (i % w) % 2 ? -1 : 1;
        grad[pixels + i] = i % w;
        grad[2 * pixels + i] = -2;
    }
    const auto collect = [&] { collect_structure_stats(state, view, cam, target, grad, density); };
    // The reference rejects images under 8x8; a tiny image must not contribute statistics.
    {
        camera tiny = cam;
        tiny.width = 7; tiny.height = 7;
        VulkanForwardRetainedState small;
        small.width = 7; small.height = 7;
        small.projected = view.projected;
        small.projected[0].value.mean_x = small.projected[0].value.mean_y = 3.5f;
        small.tile_cols = small.tile_rows = 1;
        small.tile_index_offset = 3;
        small.tile_words = {0, 1, 0, 0};
        TrainingModelState fresh;
        fresh.model.items = state.model.items;
        std::vector<std::uint8_t> pixels(3 * 49);
        std::vector<float> small_grad(3 * 49);
        collect_structure_stats(fresh, small, tiny, pixels, small_grad, density);
        assert(fresh.structure_stats[1].importance == 0);
    }
    collect();
    assert(state.structure_stats.size() == 2 && state.structure_stats[0].importance == 0);
    const auto &s = state.structure_stats[1];
    assert(s.importance == 1 && s.low == 1 && s.high == 0);
    const float scale = pixels / 3.0f / pixel_gradient_scale(pixels);
    assert(s.probe_count[13] == 1 && s.probe_high[13] == 0);
    assert(std::fabs(s.probe_loss[13] / scale - 26.5f) < 1e-4f);
    assert(std::fabs(s.probe_loss[22] / scale - 32.5f) < 1e-4f);
    for (int i = 0; i < pixels; ++i) target[3 * i + 2] = i % 4 < 2 ? 255 : 0;
    collect();
    assert(s.importance == 2 && s.low == 1 && s.high == 1);
    assert(s.split_k[0] == 3 && s.split_k[1] == 2 && s.split_k[2] == 1);
    assert(s.probe_count[13] == 2 && s.probe_high[13] == 1);
    assert(std::fabs(s.probe_loss[13] / scale - 53) < 1e-4f);
    g.opacity = 0.4f;
    collect();
    g.opacity = 0.8f;
    view.projected[0].value.visible = 0;
    collect();
    assert(s.importance == 2);
    view.projected[0].value.visible = 1;
    view.projected[0].value.mean_x = 1;
    collect();
    assert(s.probe_count[4] == 2 && s.probe_count[13] == 3);
    density.structure.probe_split_ratio_threshold = 0;
    collect();
    assert(s.importance == 4 && s.probe_count[13] == 3);

    // A nearer opaque splat covers every pixel of the far splat in the tile.
    state.model.items[0] = g;
    p.mean_x = 8;
    p.mean_y = 4;
    p.conic_a = p.conic_c = 0.001f;
    view.projected = {{1, p}, {0, p}};
    view.tile_cols = view.tile_rows = 1;
    view.tile_index_offset = 3;
    view.tile_words = {0, 2, 0, 0, 1};
    density.structure.selection.structure_grad_threshold = 0.01;
    std::vector<GaussianParameterGradient> gradients(2);
    gradients[1].projected_mean_magnitude = 1;
    collect_structure_stats(state, view, cam, target, grad, density, &gradients, 42);
    assert(s.importance == 4 && state.structure_stats[0].importance == 0);
    gradients[0].projected_mean_magnitude = 1;
    collect_structure_stats(state, view, cam, target, grad, density, &gradients, 42);
    assert(s.importance == 4 && state.structure_stats[0].importance == 1);
}
