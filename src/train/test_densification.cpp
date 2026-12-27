#include "densification.hpp"

#include <cassert>
#include <cmath>
#include <string>

using namespace instantgs;

namespace {

TrainingModelState fixture() {
    TrainingModelState state;
    gaussian g{};
    g.position = v3(0.0f, 0.0f, 0.0f);
    g.color = v3(0.5f, 0.5f, 0.5f);
    g.scale = v3(0.5f, 0.2f, 0.1f);
    g.rotation = {1.0f, 0.0f, 0.0f, 0.0f};
    g.opacity = 0.5f;
    state.model.items.push_back(g);
    state.model.raw_dc.push_back({{0.0f, 0.0f, 0.0f}});
    state.model.raw_opacity.push_back(0.0f);
    state.model.raw_scale.push_back({{std::log(0.5f), std::log(0.2f), std::log(0.1f)}});
    state.model.raw_rotation.push_back({{1.0f, 0.0f, 0.0f, 0.0f}});
    state.model.sh_rest.resize(1);
    state.model.sh_rest_exponent.resize(1);
    state.model.sh_rest_exponent[0].fill(-126);
    state.adam.resize(1);
    state.moment_start_step.assign(1, 0);
    state.adam[0].position[0].first_moment = 0.7f;
    state.densification_gradient_sum = {1.0f};
    state.densification_gradient_max = {1.0f};
    state.densification_view_count = {1.0f};
    return state;
}

void test_long_axis_split_gathers_adam_and_sh() {
    TrainingModelState state = fixture();
    DensityStep step;
    step.kind = DensityKind::LongAxis;
    DensitySettings settings;
    settings.long_axis.densify_split_threshold = 0.5;
    settings.long_axis.densify_child_shrink = 0.5;
    settings.long_axis.densify_child_offset = 1.0;
    settings.long_axis.densify_child_opacity_scale = 0.8;
    DensificationResult result;
    std::string error;
    assert(apply_densification_event(state, step, settings, 1.0f, result, error));
    assert(result.before == 1 && result.after == 2 && result.split == 1);
    assert(state.model.items.size() == 2 && state.adam.size() == 2);
    assert(state.model.items[0].position.x < state.model.items[1].position.x);
    assert(std::fabs(state.model.items[0].scale.x - 0.25f) < 1e-6f);
    assert(std::fabs(state.model.items[1].scale.x - 0.25f) < 1e-6f);
    const float expected_cross_scale = 0.2f * std::sqrt(1.0f - 0.5f * 0.5f);
    assert(std::fabs(state.model.items[0].scale.y - expected_cross_scale) < 1e-6f);
    assert(std::fabs(state.model.items[0].scale.z - 0.1f * std::sqrt(1.0f - 0.5f * 0.5f)) < 1e-6f);
    assert(state.adam[0].position[0].first_moment == 0.0f);
    assert(state.adam[1].position[0].first_moment == 0.0f);
    assert(state.model.sh_rest.size() == 2);
    assert(state.model.sh_rest_exponent.size() == 1);
    assert(state.model.sh_rest_exponent[0][0] == -126);
    assert(state.densification_gradient_sum.size() == 2);
}

void test_long_axis_consistency_score_and_gate() {
    const auto splits = [](float sum, float absolute_sum, float views, double threshold,
                           bool gated = false, float opacity = 0.5f) {
        auto state = fixture();
        state.densification_gradient_sum[0] = sum;
        state.densification_gradient_max[0] = absolute_sum;
        state.densification_view_count[0] = views;
        DensityStep step;
        step.kind = gated ? DensityKind::LongAxisWithOpacityGate : DensityKind::LongAxis;
        DensitySettings settings;
        settings.long_axis.densify_split_threshold = threshold;
        settings.long_axis.densify_child_opacity_scale = opacity;
        settings.prune_min_opacity = 0.25;
        DensificationResult result;
        std::string error;
        assert(apply_densification_event(state, step, settings, 1, result, error));
        return result.split;
    };
    assert(!splits(1, 1, 0, 0.1));
    assert(!splits(2, 2, 2, 0.81));
    assert(splits(2, 2, 2, 0.8) == 1);
    // A consistency ratio of 0.1 yields 0.8 + 25 * 0.9^15 = 5.947...
    assert(splits(0.2f, 2, 2, 5.94) == 1);
    assert(!splits(0.2f, 2, 2, 5.95));
    assert(!splits(0, 1e-8f, 1, 1e-8)); // epsilon prevents a spurious boost
    assert(splits(1, 1, 1, 0.5, true) == 1);
    assert(!splits(1, 1, 1, 0.5, true, 0.49f));
    assert(splits(1, 1, 1, 0.5, false, 0.49f) == 1);
}

void test_split_requantizes_sh_using_compact_source_rows() {
    TrainingModelState state;
    for (std::size_t i = 0; i < 33; ++i) {
        gaussian g{};
        g.position = v3(static_cast<float>(i), 0.0f, 0.0f);
        g.color = v3(0.5f, 0.5f, 0.5f);
        g.scale = v3(0.5f, 0.2f, 0.1f);
        g.rotation = {1.0f, 0.0f, 0.0f, 0.0f};
        g.opacity = 0.5f;
        state.model.items.push_back(g);
        state.model.raw_dc.push_back({{0.0f, 0.0f, 0.0f}});
        state.model.raw_opacity.push_back(0.0f);
        state.model.raw_scale.push_back({{std::log(0.5f), std::log(0.2f), std::log(0.1f)}});
        state.model.raw_rotation.push_back({{1.0f, 0.0f, 0.0f, 0.0f}});
        state.model.sh_rest.emplace_back();
    }
    state.model.sh_rest_exponent.resize(2);
    state.model.sh_rest_exponent[0].fill(-10);
    state.model.sh_rest_exponent[1].fill(-5);
    for (std::size_t i = 0; i < state.model.sh_rest.size(); ++i)
        state.model.sh_rest[i][0] = static_cast<std::int8_t>(i == 0 ? 64 : 32);
    state.iteration = 4;
    // Output row 32 comes from source 31 and shares an exponent with source 32.
    for (int k : {1, 16, 31}) {
        state.model.sh_rest[31][k] = 40;
        state.model.sh_rest[32][k] = 32;
    }
    state.model.sh_rest[32][2] = -128;
    state.adam.resize(33);
    state.moment_start_step.assign(33, 0);
    state.densification_gradient_sum.assign(33, 0.0f);
    state.densification_gradient_max.assign(33, 0.0f);
    state.densification_view_count.assign(33, 1.0f);
    state.densification_gradient_max[0] = 1.0f;

    DensityStep step;
    step.kind = DensityKind::LongAxis;
    DensitySettings settings;
    settings.long_axis.densify_split_threshold = 0.5;
    DensificationResult result;
    std::string error;
    assert(apply_densification_event(state, step, settings, 1.0f, result, error));
    assert(state.model.items.size() == 34);
    // 2.5 quanta; step 4, output 32, streams 291..293 give draws .594, .144, .694.
    assert(state.model.sh_rest[32][1] == 3 && state.model.sh_rest[32][16] == 2 &&
           state.model.sh_rest[32][31] == 3);
    assert(state.model.sh_rest[33][2] == -64 && state.model.sh_rest_exponent[1][2] == -4);

    const auto decoded = [&](std::size_t row) {
        const int exponent = state.model.sh_rest_exponent[row / 32][0];
        return static_cast<float>(state.model.sh_rest[row][0]) * std::ldexp(1.0f, exponent);
    };
    assert(std::fabs(decoded(0) - 64.0f * std::ldexp(1.0f, -10)) < 1e-7f);
    assert(std::fabs(decoded(1) - 64.0f * std::ldexp(1.0f, -10)) < 1e-7f);
    assert(std::fabs(decoded(2) - 32.0f * std::ldexp(1.0f, -10)) < 1e-7f);
    assert(std::fabs(decoded(33) - 32.0f * std::ldexp(1.0f, -5)) < 1e-7f);
}

void test_structure_caps_before_decay_and_clears_moments() {
    for (bool decay : {false, true}) {
        auto state = fixture();
        state.model.raw_opacity[0] = logit_f(0.95f);
        state.model.items[0].opacity = 0.95f;
        state.ema_opacity_logits = state.model.raw_opacity;
        state.moment_start_step.assign(1, 0);
        DensityStep step;
        step.kind = DensityKind::Structure;
        if (decay) step.opacity_decay_placement = OpacityDecayPlacement::AfterStructureCap;
        DensitySettings settings;
        settings.structure.selection.structure_grad_threshold = 2.0;
        settings.opacity_reset_decay = 0.5;
        DensificationResult result;
        std::string error;
        assert(apply_densification_event(state, step, settings, 1, result, error));
        assert(std::fabs(state.model.items[0].opacity - (decay ? 0.4f : 0.8f)) < 1e-6f);
        assert(state.ema_opacity_logits == state.model.raw_opacity);
        assert(state.adam[0].position[0].first_moment == 0);
    }
}

void test_decay_and_prune_order() {
    for (auto placement : {OpacityDecayPlacement::None, OpacityDecayPlacement::Standalone,
                           OpacityDecayPlacement::DuringLongAxisRebind}) {
        auto state = fixture();
        state.model.items.push_back(state.model.items[0]);
        state.model.items[1].opacity = 0.9f;
        state.model.items[1].position.x = 3;
        state.model.raw_opacity.push_back(logit_f(0.9f));
        state.model.raw_scale.push_back(state.model.raw_scale[0]);
        state.model.raw_rotation.push_back(state.model.raw_rotation[0]);
        state.model.raw_dc.push_back(state.model.raw_dc[0]);
        state.model.sh_rest.resize(2);
        state.adam.push_back(state.adam[0]);
        state.adam_step = 12;
        state.moment_start_step = {2, 6};
        state.adam[1].opacity.second_moment = 0.3f;
        state.adam[1].sh_rest[0].first_moment_e4m3 = 12;
        state.densification_gradient_max.push_back(0);
        state.densification_gradient_sum.push_back(0);
        state.densification_view_count.push_back(4);
        state.ema_opacity_logits = state.model.raw_opacity;
        DensityStep step;
        step.opacity_decay_placement = placement;
        step.opacity_prune = true;
        if (placement != OpacityDecayPlacement::Standalone)
            step.kind = DensityKind::LongAxisWithOpacityGate;
        DensitySettings settings;
        settings.long_axis.densify_split_threshold = 0.5;
        settings.long_axis.densify_child_opacity_scale = 0.8;
        settings.long_axis.densify_child_shrink = 0.5;
        settings.long_axis.densify_prune_min_opacity = 0.35;
        settings.prune_min_opacity = 0.3;
        settings.opacity_reset_decay = 0.5;
        DensificationResult result;
        std::string error;
        assert(apply_densification_event(state, step, settings, 1, result, error));
        assert(result.split == (placement == OpacityDecayPlacement::Standalone ? 0 : 1));
        const bool decay = placement != OpacityDecayPlacement::None;
        assert(result.after == (decay ? 1 : 3));
        assert(result.pruned == result.before + result.split - result.after);
        assert(result.cloned == (decay ? 1 : 2));
        assert(state.moments_zeroed_step == (decay ? 12 : 0));
        if (!decay) assert((state.moment_start_step == std::vector<std::uint32_t>{12, 12, 6}));
        assert(state.model.items.back().position.x == 3);
        assert(state.densification_view_count.back() == 4);
        assert(std::fabs(state.model.items.back().opacity - (decay ? 0.45f : 0.9f)) < 1e-6f);
        assert(state.ema_opacity_logits.back() == state.model.raw_opacity.back());
        assert(state.adam.back().position[0].first_moment == (decay ? 0 : 0.7f));
        assert(state.adam.back().opacity.second_moment == (decay ? 0 : 0.3f));
        assert(state.adam.back().sh_rest[0].first_moment_e4m3 == (decay ? 0 : 12));
    }
}

void test_opacity_prune_removes_optimizer_state() {
    TrainingModelState state = fixture();
    state.model.raw_opacity[0] = logit_f(0.001f);
    state.model.items[0].opacity = 0.001f;
    DensityStep step;
    step.opacity_prune = true;
    DensitySettings settings;
    settings.prune_min_opacity = 0.01;
    DensificationResult result;
    std::string error;
    assert(apply_densification_event(state, step, settings, 1.0f, result, error));
    assert(result.pruned == 0 && result.after == 1);
    assert(state.model.items.size() == 1 && state.adam.size() == 1);
}

TrainingModelState structure_fixture(std::size_t n) {
    auto s = fixture();
    s.model.items.resize(n, s.model.items.front());
    s.model.raw_dc.resize(n);
    s.model.raw_scale.resize(n, s.model.raw_scale.front());
    s.model.raw_rotation.resize(n, s.model.raw_rotation.front());
    s.model.raw_opacity.resize(n);
    s.model.sh_rest.resize(n);
    s.adam.resize(n);
    s.moment_start_step.assign(n, 0);
    s.structure_stats.resize(n);
    s.densification_view_count.resize(n, 1);
    s.densification_gradient_sum.resize(n);
    s.densification_gradient_max.resize(n);
    for (std::size_t i = 0; i < n; ++i) {
        s.structure_stats[i].importance = 4;
        s.model.items[i].position.x = float(i);
    }
    return s;
}

DensitySettings structure_settings() {
    DensitySettings d;
    d.structure.selection = {0.25, 0.5, 0.75, 1, 1, 0.25, 3};
    d.structure.structure_child_opacity_scale = 0.5;
    d.structure.structure_child_scale_power = 1;
    return d;
}

DensificationResult run_structure(TrainingModelState &s, const DensitySettings &d, double fraction = 0) {
    DensityStep step;
    step.kind = fraction ? DensityKind::StructureWithOptimizerPrune : DensityKind::Structure;
    step.optimizer_prune_fraction = fraction;
    DensificationResult r;
    std::string error;
    assert(apply_densification_event(s, step, d, 10, r, error));
    return r;
}

void test_clone_and_custom_prune() {
    auto s = structure_fixture(5);
    auto d = structure_settings();
    d.structure.selection.dense_extent_threshold = 0.5;
    s.densification_gradient_sum = {-1, 1, 0.25f, 0.25f, 0};
    s.structure_stats[1].importance = 3; // strictly greater required
    s.structure_stats[2].high = 2;
    s.structure_stats[3].high = 3;
    s.structure_stats[3].low = 0;
    s.structure_stats[4].low = 4;
    s.model.sh_rest[3][0] = 64;
    s.model.sh_rest_exponent[0][0] = -6;
    auto r = run_structure(s, d);
    assert(r.cloned == 2 && r.split == 0 && r.pruned == 1 && r.after == 6);
    const float expected[] = {0, 0, 1, 2, 3, 3};
    assert(s.structure_stats.size() == r.after);
    for (std::size_t i = 0; i < r.after; ++i) {
        assert(s.model.items[i].position.x == expected[i]);
        assert(s.structure_stats[i].importance == 0);
        assert(s.densification_view_count[i] == 0 && s.densification_gradient_sum[i] == 0);
        assert(s.densification_gradient_max[i] == 0);
        assert(s.model.sh_rest[i][0] == (i >= 4 ? 64 : 0));
    }
}

void test_structure_grid_and_probes() {
    for (int mode : {0, 1, 2}) {
        auto s = structure_fixture(1);
        auto d = structure_settings();
        s.densification_gradient_sum[0] = 0;
        s.structure_stats[0].split_k = {4, 1, 1};
        s.ema_log_scale = s.model.raw_scale;
        if (mode) {
            d.structure.probe_split_ratio_threshold = 0.5;
            d.structure.probe_loss_ratio_threshold = 0.8;
            auto &f = s.structure_stats[0];
            f.probe_count[4] = f.probe_count[22] = 2;
            f.probe_high[4] = mode == 1 ? 2 : 1;
            f.probe_high[22] = 2;
            f.probe_loss[4] = 6;
            f.probe_loss[22] = 2;
        }
        auto r = run_structure(s, d);
        assert(r.after == (mode == 0 ? 4 : mode == 1 ? 2 : 1));
        assert(r.split == (mode != 2));
        if (mode == 2) {
            assert(s.model.items[0].position.x == 0 && s.model.items[0].opacity == 0.5f);
            continue;
        }
        for (std::size_t i = 0; i < r.after; ++i) {
            const auto &g = s.model.items[i];
            assert(std::fabs(g.position.x - std::sqrt(12.f) * (float(i) - 1.5f) / 8) < 1e-6f);
            assert(std::fabs(g.scale.x - 0.125f) < 1e-6f && std::fabs(g.scale.y - 0.2f) < 1e-6f);
            assert(std::fabs(g.opacity - 0.25f) < 1e-6f);
            assert(s.ema_log_scale[i] == s.model.raw_scale[i]);
        }
    }
}

void test_invalid_grid_and_gather() {
    auto s = structure_fixture(3);
    s.adam_step = 9;
    s.moment_start_step = {2, 3, 4};
    s.structure_stats[0].split_k = {65535, 1, 1};
    DensityStep step;
    step.kind = DensityKind::Structure;
    DensificationResult result;
    std::string error;
    auto d = structure_settings();
    assert(!apply_densification_event(s, step, d, 1, result, error));
    assert(!error.empty() && s.model.items.size() == 3);
    s.model.items[0].position.x = 3;
    s.model.raw_scale[1][0] = std::log(0.75f);
    s.structure_stats[2].high = 3;
    step.kind = DensityKind::None;
    step.opacity_prune = true;
    d.prune_max_scale = 0.6;
    assert(apply_densification_event(s, step, d, 10, result, error));
    assert(result.after == 2 && s.model.items[0].position.x == 2);
    assert(s.structure_stats[0].high == 3 && s.structure_stats[1].high == 0);
    assert(s.adam[1].position[0].first_moment == 0.7f);
    assert((s.moment_start_step == std::vector<std::uint32_t>{4, 2}));
}

void test_visibility_survives_window_reset() {
    auto s = structure_fixture(2);
    s.adam[1].ever_visible = true;
    s.densification_view_count = {0, 0};
    s.structure_stats.assign(2, {});
    assert(run_structure(s, structure_settings()).pruned == 1);
    assert(s.model.items.front().position.x == 1);
    assert(!s.adam.front().ever_visible);
}

void test_optimizer_prune_protection_and_score() {
    // Ineligible rows do not reduce the reference's max_remove count.
    // The opacity threshold is inclusive. Masked and invalid keys never enter selection.
    const PruneInput eligible{0, 0.25f, 1, 0};
    assert(optimizer_prune_score(eligible, 0.5f, 0.5f) == 2.f);
    assert(std::isinf(optimizer_prune_score(eligible, 0.5f, 0.51f)));
    assert(std::isinf(optimizer_prune_score({0, 1, 1, 1}, 0.5f, 0)));
    assert(std::isinf(optimizer_prune_score({0, 0, 1, 0}, 0.5f, 0)));
    assert(std::isinf(optimizer_prune_score({NAN, 1, 1, 0}, 0.5f, 0)));
    assert(optimizer_prune_score({100, 1, 1, 0}, 0.5f, 0) == 2e6f);
    for (bool reset : {false, true}) {
        auto pair = structure_fixture(2);
        auto settings = structure_settings();
        settings.optimizer_beta2 = 0.9;
        pair.densification_gradient_max[0] = 0;
        pair.adam_step = 100;
        pair.moments_zeroed_step = reset ? 99 : 0;
        pair.moment_start_step = {99, 0};
        pair.adam[0].opacity.second_moment = 0.02f;
        pair.adam[1].opacity.second_moment = 0.10f;
        // Age one corrects 0.02 to 0.2; a global reset makes both ages one.
        assert(run_structure(pair, settings, 0.5).after == 1);
        assert(pair.model.items[0].position.x == (reset ? 1 : 0));
    }
    auto s = structure_fixture(5);
    auto d = structure_settings();
    s.densification_gradient_max[0] = 0;
    s.structure_stats[0].high = 3;
    s.structure_stats[0].importance = 3; // protected by ratio alone
    s.model.raw_opacity[1] = logit_f(0.9f);
    s.adam[0].opacity.second_moment = 0.001f;
    s.adam[1].opacity.second_moment = 0.01f;
    s.adam[2].opacity.second_moment = 0.1f;
    s.adam[3].opacity.second_moment = 0.1f;
    s.moment_start_step.assign(5, 0);
    s.adam_step = 100;
    auto r = run_structure(s, d, 1.0);
    assert(r.pruned == 2 && r.after == 3);
    assert(s.model.items[0].position.x == 0 && s.model.items[1].position.x == 1 &&
           s.model.items[2].position.x == 4);
    for (std::uint32_t start : s.moment_start_step) assert(start == 100);
}

} // namespace

int main() {
    test_invalid_grid_and_gather();
    test_clone_and_custom_prune();
    test_structure_grid_and_probes();
    test_optimizer_prune_protection_and_score();
    test_visibility_survives_window_reset();
    test_long_axis_consistency_score_and_gate();
    test_long_axis_split_gathers_adam_and_sh();
    test_split_requantizes_sh_using_compact_source_rows();
    test_opacity_prune_removes_optimizer_state();
    test_structure_caps_before_decay_and_clears_moments();
    test_decay_and_prune_order();
}
