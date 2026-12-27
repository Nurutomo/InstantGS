#include "adam.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

using namespace instantgs;

namespace {

gaussian_cloud model_fixture() {
    gaussian_cloud model;
    gaussian g{};
    g.position = v3(0.1f, -0.2f, 0.3f);
    g.color = v3(0.4f, 0.5f, 0.6f);
    g.opacity = 0.2f;
    g.scale = v3(0.3f, 0.4f, 0.5f);
    g.rotation = {1.0f, 0.0f, 0.0f, 0.0f};
    model.items.push_back(g);
    model.raw_dc.push_back({{0.1f, 0.2f, 0.3f}});
    model.raw_opacity.push_back(-1.38629436f);
    model.raw_scale.push_back({{std::log(0.3f), std::log(0.4f), std::log(0.5f)}});
    model.raw_rotation.push_back({{1.0f, 0.0f, 0.0f, 0.0f}});
    model.sh_rest.resize(1);
    model.sh_rest[0].fill(0);
    model.sh_rest_exponent.resize(1);
    model.sh_rest_exponent[0].fill(-7);
    return model;
}

void test_e4m3_block_exponent_round_trip() {
    // The reference selects a power-of-two scale so normalized magnitudes fit E4M3's 448 limit.
    constexpr float maximum_finite = 448.0f;
    auto block_exponent = [](float maximum) {
        std::uint32_t bits = 0;
        std::memcpy(&bits, &maximum, sizeof(bits));
        const int exponent = static_cast<int>(bits >> 23) - 127;
        return std::max((bits & 0x7fffffu) <= 0x600000u ? exponent - 8 : exponent - 7, -126);
    };
    const float values[] = {0.0f, 0.003f, 0.5f, 1.0f, 12.0f, 256.0f, 448.0f, 1024.0f};
    for (float value : values) {
        const int exponent = block_exponent(value);
        const float scale = std::ldexp(1.0f, exponent);
        assert(value == 0.0f || value / scale <= maximum_finite * 1.001f);
        assert(exponent >= -126);
    }
}

void test_moments_share_exponents_within_gaussian_block() {
    TrainingModelState state;
    gaussian_cloud model = model_fixture();
    for (int i = 0; i < 31; ++i) {
        model.items.push_back(model.items.front());
        model.raw_dc.push_back(model.raw_dc.front());
        model.raw_opacity.push_back(model.raw_opacity.front());
        model.raw_scale.push_back(model.raw_scale.front());
        model.raw_rotation.push_back(model.raw_rotation.front());
        model.sh_rest.push_back(model.sh_rest.front());
    }
    model.sh_rest_exponent.resize(1);
    model.sh_rest_exponent[0].fill(-7);
    std::string error;
    assert(initialize_adam_state(model, state, error));
    std::vector<GaussianParameterGradient> gradients(model.items.size());
    gradients[0].position.x = 0.001f;
    gradients[1].position.x = 0.25f;
    assert(adam_update(state, gradients, 1, 10, 0, AdamConfig{}, error));
    assert(state.adam[0].position[0].first_moment_exponent ==
           state.adam[1].position[0].first_moment_exponent);
    assert(state.adam[0].position[0].root_moment_exponent ==
           state.adam[1].position[0].root_moment_exponent);
}

void test_dc_root_moment_is_shared_across_rgb_channels() {
    TrainingModelState state;
    state.model = model_fixture();
    std::string error;
    assert(initialize_adam_state(state.model, state, error));
    GaussianParameterGradient gradient;
    gradient.dc = v3(0.25f, -0.1f, 0.05f);
    assert(adam_update(state, {gradient}, 1, 10, 0, AdamConfig{}, error));
    const float root0 = std::sqrt(state.adam[0].dc[0].second_moment);
    assert(root0 == std::sqrt(state.adam[0].dc[1].second_moment));
    assert(root0 == std::sqrt(state.adam[0].dc[2].second_moment));
    assert(state.adam[0].dc[0].root_moment_exponent ==
           state.adam[0].dc[1].root_moment_exponent);
    assert(state.adam[0].dc[1].root_moment_exponent ==
           state.adam[0].dc[2].root_moment_exponent);
    assert(state.adam[0].dc[0].active && state.adam[0].dc[1].active &&
           state.adam[0].dc[2].active);
}

void test_sparse_e4m3_state_stays_frozen_without_gradient() {
    TrainingModelState state;
    state.model = model_fixture();
    std::string error;
    assert(initialize_adam_state(state.model, state, error));
    GaussianParameterGradient active;
    active.position.x = 0.25f;
    AdamConfig config;
    assert(adam_update(state, {active}, 1, 10, 0, config, error));
    const float parameter = state.model.items[0].position.x;
    const AdamElementState saved = state.adam[0].position[0];
    assert(saved.first_moment_e4m3 != 0 && saved.root_moment_e4m3 != 0);
    assert(adam_update(state, {GaussianParameterGradient{}}, 2, 10, 0, config, error));
    assert(state.model.items[0].position.x == parameter);
    assert(state.adam[0].position[0].first_moment_exponent == saved.first_moment_exponent);
    assert(state.adam[0].position[0].root_moment_exponent == saved.root_moment_exponent);
    assert(state.adam[0].position[0].active);
}

void test_sparse_inactive_lane_reblocks_with_live_block() {
    TrainingModelState state;
    gaussian_cloud model = model_fixture();
    for (int i = 0; i < 31; ++i) {
        model.items.push_back(model.items.front());
        model.raw_dc.push_back(model.raw_dc.front());
        model.raw_opacity.push_back(model.raw_opacity.front());
        model.raw_scale.push_back(model.raw_scale.front());
        model.raw_rotation.push_back(model.raw_rotation.front());
        model.sh_rest.push_back(model.sh_rest.front());
    }
    model.sh_rest_exponent.resize(1);
    model.sh_rest_exponent[0].fill(-7);
    std::string error;
    assert(initialize_adam_state(model, state, error));
    std::vector<GaussianParameterGradient> gradients(32);
    AdamConfig config;
    config.beta1 = 0.5f;
    config.beta2 = 0.75f;
    auto set_gradient = [](GaussianParameterGradient &g, float value) {
        g.position.x = value;
        g.dc = v3(value, value, value);
        g.sh_rest[0] = g.sh_rest[15] = g.sh_rest[30] = value;
    };
    set_gradient(gradients[0], 2.0f);
    set_gradient(gradients[1], 2.0f);
    assert(adam_update(state, gradients, 1, 10, 1, config, error));
    const auto &frozen = state.adam[0];
    const auto &live = state.adam[1];
    const float frozen_parameter = state.model.items[0].position.x;
    // Both moments start at exactly one, represented as 256 * 2^-8.
    for (const auto *m : {&live.position[0], &live.dc[0], &live.sh_rest[0]}) {
        assert(m->first_moment == 1.0f && m->second_moment == 1.0f);
        assert(m->first_moment_exponent == -8 && m->root_moment_exponent == -8);
    }
    gradients[0] = {};
    set_gradient(gradients[1], 64.0f);
    assert(adam_update(state, gradients, 2, 10, 1, config, error));
    assert(state.model.items[0].position.x == frozen_parameter);
    for (const auto *m : {&live.position[0], &live.dc[0], &live.sh_rest[0]}) {
        assert(m->updated && m->first_moment_exponent == -3 && m->root_moment_exponent == -3);
        assert(m->first_moment == 32.0f && m->second_moment >= 1024.0f);
    }
    for (const auto *m : {&frozen.position[0], &frozen.dc[0], &frozen.sh_rest[0]}) {
        assert(m->active && !m->updated);
        assert(m->first_moment_exponent == -3 && m->root_moment_exponent == -3);
        assert(m->first_moment == 1.0f && m->second_moment == 1.0f);
    }
}

void test_adam_update_changes_parameters_and_state() {
    TrainingModelState state;
    state.model = model_fixture();
    std::string error;
    assert(initialize_adam_state(state.model, state, error));
    const auto before = state.model.raw_scale[0][0];
    GaussianParameterGradient gradient;
    gradient.log_scale.x = 0.25f;
    std::vector<GaussianParameterGradient> gradients{gradient};
    AdamConfig config;
    config.scale_learning_rate_initial = config.scale_learning_rate_final = 0.01f;
    assert(adam_update(state, gradients, 1, 10, 0, config, error));
    assert(state.adam_step == 1);
    assert(state.model.raw_scale[0][0] != before);
    assert(state.adam[0].log_scale[0].first_moment != 0.0f);
    assert(state.adam[0].log_scale[0].active);
    assert(std::isfinite(state.adam[0].log_scale[0].second_moment));
    assert(state.adam[0].log_scale[0].first_moment_e4m3 != 0);
    assert(state.adam[0].log_scale[0].root_moment_e4m3 != 0);
    const float decoded_first = std::ldexp(
        state.adam[0].log_scale[0].first_moment_e4m3 & 0x80u ? -1.0f : 1.0f,
        state.adam[0].log_scale[0].first_moment_exponent);
    assert(std::isfinite(decoded_first));
}

void test_adam_respects_active_sh_degree() {
    TrainingModelState state;
    state.model = model_fixture();
    std::string error;
    assert(initialize_adam_state(state.model, state, error));
    GaussianParameterGradient gradient;
    gradient.sh_rest[0] = 0.4f;
    gradient.sh_rest[1] = -0.2f;
    const auto before0 = state.model.sh_rest[0][0];
    const auto before_inactive = state.model.sh_rest[0][10];
    AdamConfig config;
    // 2^-7 quantization step is 0.0078, so a step must exceed 0.5 quanta to survive rounding.
    config.sh_rest_learning_rate = 0.1f;
    assert(adam_update(state, {gradient}, 1, 10, 1, config, error));
    assert(state.model.sh_rest[0][0] != before0);
    assert(state.model.sh_rest[0][10] == before_inactive);
}

void test_adam_rejects_bad_gradient_without_mutation() {
    TrainingModelState state;
    state.model = model_fixture();
    std::string error;
    assert(initialize_adam_state(state.model, state, error));
    GaussianParameterGradient gradient;
    gradient.position.x = std::numeric_limits<float>::quiet_NaN();
    const auto before = state.model.items[0].position.x;
    assert(!adam_update(state, {gradient}, 1, 10, 0, AdamConfig{}, error));
    assert(state.model.items[0].position.x == before);
    assert(state.adam_step == 0);
    assert(!error.empty());
}

void test_checkpoint_round_trip() {
    namespace fs = std::filesystem;
    const fs::path root = fs::temp_directory_path() / "instantgs_adam_checkpoint";
    std::error_code ec;
    fs::remove_all(root, ec);
    TrainingModelState state;
    state.model = model_fixture();
    state.moments_zeroed_step = 100;
    std::string error;
    assert(initialize_adam_state(state.model, state, error));
    assert(state.moments_zeroed_step == 0 && state.moment_start_step.at(0) == 0);
    GaussianParameterGradient gradient;
    gradient.log_scale.x = 0.25f;
    gradient.sh_rest[3] = -0.5f;
    assert(adam_update(state, {gradient}, 1, 10, 1, AdamConfig{}, error));
    state.iteration = state.adam_step = 7;
    state.moments_zeroed_step = 2;
    state.moment_start_step = {5};
    state.adam[0].ever_visible = true;
    state.structure_stats.resize(1);
    auto &stats = state.structure_stats.front();
    stats.high = 2; stats.low = 1; stats.importance = 3;
    stats.split_k = {2, 3, 1};
    stats.probe_loss[16] = 0.75f;
    stats.probe_count[16] = 3;
    stats.probe_high[16] = 2;
    state.densification_gradient_sum = {0.125f};
    state.densification_gradient_max = {0.75f};
    state.densification_view_count = {4};
    assert(training_checkpoint_save(root.string(), 7, state, error));

    TrainingModelState restored;
    assert(training_checkpoint_load(root.string(), 7, restored, error));
    assert(restored.adam_step == state.adam_step);
    assert(restored.iteration == 7 && restored.adam[0].ever_visible);
    assert(restored.moments_zeroed_step == 2 && restored.moment_start_step == state.moment_start_step);
    for (auto ages : {std::vector<std::uint32_t>{}, std::vector<std::uint32_t>{1, 2}, std::vector<std::uint32_t>{8}}) {
        auto bad = state;
        bad.moment_start_step = ages;
        assert(!training_checkpoint_save(root.string(), 8, bad, error));
    }
    auto bad = state;
    bad.moments_zeroed_step = 8;
    assert(!training_checkpoint_save(root.string(), 8, bad, error));
    assert(!fs::exists(root / "point_cloud" / "iteration_8"));
    assert(restored.structure_stats.size() == 1);
    const auto &saved = restored.structure_stats.front();
    assert(saved.high == 2 && saved.low == 1 && saved.importance == 3);
    assert(saved.split_k == stats.split_k && saved.probe_loss == stats.probe_loss);
    assert(saved.probe_count == stats.probe_count && saved.probe_high == stats.probe_high);
    assert(restored.densification_gradient_sum == state.densification_gradient_sum);
    assert(restored.densification_gradient_max == state.densification_gradient_max);
    assert(restored.densification_view_count == state.densification_view_count);
    assert(restored.adam.size() == state.adam.size());
    assert(restored.model.raw_scale[0][0] == state.model.raw_scale[0][0]);
    assert(restored.adam[0].log_scale[0].first_moment == state.adam[0].log_scale[0].first_moment);
    assert(restored.adam[0].log_scale[0].second_moment == state.adam[0].log_scale[0].second_moment);
    assert(restored.model.sh_rest[0][3] == state.model.sh_rest[0][3]);
    assert(restored.model.sh_rest_exponent[0][3] == state.model.sh_rest_exponent[0][3]);

    assert(!training_checkpoint_load(root.string(), 8, restored, error));

    const fs::path sidecar = root / "point_cloud" / "iteration_7" / "optimizer_state.bin";
    {
        std::ofstream append(sidecar, std::ios::binary | std::ios::app);
        append.put('x');
    }
    TrainingModelState rejected;
    assert(!training_checkpoint_load(root.string(), 7, rejected, error));
    assert(error.find("trailing data") != std::string::npos);
    fs::resize_file(sidecar, fs::file_size(sidecar) - 1);
    std::ifstream source(sidecar, std::ios::binary);
    std::string bytes{std::istreambuf_iterator<char>(source), {}};
    source.close();
    for (auto offset : {48, 52}) {
        auto invalid = bytes;
        invalid[offset] = 8;
        std::ofstream(sidecar, std::ios::binary) << invalid;
        assert(!training_checkpoint_load(root.string(), 7, restored, error));
        assert(restored.moments_zeroed_step == 2 && restored.moment_start_step[0] == 5);
    }
    bytes.erase(48, 9); // v5 lacked reset steps and visibility.
    bytes[4] = 5;
    std::ofstream(sidecar, std::ios::binary) << bytes;
    assert(training_checkpoint_load(root.string(), 7, restored, error));
    assert(restored.structure_stats.size() == 1 && restored.moments_zeroed_step == 0);
    assert(restored.moment_start_step.at(0) == 0);
    // Version 4 ends before the presence flag and 87 words of structure stats.
    fs::resize_file(sidecar, fs::file_size(sidecar) - 4 * 88);
    std::fstream v4(sidecar, std::ios::binary | std::ios::in | std::ios::out);
    v4.seekp(4); v4.put(4); v4.close();
    assert(training_checkpoint_load(root.string(), 7, restored, error));
    assert(restored.structure_stats.empty() && restored.densification_view_count[0] == 4);
    // Version 3 ends immediately after the EMA fields.
    fs::resize_file(sidecar, fs::file_size(sidecar) - 12);
    std::fstream old(sidecar, std::ios::binary | std::ios::in | std::ios::out);
    old.seekp(4); old.put(3); old.close();
    assert(training_checkpoint_load(root.string(), 7, restored, error));
    assert(restored.densification_view_count[0] == 0);
    fs::remove_all(root, ec);
}

} // namespace

int main() {
    test_e4m3_block_exponent_round_trip();
    test_moments_share_exponents_within_gaussian_block();
    test_dc_root_moment_is_shared_across_rgb_channels();
    test_sparse_e4m3_state_stays_frozen_without_gradient();
    test_sparse_inactive_lane_reblocks_with_live_block();
    test_adam_update_changes_parameters_and_state();
    test_adam_respects_active_sh_degree();
    test_adam_rejects_bad_gradient_without_mutation();
    test_checkpoint_round_trip();
}
