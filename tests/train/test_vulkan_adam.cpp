#include "vulkan_adam.hpp"
#include "vulkan_prune.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>

using namespace instantgs;

namespace {
void check(bool ok, const std::string &message) {
    if (!ok) throw std::runtime_error(message);
}

void near(float a, float b) {
    check(std::abs(a - b) <= 2e-6f * (1 + std::abs(a)),
          std::to_string(a) + " != " + std::to_string(b));
}

void compare(const AdamElementState &a, const AdamElementState &b) {
    check(a.active == b.active && a.updated == b.updated, "sparse flags");
    check(a.first_moment_exponent == b.first_moment_exponent &&
          a.root_moment_exponent == b.root_moment_exponent, "block exponents");
    check(a.first_moment_e4m3 == b.first_moment_e4m3 &&
          a.root_moment_e4m3 == b.root_moment_e4m3,
          "E4M3 bytes first " + std::to_string(int(a.first_moment_e4m3)) + "/" +
          std::to_string(int(b.first_moment_e4m3)) + " root " +
          std::to_string(int(a.root_moment_e4m3)) + "/" + std::to_string(int(b.root_moment_e4m3)));
    near(a.first_moment, b.first_moment);
    near(a.second_moment, b.second_moment);
}

void prune_event(VulkanPruneScorer &scorer) {
    gaussian_cloud model;
    model.items.resize(4);
    model.raw_dc.resize(4);
    model.raw_opacity.resize(4);
    model.raw_scale.resize(4);
    model.raw_rotation.resize(4, {1, 0, 0, 0});
    TrainingModelState state;
    std::string error;
    check(initialize_adam_state(model, state, error), error);
    state.adam_step = 100;
    state.moment_start_step[0] = 99;
    for (int i = 0; i < 4; ++i) {
        state.model.items[i].position.x = float(i);
        state.adam[i].ever_visible = i != 2;
        state.adam[i].opacity.second_moment = i == 0 ? 0.02f : i == 1 ? 0.1f : 0.f;
    }
    DensitySettings settings;
    settings.optimizer_beta2 = 0.9;
    DensityStep step;
    step.kind = DensityKind::StructureWithOptimizerPrune;
    step.optimizer_prune_fraction = 1;
    DensificationResult result;
    VulkanPruneScorer uninitialized;
    check(!apply_densification_event(state, step, settings, 1, result, error, &uninitialized),
          "failed dispatch must not fall back to CPU");
    check(apply_densification_event(state, step, settings, 1, result, error, &scorer), error);
    check(result.pruned == 2 && result.after == 2 && state.model.items[0].position.x == 0 &&
          state.model.items[1].position.x == 3, "age correction, invisible and zero-moment masks");
}

void rounding(VulkanAdam &optimizer) {
    gaussian_cloud model;
    model.items.resize(5);
    model.raw_dc.resize(5);
    model.raw_opacity.resize(5);
    model.raw_scale.resize(5);
    model.raw_rotation.resize(5, {1, 0, 0, 0});
    TrainingModelState state;
    std::string error;
    check(initialize_adam_state(model, state, error), error);
    AdamConfig config;
    config.beta1 = 0;
    std::vector<GaussianParameterGradient> grad(5);
    // The maximum fixes exponent zero. Check both tie directions and signed underflow.
    const float values[] = {448.f, 1.0625f, 1.1875f, -1.f / 1024, 3.f / 1024};
    const int expected[] = {126, 56, 58, 128, 2};
    for (int i = 0; i < 5; ++i) grad[i].position.x = values[i];
    check(optimizer.update(state, grad, 1, 1, 0, config, error), error);
    for (int i = 0; i < 5; ++i)
        check(state.adam[i].position[0].first_moment_e4m3 == expected[i], "E4M3 tie rounding");
}

void shared_root_oracle(VulkanAdam &optimizer) {
    constexpr int n = 32;
    gaussian_cloud model;
    model.items.resize(n);
    model.raw_dc.resize(n, {0, 0, 0});
    model.raw_opacity.resize(n, 0);
    model.raw_scale.resize(n, {0, 0, 0});
    model.raw_rotation.resize(n, {1, 0, 0, 0});
    TrainingModelState state;
    std::string error;
    check(initialize_adam_state(model, state, error), error);
    AdamConfig config;
    config.beta1 = 0.0f;
    config.beta2 = 0.75f;
    config.epsilon = 1.0e-8f;
    config.dc_learning_rate = 0.01f;
    config.sparse_gradient_threshold = 1.0e-12f;
    std::vector<GaussianParameterGradient> gradients(n);
    for (auto &g : gradients) {
        g.position = g.log_scale = v3(0.65625f, 0.65625f, 0.65625f);
        g.rotation = {0.65625f, 0.65625f, 0.65625f, 0.65625f};
    }
    gradients[0].dc = v3(0.5f, 0.4f, 0.3f);
    check(optimizer.update(state, gradients, 1, 2, 0, config, error), error);

    // Upstream sharedSecondMomentStep uses (1-beta2)/3 * sum(g^2) for the shared root.
    const float old_root = std::sqrt((1.0f - config.beta2) / 3.0f * (0.25f + 0.16f + 0.09f));
    std::uint32_t hash_state = 747796405u + 2891336453u;
    const std::uint32_t hash_word = ((hash_state >> ((hash_state >> 28u) + 4u)) ^ hash_state) * 277803737u;
    const std::uint32_t h = ((hash_word >> 22u) ^ hash_word) + 72u * 2360945575u;
    const float u = float(h >> 8) * (1.0f / 16777216.0f);
    std::uint32_t root_bits = 0;
    std::memcpy(&root_bits, &old_root, sizeof(root_bits));
    const int root_exp = std::max(-126, int(root_bits >> 23) - 127 -
        ((root_bits & 0x7fffffu) <= 0x600000u ? 8 : 7));
    const float scaled = std::ldexp(old_root, -root_exp);
    const int e = std::max(int(std::ilogb(scaled)), -6);
    const float step_size = std::ldexp(1.0f, e - 3);
    const float rounded = std::min(std::floor(scaled / step_size + u) * step_size, 448.0f);
    auto e4m3 = [](float value) {
        std::uint8_t best = 0;
        float distance = value;
        for (std::uint8_t code = 1; code <= 0x7e; ++code) {
            const int exp = (code >> 3) & 15, mantissa = code & 7;
            const float candidate = exp == 0 ? std::ldexp(float(mantissa), -9)
                                              : std::ldexp(1.0f + mantissa / 8.0f, exp - 7);
            const float delta = std::fabs(value - candidate);
            if (delta < distance || (delta == distance && (code & 1u) == 0u)) {
                best = code; distance = delta;
            }
        }
        return best;
    };
    // beta2=0.75 gives root 0.328125, halfway between codes 122 and 123 at -10.
    for (unsigned i = 0; i < n; ++i) {
        auto verify = [&](const auto &group, unsigned base) {
            for (unsigned k = 0; k < group.size(); ++k) {
                const std::uint32_t draw = ((hash_word >> 22u) ^ hash_word) +
                    i * 2882110345u + (base + k) * 2360945575u;
                check(group[k].root_moment_exponent == -10 &&
                      group[k].root_moment_e4m3 == 122 + (draw >> 31),
                      "Adam root stream must include component offset");
            }
        };
        verify(state.adam[i].position, 64);
        verify(state.adam[i].log_scale, 88);
        verify(state.adam[i].rotation, 96);
    }
    const auto &moment = state.adam[0].dc[0];
    check(moment.root_moment_exponent == root_exp, "shared-root block exponent");
    check(moment.root_moment_e4m3 == e4m3(rounded), "shared-root stochastic quantization");
    check(state.adam[0].dc[1].root_moment_e4m3 == moment.root_moment_e4m3 &&
          state.adam[0].dc[2].root_moment_e4m3 == moment.root_moment_e4m3,
          "shared DC root uses one shared rounding draw");

    gaussian_cloud sh_model = model;
    sh_model.sh_rest.resize(n);
    sh_model.sh_rest_exponent.resize(1);
    sh_model.sh_rest_exponent[0].fill(-7);
    TrainingModelState sh_state;
    check(initialize_adam_state(sh_model, sh_state, error), error);
    std::vector<GaussianParameterGradient> sh_gradients(n);
    for (auto &gradient : sh_gradients) {
        gradient.sh_rest[0] = 0.5f;
        gradient.sh_rest[15] = 0.4f;
        gradient.sh_rest[30] = 0.3f;
    }
    check(optimizer.update(sh_state, sh_gradients, 1, 2, 1, config, error), error);
    const auto &sh0 = sh_state.adam[0].sh_rest[0];
    const auto &sh1 = sh_state.adam[0].sh_rest[15];
    const auto &sh2 = sh_state.adam[0].sh_rest[30];
    const std::uint32_t sh_hash = (hash_word >> 22u) ^ hash_word;
    const float sh_u = float(sh_hash >> 8) * (1.0f / 16777216.0f);
    const float sh_rounded = std::min(std::floor(scaled / step_size + sh_u) * step_size, 448.0f);
    check(sh0.root_moment_exponent == root_exp &&
          sh0.root_moment_e4m3 == e4m3(sh_rounded),
          "SH root must use stream coefficient * 3");
    check(sh0.root_moment_e4m3 == sh1.root_moment_e4m3 &&
          sh0.root_moment_e4m3 == sh2.root_moment_e4m3,
          "shared SH root must use one rounding stream per coefficient");

    TrainingModelState mixed_state;
    check(initialize_adam_state(sh_model, mixed_state, error), error);
    for (auto &gradient : sh_gradients) {
        gradient = {};
        gradient.sh_rest[0] = 0.5f;
    }
    check(optimizer.update(mixed_state, sh_gradients, 1, 2, 1, config, error), error);
    const auto &mixed0 = mixed_state.adam[0].sh_rest[0];
    const auto &mixed1 = mixed_state.adam[0].sh_rest[15];
    check(mixed0.root_moment_e4m3 == mixed1.root_moment_e4m3 &&
          mixed0.root_moment_exponent == mixed1.root_moment_exponent,
          "inactive SH channel root " + std::to_string(int(mixed1.root_moment_e4m3)) + "/" +
          std::to_string(int(mixed1.root_moment_exponent)) + " vs live " +
          std::to_string(int(mixed0.root_moment_e4m3)) + "/" +
          std::to_string(int(mixed0.root_moment_exponent)));

    using Mask = GaussianParameterGradient::RenderMask;
    sh_gradients.assign(n, {});
    for (auto &g : sh_gradients) g.render_mask = Mask::Inactive;
    sh_gradients[0].render_mask = Mask::Active;
    sh_gradients[1].entropy_inverse_counts = 1.f;
    config.beta1 = 0.5f;
    config.scale_regularization = 0.01f;
    config.opacity_entropy_weight = 0.01f;
    const auto previous = mixed_state.model;
    check(optimizer.update(mixed_state, sh_gradients, 2, 2, 1, config, error), error);
    check(mixed_state.adam[0].sh_rest[15].updated && mixed_state.adam[0].position[2].updated &&
          mixed_state.model.sh_rest[0][0] != previous.sh_rest[0][0], "active row must advance momentum");
    check(!mixed_state.adam[1].sh_rest[0].updated && mixed_state.adam[1].opacity.updated &&
          !mixed_state.adam[2].opacity.updated && mixed_state.model.raw_scale[1] == previous.raw_scale[1],
          "entropy-only row must not update scale or SH");
    // An untouched block must not even normalize its existing PLY representation.
    for (auto &g : sh_gradients) g = {};
    for (auto &g : sh_gradients) g.render_mask = Mask::Inactive;
    mixed_state.model.sh_rest_exponent[0][1] = -7;
    mixed_state.model.sh_rest[0][1] = 3;
    check(optimizer.update(mixed_state, sh_gradients, 3, 3, 1, config, error), error);
    check(mixed_state.model.sh_rest_exponent[0][1] == -7 && mixed_state.model.sh_rest[0][1] == 3,
          "inactive block must preserve SH codes and exponents");
    config.beta1 = config.scale_regularization = config.opacity_entropy_weight = 0.f;
    sh_gradients.assign(n, {});
    config.sh_rest_learning_rate = 0.0003f;
    TrainingModelState parameter_state;
    check(initialize_adam_state(sh_model, parameter_state, error), error);
    for (auto &gradient : sh_gradients) {
        gradient.sh_rest[0] = 0.5f;
        gradient.sh_rest[15] = 0.5f;
        gradient.sh_rest[30] = 0.5f;
    }
    check(optimizer.update(parameter_state, sh_gradients, 1, 2, 1, config, error), error);
    const float parameter = -config.sh_rest_learning_rate;
    std::uint32_t parameter_bits = 0;
    std::memcpy(&parameter_bits, &parameter, sizeof(parameter_bits));
    const std::uint32_t absolute_bits = parameter_bits & 0x7fffffffu;
    const std::uint32_t mantissa = absolute_bits & 0x7fffffu;
    const int exponent = std::max(int(absolute_bits >> 23) - 127 - (mantissa <= 0x7e0000u ? 6 : 5), -126);
    auto expected_channel = [&](std::uint32_t stream) {
        const std::uint32_t parameter_hash =
            ((hash_word >> 22u) ^ hash_word) + stream * 2360945575u;
        const float parameter_uniform = float(parameter_hash >> 8) * (1.0f / 16777216.0f);
        return std::clamp(int(std::floor(std::ldexp(parameter, -exponent) + parameter_uniform)), -128, 127);
    };
    check(parameter_state.model.sh_rest[0][0] == expected_channel(128u) &&
          parameter_state.model.sh_rest[0][15] == expected_channel(129u) &&
          parameter_state.model.sh_rest[0][30] == expected_channel(130u) &&
          parameter_state.model.sh_rest_exponent[0][0] == exponent &&
          parameter_state.model.sh_rest_exponent[0][15] == exponent &&
          parameter_state.model.sh_rest_exponent[0][30] == exponent,
          "SH parameter must use upstream stochastic signed-byte rounding");
}

void residency(VulkanAdam &optimizer) {
    gaussian_cloud model;
    constexpr int n = 16385; // Multiple transfer ranges and a one-lane SH tail.
    model.items.resize(n);
    model.raw_dc.resize(n);
    model.raw_opacity.resize(n);
    model.raw_scale.resize(n);
    model.raw_rotation.resize(n, {1, 0, 0, 0});
    model.sh_rest.resize(n);
    model.sh_rest_exponent.resize((n + 31) / 32);
    TrainingModelState state;
    std::string error;
    check(initialize_adam_state(model, state, error), error);
    std::vector<GaussianParameterGradient> gradients(n);
    gradients.back().position.x = 0.25f;
    gradients.back().sh_rest[0] = 0.25f;
    auto advance = [&](bool reuse) {
        auto reference = state;
        auto step = state.adam_step + 1;
        check(adam_update(reference, gradients, step, 10, 1, {}, error), error);
        check(optimizer.update(state, gradients, step, 10, 1, {}, error), error);
        check(optimizer.reused_batches() == (reuse ? 1u : 0u), "unexpected resident state reuse");
        near(reference.model.items.back().position.x, state.model.items.back().position.x);
        compare(reference.adam.back().position[0], state.adam.back().position[0]);
        check(reference.model.sh_rest == state.model.sh_rest &&
              reference.model.sh_rest_exponent == state.model.sh_rest_exponent, "resident SH mismatch");
    };
    advance(false);
    auto checkpoint = state;
    advance(true);
    advance(true);
    state.model.items.back().position.x += 1.f;
    advance(false);
    state.adam.back().position[0] = {};
    advance(false);
    state.model.sh_rest_exponent.back()[0] = -3;
    state.model.sh_rest.back()[0] = 7;
    advance(false);
    state = checkpoint;
    advance(false);
    advance(true);
    auto expected = state;
    const auto first = state.adam.back().position[0].first_moment;
    for (int step = 4; step <= 6; ++step) {
        check(adam_update(expected, gradients, step, 6, 1, {}, error), error);
        check(optimizer.update(state, gradients, step, 6, 1, {}, error, step < 6), error);
        check(optimizer.reused_batches() == 1, "resident sequence re-uploaded moments");
        if (step < 6) check(state.adam.back().position[0].first_moment == first, "early moment readback");
        near(expected.model.items.back().position.x, state.model.items.back().position.x);
        check(expected.model.sh_rest == state.model.sh_rest &&
              expected.model.sh_rest_exponent == state.model.sh_rest_exponent, "compact SH mismatch");
    }
    compare(expected.adam.back().position[0], state.adam.back().position[0]);
    compare(expected.adam.back().sh_rest[0], state.adam.back().sh_rest[0]);
}

void resize_batches(VulkanAdam &optimizer, VulkanContext &context) {
    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(context.physical_device(), &props);
    const auto batch = props.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU ? 32768u : VulkanAdam::batch_size(14);
    static_assert(VulkanAdam::batch_size(14) > 32768 && VulkanAdam::batch_size(14) % 32 == 0);
    static_assert(VulkanAdam::batch_size(59) >= 55000);
    static_assert(VulkanAdam::batch_size(59) * 59ull * 40 <= 128ull * 1024 * 1024);
    TrainingModelState state;
    std::vector<GaussianParameterGradient> gradients;
    std::string error;
    auto advance = [&](std::size_t n, std::size_t reused) {
        auto &model = state.model;
        model.items.resize(n);
        model.raw_dc.resize(n);
        model.raw_opacity.resize(n);
        model.raw_scale.resize(n);
        model.raw_rotation.resize(n, {1, 0, 0, 0});
        state.adam.resize(n);
        gradients.resize(n);
        gradients.back().position.x = 0.25f;
        const auto before = model.items.back().position.x;
        check(optimizer.update(state, gradients, state.adam_step + 1, 6, 0, {}, error), error);
        check(optimizer.reused_batches() == reused, "unexpected batch reuse after resize");
        check(model.items.back().position.x < before && state.adam.back().position[0].updated,
              "tail update missing");
    };
    advance(batch + 1, 0);
    advance(batch + 1, 2);
    advance(batch + 2, 1);
    advance(batch, 1);
    advance(batch + 1, 1);
    advance(batch + 1, 2);
}

void parity(VulkanAdam &optimizer, AdamConfig config) {
    constexpr int n = 35; // Full block and a nonuniform tail.
    gaussian_cloud model;
    model.items.resize(n);
    model.raw_dc.resize(n, {0.1f, -0.2f, 0.3f});
    model.raw_opacity.resize(n, -1.25f);
    model.raw_scale.resize(n, {-2, -3, -4});
    model.raw_rotation.resize(n, {1, 0, 0, 0});
    TrainingModelState host;
    std::string error;
    check(initialize_adam_state(model, host, error), error);
    auto gpu = host;
    std::vector<GaussianParameterGradient> gradients(n);
    config.sparse_gradient_threshold = 1e-6f;
    config.scale_regularization = 0.001f;
    config.opacity_entropy_weight = 0.01f;
    for (int step = 1; step <= 4; ++step) {
        for (int i = 0; i < n; ++i) {
            auto &d = gradients[i];
            d = {};
            d.entropy_inverse_counts = i % 2 ? 0.75f : 0.f;
            if ((step == 2 && i % 2 == 0) || step == 4) continue;
            float x = (i + 1) * (step == 2 ? 4.f : i >= 32 ? 0.00001f : 0.013f);
            d.position = v3(x, -x, 1e-6f);
            d.dc = v3(-x, i % 2 ? x * 0.3f : 0.f, x * 2);
            d.opacity_logit = -x;
            d.log_scale = v3(x, x * 0.2f, -x);
            d.rotation = {x, -x, 2*x, -3*x};
            for (int k = 0; k < 45; ++k) d.sh_rest[k] = (k % 7 - 3) * x;
        }
        const int degree = step == 1 ? 1 : step == 4 ? 0 : 3;
        auto no_penalty = host;
        auto plain = config;
        plain.opacity_entropy_weight = 0;
        check(adam_update(no_penalty, gradients, step, 4, degree, plain, error), error);
        check(adam_update(host, gradients, step, 4, degree, config, error), error);
        check(optimizer.update(gpu, gradients, step, 4, degree, config, error), error);
        near(no_penalty.model.raw_opacity[0], gpu.model.raw_opacity[0]);
        if (step == 1) check(no_penalty.model.raw_opacity[1] != gpu.model.raw_opacity[1], "visible entropy missing");
        check(host.adam_step == gpu.adam_step && host.iteration == gpu.iteration, "step");
        check(host.model.sh_rest == gpu.model.sh_rest &&
              host.model.sh_rest_exponent == gpu.model.sh_rest_exponent, "SH parameters");
        for (int i = 0; i < n; ++i) {
            const auto &a = host.adam[i], &b = gpu.adam[i];
            const auto &p = host.model.items[i], &q = gpu.model.items[i];
            near(p.position.x, q.position.x);
            near(p.position.y, q.position.y);
            near(p.position.z, q.position.z);
            near(p.color.y, q.color.y);
            near(p.opacity, q.opacity);
            near(p.scale.z, q.scale.z);
            near(host.model.raw_opacity[i], gpu.model.raw_opacity[i]);
            compare(a.opacity, b.opacity);
            for (int k = 0; k < 3; ++k) {
                near(host.model.raw_dc[i][k], gpu.model.raw_dc[i][k]);
                near(host.model.raw_scale[i][k], gpu.model.raw_scale[i][k]);
                compare(a.position[k], b.position[k]);
                compare(a.dc[k], b.dc[k]);
                compare(a.log_scale[k], b.log_scale[k]);
            }
            for (int k = 0; k < 4; ++k) {
                near(host.model.raw_rotation[i][k], gpu.model.raw_rotation[i][k]);
                compare(a.rotation[k], b.rotation[k]);
            }
            for (int k = 0; k < 45; ++k) compare(a.sh_rest[k], b.sh_rest[k]);
        }
    }
    gradients.back().sh_rest[44] = std::numeric_limits<float>::quiet_NaN();
    check(!optimizer.update(gpu, gradients, 5, 6, 0, config, error) && gpu.adam_step == 4,
          "nonfinite gradient accepted");
}
} // namespace

int main() {
    VulkanContext context;
    std::string error;
    if (!context.initialize(error)) {
        std::cerr << "Vulkan unavailable: " << error << '\n';
        return 77;
    }
    VulkanPruneScorer scorer;
    std::vector<PruneInput> inputs(131, {0, 0.25f, 1, 0});
    inputs[1].excluded = 1;
    inputs[2].opacity_logit = -1;
    inputs[3].second_moment = 0;
    inputs[4].second_moment = -1;
    inputs[5].opacity_logit = 100;
    inputs[6].opacity_logit = std::numeric_limits<float>::quiet_NaN();
    inputs.back() = {1, 0.01f, 50, 0};
    std::vector<float> scores;
    check(scorer.initialize(context, error), error);
    prune_event(scorer);
    check(scorer.score(inputs, 0.9f, 0.5f, scores, error), error);
    check(scores.size() == inputs.size(), "prune score count");
    for (std::size_t i = 0; i < inputs.size(); ++i) {
        float expected = optimizer_prune_score(inputs[i], 0.9f, 0.5f);
        if (std::isinf(expected)) check(scores[i] == expected, "excluded prune score");
        else near(expected, scores[i]);
    }
    VulkanAdam optimizer;
    check(optimizer.initialize(context, error), error);
    residency(optimizer);
    resize_batches(optimizer, context);
    rounding(optimizer);
    shared_root_oracle(optimizer);
    AdamConfig config;
    parity(optimizer, config);
    config.quantized_sparse = false;
    parity(optimizer, config);
}
