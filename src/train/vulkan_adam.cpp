#include "vulkan_adam.hpp"
#include "loss.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace instantgs {
namespace {
using Word = std::uint32_t;
struct Push {
    Word count, base, components, step, sparse;
    float beta1, beta2, correction1, correction2_sqrt, epsilon, threshold;
    float xyz_lr, dc_lr, opacity_lr, scale_lr, rotation_lr, sh_lr;
    float scale_penalty, entropy, cutoff, limit;
};

// Matching std430 records in adam.comp. Only the four byte fields are packed.
struct Input {
    float parameter, gradient, first, second;
    Word packed, enabled;
    float entropy_inverse_counts;
};
struct Output {
    float parameter, first, second;
    Word packed, flags;
};
static_assert(sizeof(Input) == 28 && sizeof(Output) == 20);

Word pack(const AdamElementState &m) {
    return m.first_moment_e4m3 | (Word(m.root_moment_e4m3) << 8) |
           (Word(std::uint8_t(m.first_moment_exponent)) << 16) |
           (Word(std::uint8_t(m.root_moment_exponent)) << 24);
}

void refresh(gaussian_cloud &model, std::size_t i) {
    auto &g = model.items[i];
    const auto &dc = model.raw_dc[i], &s = model.raw_scale[i];
    const auto &q = model.raw_rotation[i];
    g.color = v3(0.5f + 0.2820947918f * dc[0], 0.5f + 0.2820947918f * dc[1],
                 0.5f + 0.2820947918f * dc[2]);
    g.opacity = sigmoid_f(model.raw_opacity[i]);
    g.scale = v3(std::exp(s[0]), std::exp(s[1]), std::exp(s[2]));
    g.rotation = quat_normalize({q[0], q[1], q[2], q[3]});
}
} // namespace

bool VulkanAdam::initialize(VulkanContext &context, std::string &error) {
    return pipeline_.initialize(context, "adam.comp.spv", sizeof(Push), error);
}

bool VulkanAdam::update(TrainingModelState &state,
                        const std::vector<GaussianParameterGradient> &gradient,
                        std::uint64_t iteration, std::uint64_t total_iterations, int sh_degree,
                        const AdamConfig &c, std::string &error) {
    float xyz_lr, scale_lr, rotation_lr;
    if (!prepare_adam_update(state, gradient, iteration, total_iterations, sh_degree, c,
                             xyz_lr, scale_lr, rotation_lr, error)) return false;
    auto &model = state.model;
    const Word coefficients = model.sh_rest.empty() ? 0 : sh_degree * (sh_degree + 2);
    const Word components = 14 + 3 * coefficients;
    const auto step = state.adam_step + 1;
    Push push{0, 0, components, Word(step), c.quantized_sparse, c.beta1, c.beta2,
              1.f - std::pow(c.beta1, float(step)), std::sqrt(1.f - std::pow(c.beta2, float(step))),
              c.epsilon, c.sparse_gradient_threshold, xyz_lr, c.dc_learning_rate,
              c.opacity_learning_rate, scale_lr, rotation_lr, c.sh_rest_learning_rate,
              c.scale_regularization, c.opacity_entropy_weight,
              c.entropy_probability_cutoff, c.normalized_penalty_limit};

    // Keep each dispatch within Vulkan's minimum 65535 groups and 128 MiB per buffer.
    constexpr Word batch = 32 * 1024;
    std::vector<Word> input, output;
    for (std::size_t base = 0; base < gradient.size(); base += batch) {
        push.base = Word(base);
        push.count = std::min<std::size_t>(batch, gradient.size() - base);
        input.resize(push.count * components * sizeof(Input) / sizeof(Word));
        output.resize(push.count * components * sizeof(Output) / sizeof(Word));
        auto transfer = [&](bool upload) {
            for (Word lane = 0; lane < push.count; ++lane) {
                const auto i = base + lane;
                auto &a = state.adam[i];
                auto &p = model.items[i].position;
                const auto &d = gradient[i];
                Word index = lane;
                auto element = [&](float &value, float grad, AdamElementState &m) {
                    Output result{};
                    if (upload) {
                        Input src{value, grad, m.first_moment, m.second_moment, pack(m),
                                  Word(m.active) | (Word(d.render_mask) << 1), d.entropy_inverse_counts};
                        std::memcpy(input.data() + index * (sizeof(Input) / sizeof(Word)),  &src, sizeof(src));
                    } else {
                        std::memcpy(&result, output.data() + index * 5, sizeof(result));
                        value = result.parameter;
                        m.first_moment = result.first;
                        m.second_moment = result.second;
                        m.first_moment_e4m3 = std::uint8_t(result.packed);
                        m.root_moment_e4m3 = std::uint8_t(result.packed >> 8);
                        m.first_moment_exponent = std::int8_t(result.packed >> 16);
                        m.root_moment_exponent = std::int8_t(result.packed >> 24);
                        m.active = result.flags & 1;
                        m.updated = result.flags & 2;
                    }
                    index += push.count;
                    return result.flags;
                };
                const float ema_weight = ema_weight_;
                const float old_opacity = model.raw_opacity[i];
                const auto old_scale = model.raw_scale[i];
                auto apply_ema = [&]() {
                    if (ema_weight == 0.0f) return;
                    if (!state.ema_opacity_logits.empty()) {
                        const float delta = model.raw_opacity[i] - old_opacity;
                        state.ema_opacity_logits[i] = round_to_half(
                            std::fma(-delta, ema_weight, state.ema_opacity_logits[i]));
                    }
                    if (!state.ema_log_scale.empty()) for (int k = 0; k < 3; ++k) {
                        const float delta = model.raw_scale[i][k] - old_scale[k];
                        state.ema_log_scale[i][k] = round_to_half(
                            std::fma(-delta, ema_weight, state.ema_log_scale[i][k]));
                    }
                };
                element(p.x, d.position.x, a.position[0]);
                element(p.y, d.position.y, a.position[1]);
                element(p.z, d.position.z, a.position[2]);
                element(model.raw_dc[i][0], d.dc.x, a.dc[0]);
                element(model.raw_dc[i][1], d.dc.y, a.dc[1]);
                element(model.raw_dc[i][2], d.dc.z, a.dc[2]);
                element(model.raw_opacity[i], d.opacity_logit, a.opacity);
                element(model.raw_scale[i][0], d.log_scale.x, a.log_scale[0]);
                element(model.raw_scale[i][1], d.log_scale.y, a.log_scale[1]);
                element(model.raw_scale[i][2], d.log_scale.z, a.log_scale[2]);
                for (int k = 0; k < 4; ++k)
                    element(model.raw_rotation[i][k], d.rotation[k], a.rotation[k]);
                for (int channel = 0; channel < 3; ++channel) {
                    for (Word j = 0; j < 15; ++j) {
                        const Word k = channel * 15 + j;
                        if (j >= coefficients) {
                            if (!upload) a.sh_rest[k].updated = false;
                            continue;
                        }
                        auto &code = model.sh_rest[i][k];
                        auto &exponent = model.sh_rest_exponent[i / 32][k];
                        float value = upload ? std::ldexp(float(code), exponent) : 0.f;
                        const auto flags = element(value, d.sh_rest[k], a.sh_rest[k]);
                        if (!upload && !(flags & 4u)) {
                            code = std::int8_t(value);
                            exponent = std::int8_t(flags >> 8);
                        }
                    }
                }
                if (!upload) { refresh(model, i); apply_ema(); }
            }
        };
        transfer(true);
        if (!dispatch_words(pipeline_, input, output, &push, ((push.count + 31) / 32) * components,
                            error)) return false;
        transfer(false);
    }
    state.adam_step = step;
    state.iteration = iteration;
    error.clear();
    return true;
}
} // namespace instantgs
