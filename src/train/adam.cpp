#include "adam.hpp"

#include "ply.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <numeric>

namespace instantgs {
namespace {

bool fail(std::string &error, const char *message) {
    error = message;
    return false;
}

bool finite_config(const AdamConfig &c) {
    const float values[] = {c.beta1, c.beta2, c.epsilon, c.sparse_gradient_threshold, c.dc_learning_rate,
        c.sh_rest_learning_rate, c.opacity_learning_rate, c.scale_learning_rate_initial,
        c.scale_learning_rate_final, c.rotation_learning_rate_initial,
        c.rotation_learning_rate_final, c.position_learning_rate_initial,
        c.position_learning_rate_final, c.position_lr_spatial_scale,
        c.scale_regularization, c.opacity_entropy_weight,
        c.normalized_penalty_limit, c.entropy_probability_cutoff,
        c.opacity_prune_min, c.maximum_scale, c.sparse_gradient_threshold};
    for (float v : values) if (!std::isfinite(v)) return false;
    return c.beta1 >= 0.0f && c.beta1 < 1.0f && c.beta2 > 0.0f && c.beta2 < 1.0f &&
           c.epsilon > 0.0f && c.position_lr_spatial_scale > 0.0f &&
           c.position_learning_rate_initial >= 0.0f && c.position_learning_rate_final >= 0.0f &&
           c.scale_learning_rate_initial >= 0.0f && c.scale_learning_rate_final >= 0.0f &&
           c.rotation_learning_rate_initial >= 0.0f && c.rotation_learning_rate_final >= 0.0f &&
           c.dc_learning_rate >= 0.0f && c.sh_rest_learning_rate >= 0.0f &&
           c.opacity_learning_rate >= 0.0f && c.scale_regularization >= 0.0f &&
           c.opacity_entropy_weight >= 0.0f &&
           c.normalized_penalty_limit > 0.0f && c.entropy_probability_cutoff >= 0.0f &&
           c.entropy_probability_cutoff < 0.5f && c.opacity_prune_min >= 0.0f &&
           c.maximum_scale >= 0.0f && c.sparse_gradient_threshold >= 0.0f;
}

float exponential_rate(float initial, float final, float fraction) {
    if (initial == final) return initial;
    if (initial == 0.0f || final == 0.0f) return 0.0f;
    return std::exp(std::log(initial) * (1.0f - fraction) + std::log(final) * fraction);
}

float block_exponent(float maximum) {
    if (!(maximum > 0.0f) || !std::isfinite(maximum)) return -126.0f;
    std::uint32_t bits = 0;
    std::memcpy(&bits, &maximum, sizeof(bits));
    const int exponent = static_cast<int>(bits >> 23) - 127;
    return static_cast<float>(std::max((bits & 0x7fffffu) <= 0x600000u ? exponent - 8
                                                                          : exponent - 7,
                                       -126));
}

// E4M3FN conversion uses round-to-nearest-even for stored optimizer state.
std::uint8_t float_to_e4m3(float value) {
    if (std::isnan(value)) return 0x7fu;
    const bool negative = std::signbit(value);
    const float magnitude = std::fabs(value);
    const std::uint8_t sign = negative ? 0x80u : 0u;
    if (magnitude == 0.0f) return sign;
    if (magnitude >= 448.0f) return static_cast<std::uint8_t>(sign | 0x7eu);

    std::uint8_t best = 0;
    float best_error = magnitude;
    for (std::uint8_t code = 1; code <= 0x7eu; ++code) {
        const int exponent = (code >> 3) & 0x0f;
        const int mantissa = code & 0x07;
        float candidate = exponent == 0 ? std::ldexp(static_cast<float>(mantissa), -9)
                                        : std::ldexp(1.0f + mantissa / 8.0f, exponent - 7);
        const float error = std::fabs(magnitude - candidate);
        if (error < best_error || (error == best_error && (code & 1u) == 0u)) {
            best = code;
            best_error = error;
        }
    }
    return static_cast<std::uint8_t>(sign | best);
}

float e4m3_to_float(std::uint8_t code) {
    const bool negative = (code & 0x80u) != 0;
    const int exponent = (code >> 3) & 0x0f;
    const int mantissa = code & 0x07;
    float value = exponent == 0 ? std::ldexp(static_cast<float>(mantissa), -9)
                                : std::ldexp(1.0f + mantissa / 8.0f, exponent - 7);
    return negative ? -value : value;
}

float decode_e4m3(std::uint8_t code, std::int8_t exponent) {
    return std::ldexp(e4m3_to_float(code), exponent);
}

constexpr int kAdamStreamShRoot = 0;
constexpr unsigned int kAdamRgbStreamStride = 3;
constexpr int kAdamStreamShRest = 128;
constexpr int kAdamStreamXyz = 64;
constexpr int kAdamStreamDc = 72;
constexpr int kAdamStreamOpacity = 80;
constexpr int kAdamStreamScale = 88;
constexpr int kAdamStreamRotation = 96;

std::uint32_t pcg_hash(std::uint32_t input) {
    const std::uint32_t state = input * 747796405u + 2891336453u;
    const std::uint32_t word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

} // namespace

float rounding_uniform(std::uint32_t step, std::uint32_t stream, std::uint32_t gaussian) {
    const std::uint32_t h =
        pcg_hash(step) + gaussian * 2882110345u + stream * 2360945575u;
    return static_cast<float>(h >> 8) * 5.9604644775390625e-8f;
}

namespace {
// Stochastic E4M3 rounding for non-negative values, as in the reference quantizer.
float round_stochastic_non_negative(float y, float u) {
    if (!(y > 0.0f)) return 0.0f;
    const int e = std::max(static_cast<int>(std::ilogb(y)), -6);
    const float step = std::ldexp(1.0f, e - 3);
    float q = std::floor(y / step + u) * step;
    q = std::min(q, 448.0f);
    return q > 0.0f ? std::max(q, 0.001953125f) : q;
}

float stochastic_root_scale(float root, std::int8_t exponent,
                            std::uint64_t step, std::uint32_t stream,
                            std::uint32_t gaussian) {
    const float scaled = std::ldexp(root, -static_cast<int>(exponent));
    return round_stochastic_non_negative(scaled, rounding_uniform(
        static_cast<std::uint32_t>(step), stream, gaussian));
}

float encode_e4m3(float value, std::int8_t &exponent) {
    exponent = static_cast<std::int8_t>(block_exponent(std::fabs(value)));
    const float scaled = std::ldexp(value, -static_cast<int>(exponent));
    const std::uint8_t code = float_to_e4m3(scaled);
    return decode_e4m3(code, exponent);
}

float adam_element(float &parameter, AdamElementState &state, float gradient,
                   std::uint64_t step, float beta1, float beta2, float epsilon,
                   float learning_rate, bool quantized, bool defer_quantization = false) {
    const float correction1 = 1.0f - std::pow(beta1, static_cast<float>(step));
    const float correction2 = 1.0f - std::pow(beta2, static_cast<float>(step));
    float first = state.first_moment;
    float root = std::sqrt(state.second_moment);
    if (quantized) {
        first = state.active
            ? decode_e4m3(state.first_moment_e4m3, state.first_moment_exponent)
            : state.first_moment;
        root = state.active
            ? decode_e4m3(state.root_moment_e4m3, state.root_moment_exponent)
            : std::sqrt(std::max(0.0f, state.second_moment));
    }
    first = beta1 * first + (1.0f - beta1) * gradient;
    const float next_second = beta2 * root * root + (1.0f - beta2) * gradient * gradient;
    root = std::sqrt(std::max(0.0f, next_second));
    state.updated = true;
    float inv_denominator;
    if (quantized) {
        if (!defer_quantization) {
            const float stored_first = encode_e4m3(first, state.first_moment_exponent);
            const float stored_root = encode_e4m3(root, state.root_moment_exponent);
            state.first_moment_e4m3 = float_to_e4m3(std::ldexp(first, -state.first_moment_exponent));
            state.root_moment_e4m3 = float_to_e4m3(std::ldexp(root, -state.root_moment_exponent));
            state.first_moment = stored_first;
            state.second_moment = stored_root * stored_root;
            state.active = true;
        } else {
            state.first_moment = first;
            state.second_moment = root * root;
            state.active = true;
        }
        inv_denominator = 1.0f / (root / std::sqrt(correction2) + epsilon);
        parameter -= learning_rate * (first / correction1) * inv_denominator;
    } else {
        state.first_moment = first;
        state.second_moment = next_second;
        inv_denominator = 1.0f / (root / std::sqrt(correction2) + epsilon);
        parameter -= learning_rate * (first / correction1) * inv_denominator;
    }
    return inv_denominator;
}

int sh_rest_exponent(float amax) {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &amax, sizeof bits);
    const std::uint32_t mantissa = bits & 0x7fffffu;
    const int biased = static_cast<int>(bits >> 23);
    const int exponent = biased - 127 - (mantissa <= 0x7e0000u ? 6 : 5);
    return std::max(exponent, -126);
}

template <typename F>
void each_gradient(TrainingModelState &state, const std::vector<GaussianParameterGradient> &gradient,
                   std::uint64_t step, const AdamConfig &config, float xyz_lr, float scale_lr,
                   float rotation_lr, int sh_degree, F &&update) {
    const std::size_t sh_count = static_cast<std::size_t>((sh_degree + 1) * (sh_degree + 1) - 1) * 3;
    const std::size_t active_coefficients = sh_count / 3;
    for (GaussianAdamState &gaussian : state.adam) {
        auto clear_updated = [](AdamElementState &moment) { moment.updated = false; };
        for (auto &moment : gaussian.position) clear_updated(moment);
        for (auto &moment : gaussian.dc) clear_updated(moment);
        clear_updated(gaussian.opacity);
        for (auto &moment : gaussian.log_scale) clear_updated(moment);
        for (auto &moment : gaussian.rotation) clear_updated(moment);
        for (auto &moment : gaussian.sh_rest) clear_updated(moment);
    }
    std::vector<std::array<float, 45>> decoded_sh(state.model.items.size());
    for (std::size_t i = 0; i < state.model.items.size(); ++i) {
        auto &g = state.model.items[i];
        auto &raw_dc = state.model.raw_dc[i];
        auto &raw_scale = state.model.raw_scale[i];
        auto &raw_rotation = state.model.raw_rotation[i];
        const auto &d = gradient[i];
        auto &a = state.adam[i];
        float *position[] = {&g.position.x, &g.position.y, &g.position.z};
        const float position_gradient[] = {d.position.x, d.position.y, d.position.z};
        const float dc_gradient[] = {d.dc.x, d.dc.y, d.dc.z};
        const float scale_gradient[] = {d.log_scale.x, d.log_scale.y, d.log_scale.z};
        for (int k = 0; k < 3; ++k) {
            const float gradient_value = config.quantized_sparse &&
                std::fabs(position_gradient[k]) <= config.sparse_gradient_threshold
                ? 0.0f : position_gradient[k];
            update(*position[k], a.position[k], gradient_value, xyz_lr);
        }
        // The reference shares one root across the three DC/RGB channels. Its packed word stores
        // the root in the fourth slot, so the mean of the three slots is the shared root.
        {
            const float sparse_dc_gradient[3] = {
                (!config.quantized_sparse || std::fabs(dc_gradient[0]) > config.sparse_gradient_threshold)
                    ? dc_gradient[0] : 0.0f,
                (!config.quantized_sparse || std::fabs(dc_gradient[1]) > config.sparse_gradient_threshold)
                    ? dc_gradient[1] : 0.0f,
                (!config.quantized_sparse || std::fabs(dc_gradient[2]) > config.sparse_gradient_threshold)
                    ? dc_gradient[2] : 0.0f};
            const float square_sum = sparse_dc_gradient[0] * sparse_dc_gradient[0] +
                                     sparse_dc_gradient[1] * sparse_dc_gradient[1] +
                                     sparse_dc_gradient[2] * sparse_dc_gradient[2];
            const bool dc_update = !config.quantized_sparse ||
                sparse_dc_gradient[0] != 0.0f || sparse_dc_gradient[1] != 0.0f ||
                sparse_dc_gradient[2] != 0.0f;
            const float correction_scale = std::sqrt(1.0f - std::pow(
                static_cast<float>(config.beta2), static_cast<float>(step)));
            float old_root_square_sum = 0.0f;
            for (int k = 0; k < 3; ++k) {
                const AdamElementState &moment = a.dc[k];
                const float channel_root = config.quantized_sparse && moment.active
                    ? decode_e4m3(moment.root_moment_e4m3, moment.root_moment_exponent)
                    : std::sqrt(std::max(0.0f, moment.second_moment));
                old_root_square_sum += channel_root * channel_root;
            }
            const float old_root = std::sqrt(std::max(0.0f, old_root_square_sum / 3.0f));
            const float root = dc_update
                ? std::sqrt(config.beta2 * old_root * old_root +
                            (1.0f - config.beta2) * square_sum / 3.0f)
                : old_root;
            const float inv_denominator = 1.0f / (root / correction_scale + config.epsilon);
            for (int k = 0; k < 3; ++k) {
                const bool live = !config.quantized_sparse ||
                    std::fabs(dc_gradient[k]) > config.sparse_gradient_threshold;
                const AdamElementState &moment = a.dc[k];
                const float old_first = config.quantized_sparse && moment.active
                    ? decode_e4m3(moment.first_moment_e4m3, moment.first_moment_exponent)
                    : moment.first_moment;
                const float first = config.beta1 * old_first +
                    (1.0f - config.beta1) * (config.quantized_sparse ? sparse_dc_gradient[k]
                                                                     : dc_gradient[k]);
                const float correction1 = 1.0f - std::pow(static_cast<float>(config.beta1),
                                                          static_cast<float>(step));
                if (live)
                    raw_dc[k] -= config.dc_learning_rate * (first / correction1) * inv_denominator;
                a.dc[k].first_moment = live ? first : a.dc[k].first_moment;
                a.dc[k].second_moment = root * root;
                a.dc[k].updated = live;
            }
        }
        const float old_opacity_logit = state.model.raw_opacity[i];
        const float opacity_gradient = config.quantized_sparse &&
            std::fabs(d.opacity_logit) <= config.sparse_gradient_threshold ? 0.0f : d.opacity_logit;
        const float opacity_inv_denominator = update(
            state.model.raw_opacity[i], a.opacity, opacity_gradient, config.opacity_learning_rate);
        const float opacity_probability = sigmoid_f(old_opacity_logit);
        if (config.opacity_entropy_weight != 0.0f &&
            opacity_probability > config.entropy_probability_cutoff &&
            opacity_probability < 1.0f - config.entropy_probability_cutoff) {
            const float entropy_gradient = config.opacity_entropy_weight *
                d.entropy_inverse_counts * opacity_probability * (1.0f - opacity_probability) *
                -old_opacity_logit;
            const float clamped = std::max(-config.normalized_penalty_limit,
                std::min(config.normalized_penalty_limit, entropy_gradient * opacity_inv_denominator));
            state.model.raw_opacity[i] -= config.opacity_learning_rate * clamped;
        }
        for (int k = 0; k < 3; ++k) {
            const float old_raw = raw_scale[k];
            const float gradient_value = config.quantized_sparse &&
                std::fabs(scale_gradient[k]) <= config.sparse_gradient_threshold
                ? 0.0f : scale_gradient[k];
            const float inv_denominator = update(raw_scale[k], a.log_scale[k], gradient_value, scale_lr);
            if (config.scale_regularization != 0.0f) {
                const float penalty = config.scale_regularization * std::exp(old_raw) * inv_denominator;
                const float clamped = std::max(-config.normalized_penalty_limit,
                    std::min(config.normalized_penalty_limit, penalty));
                raw_scale[k] -= scale_lr * clamped;
            }
        }
        for (int k = 0; k < 4; ++k) {
            const float gradient_value = config.quantized_sparse &&
                std::fabs(d.rotation[k]) <= config.sparse_gradient_threshold
                ? 0.0f : d.rotation[k];
            update(raw_rotation[k], a.rotation[k], gradient_value, rotation_lr);
        }
        if (!state.model.sh_rest.empty()) {
            const float correction1 = 1.0f - std::pow(
                static_cast<float>(config.beta1), static_cast<float>(step));
            const float correction2_sqrt = std::sqrt(1.0f - std::pow(
                static_cast<float>(config.beta2), static_cast<float>(step)));
            for (std::size_t coefficient = 0; coefficient < active_coefficients; ++coefficient) {
                const float gradient[3] = {d.sh_rest[coefficient],
                    d.sh_rest[15 + coefficient], d.sh_rest[30 + coefficient]};
                const bool live = !config.quantized_sparse ||
                    std::fabs(gradient[0]) > config.sparse_gradient_threshold ||
                    std::fabs(gradient[1]) > config.sparse_gradient_threshold ||
                    std::fabs(gradient[2]) > config.sparse_gradient_threshold;
                const bool coefficient_update = live;
                // One root second moment is shared by the three SH-rest channels.
                float old_root = 0.0f;
                for (int channel = 0; channel < 3; ++channel) {
                    const AdamElementState &moment = a.sh_rest[channel * 15 + coefficient];
                    const float root_value = config.quantized_sparse && moment.active
                        ? decode_e4m3(moment.root_moment_e4m3, moment.root_moment_exponent)
                        : std::sqrt(std::max(0.0f, moment.second_moment));
                    old_root += root_value * root_value;
                }
                old_root = std::sqrt(std::max(0.0f, old_root / 3.0f));
                const float sparse_gradient[3] = {
                    (!config.quantized_sparse || std::fabs(gradient[0]) > config.sparse_gradient_threshold)
                        ? gradient[0] : 0.0f,
                    (!config.quantized_sparse || std::fabs(gradient[1]) > config.sparse_gradient_threshold)
                        ? gradient[1] : 0.0f,
                    (!config.quantized_sparse || std::fabs(gradient[2]) > config.sparse_gradient_threshold)
                        ? gradient[2] : 0.0f};
                const float square_sum = sparse_gradient[0] * sparse_gradient[0] +
                                         sparse_gradient[1] * sparse_gradient[1] +
                                         sparse_gradient[2] * sparse_gradient[2];
                const float root = coefficient_update
                    ? std::sqrt(config.beta2 * old_root * old_root +
                                (1.0f - config.beta2) * square_sum / 3.0f)
                    : old_root;
                const float inv_denominator = 1.0f / (root / correction2_sqrt + config.epsilon);
                for (int channel = 0; channel < 3; ++channel) {
                    const std::size_t k = channel * 15 + coefficient;
                    AdamElementState &m = a.sh_rest[k];
                    const int exponent = static_cast<int>(state.model.sh_rest_exponent[i / 32][k]);
                    float value = static_cast<float>(state.model.sh_rest[i][k]) *
                                  std::ldexp(1.0f, exponent);
                    const float old_first = config.quantized_sparse && m.active
                        ? decode_e4m3(m.first_moment_e4m3, m.first_moment_exponent)
                        : m.first_moment;
                    const bool channel_update = !config.quantized_sparse ||
                        std::fabs(gradient[channel]) > config.sparse_gradient_threshold;
                    const float first = config.beta1 * old_first +
                        (1.0f - config.beta1) * (config.quantized_sparse ? sparse_gradient[channel]
                                                                          : gradient[channel]);
                    const float stored_first = channel_update ? first : old_first;
                    if (channel_update)
                        value -= config.sh_rest_learning_rate * (first / correction1) * inv_denominator;
                    m.first_moment = stored_first;
                    m.second_moment = root * root;
                    m.updated = channel_update;
                    decoded_sh[i][k] = value;
                }
            }
        }
        g.color = v3(0.5f + 0.2820947918f * raw_dc[0],
                     0.5f + 0.2820947918f * raw_dc[1],
                     0.5f + 0.2820947918f * raw_dc[2]);
        g.opacity = sigmoid_f(state.model.raw_opacity[i]);
        g.scale = v3(std::exp(raw_scale[0]), std::exp(raw_scale[1]), std::exp(raw_scale[2]));
        g.rotation = quat_normalize({raw_rotation[0], raw_rotation[1], raw_rotation[2], raw_rotation[3]});
    }
    if (config.quantized_sparse) {
        // Reblock the block state after its live-lane updates have been gathered.
        auto element = [&](std::size_t i, int component) -> AdamElementState & {
            GaussianAdamState &g = state.adam[i];
            if (component < 3) return g.position[component];
            if (component < 6) return g.dc[component - 3];
            if (component == 6) return g.opacity;
            if (component < 10) return g.log_scale[component - 7];
            return g.rotation[component - 10];
        };
        auto quantize = [&](AdamElementState &m, std::int8_t first_exponent,
                            std::int8_t root_exponent, std::uint64_t adam_step,
                            std::uint32_t stream, std::uint32_t gaussian) {
            m.first_moment_exponent = first_exponent;
            m.root_moment_exponent = root_exponent;
            m.first_moment_e4m3 = float_to_e4m3(
                std::ldexp(m.first_moment, -static_cast<int>(first_exponent)));
            const float root = std::sqrt(std::max(0.0f, m.second_moment));
            const float scaled_root = stochastic_root_scale(
                root, root_exponent, adam_step, stream, gaussian);
            m.root_moment_e4m3 = float_to_e4m3(scaled_root);
            if (root > 0.0f && (m.root_moment_e4m3 & 0x7fu) == 0u)
                m.root_moment_e4m3 = static_cast<std::uint8_t>((m.root_moment_e4m3 & 0x80u) | 1u);
            m.first_moment = decode_e4m3(m.first_moment_e4m3, first_exponent);
            const float decoded_root = decode_e4m3(m.root_moment_e4m3, root_exponent);
            m.second_moment = decoded_root * decoded_root;
            m.active = true;
        };
        for (std::size_t block = 0; block < (state.adam.size() + 31u) / 32u; ++block) {
            const std::size_t begin = block * 32u;
            const std::size_t end = std::min(begin + 32u, state.adam.size());
            // The three DC/RGB channels share one root per Gaussian; each channel still has its own block exponent.

            for (int component = 0; component < 14; ++component) {
                float max_first = 0.0f, max_root = 0.0f;
                for (std::size_t i = begin; i < end; ++i) {
                    const AdamElementState &m = element(i, component);
                    if (!m.active && !m.updated) continue;
                    // Float fields hold pending updates or the last decoded sparse values.
                    // Packed bytes still describe the previous step until quantize runs.
                    max_first = std::max(max_first, std::fabs(m.first_moment));
                    max_root = std::max(max_root, std::sqrt(std::max(0.0f, m.second_moment)));
                }
                const auto first_exponent = static_cast<std::int8_t>(block_exponent(max_first));
                const auto root_exponent = static_cast<std::int8_t>(block_exponent(max_root));
                for (std::size_t i = begin; i < end; ++i) {
                    AdamElementState &m = element(i, component);
                    if (m.active || m.updated) {
                        const std::uint32_t stream = component < 3 ? kAdamStreamXyz + component :
                            component < 6 ? kAdamStreamDc : component == 6 ? kAdamStreamOpacity :
                            component < 10 ? kAdamStreamScale + (component - 7) :
                                             kAdamStreamRotation + (component - 10);
                        quantize(m, first_exponent, root_exponent, step, stream,
                                 static_cast<std::uint32_t>(i));
                    }
                }
            }
            if (!state.model.sh_rest.empty()) {
                for (std::size_t coefficient = 0; coefficient < active_coefficients; ++coefficient) {
                    float max_root = 0.0f;
                    for (std::size_t i = begin; i < end; ++i)
                        for (int channel = 0; channel < 3; ++channel) {
                            const AdamElementState &m = state.adam[i].sh_rest[channel * 15 + coefficient];
                            if (m.active || m.updated)
                                max_root = std::max(max_root, std::sqrt(std::max(0.0f, m.second_moment)));
                        }
                    const auto root_exponent =
                        static_cast<std::int8_t>(block_exponent(max_root));
                    for (int channel = 0; channel < 3; ++channel) {
                        const std::size_t k = channel * 15 + coefficient;
                        float max_first = 0.0f;
                        for (std::size_t i = begin; i < end; ++i) {
                            const AdamElementState &m = state.adam[i].sh_rest[k];
                            if (m.active || m.updated)
                                max_first = std::max(max_first, std::fabs(m.first_moment));
                        }
                        const auto first_exponent =
                            static_cast<std::int8_t>(block_exponent(max_first));
                        for (std::size_t i = begin; i < end; ++i) {
                            auto &sh_moments = state.adam[i].sh_rest;
                            const bool coefficient_enabled =
                                sh_moments[coefficient].active || sh_moments[coefficient].updated ||
                                sh_moments[15 + coefficient].active || sh_moments[15 + coefficient].updated ||
                                sh_moments[30 + coefficient].active || sh_moments[30 + coefficient].updated;
                            if (!coefficient_enabled) continue;
                            AdamElementState &m = sh_moments[k];
                            const bool channel_enabled = m.active || m.updated;
                            quantize(m, first_exponent, root_exponent, step,
                                static_cast<std::uint32_t>(kAdamStreamShRoot +
                                    coefficient * kAdamRgbStreamStride),
                                static_cast<std::uint32_t>(i));
                            if (!channel_enabled) m.active = false;
                        }
                    }
                }
            }
        }
    }
    if (state.model.sh_rest.empty()) return;
    for (std::size_t block = 0; block < state.model.sh_rest_exponent.size(); ++block) {
        const std::size_t begin = block * 32;
        const std::size_t end = std::min(begin + 32, state.model.items.size());
        auto &exponents = state.model.sh_rest_exponent[block];
        for (std::size_t channel = 0; channel < 3 && !state.model.sh_rest.empty(); ++channel) {
            for (std::size_t coefficient = 0; coefficient < active_coefficients; ++coefficient) {
                const std::size_t k = channel * 15 + coefficient;
                float amax = 0.0f;
                for (std::size_t i = begin; i < end; ++i)
                    amax = std::max(amax, std::fabs(decoded_sh[i][k]));
                const int exponent = sh_rest_exponent(amax);
                exponents[k] = static_cast<std::int8_t>(exponent);
                const std::uint32_t stream = static_cast<std::uint32_t>(
                    kAdamStreamShRest + coefficient * kAdamRgbStreamStride + channel);
                for (std::size_t i = begin; i < end; ++i) {
                    const float scaled = std::ldexp(decoded_sh[i][k], -exponent);
                    const float quantized = std::floor(scaled + rounding_uniform(
                        static_cast<std::uint32_t>(step), stream,
                        static_cast<std::uint32_t>(i)));
                    state.model.sh_rest[i][k] = static_cast<std::int8_t>(
                        std::max(-128.0f, std::min(127.0f, quantized)));
                }
            }
        }
    }
}

} // namespace

bool initialize_adam_state(const gaussian_cloud &model, TrainingModelState &state,
                           std::string &error) {
    if (model.items.empty()) return fail(error, "Adam requires a non-empty Gaussian model");
    const std::size_t n = model.items.size();
    if (model.raw_dc.size() != n || model.raw_opacity.size() != n ||
        model.raw_scale.size() != n || model.raw_rotation.size() != n ||
        (!model.sh_rest.empty() && model.sh_rest.size() != n) ||
        (!model.sh_rest_exponent.empty() &&
         model.sh_rest_exponent.size() != (n + 31) / 32))
        return fail(error, "Adam requires complete raw parameter and SH exponent storage");
    state.model = model;
    if (state.model.sh_rest.empty()) state.model.sh_rest.assign(n, {});
    if (state.model.sh_rest_exponent.empty()) {
        state.model.sh_rest_exponent.assign((n + 31) / 32, {});
        for (auto &row : state.model.sh_rest_exponent) row.fill(-126);
    }
    state.parent_index.resize(n);
    std::iota(state.parent_index.begin(), state.parent_index.end(), 0);
    for (const auto &row : state.model.sh_rest_exponent)
        for (std::int8_t exponent : row)
            if (exponent < -126)
                return fail(error, "Adam SH exponent is outside the finite FP32 range");
    state.densification_gradient_sum.assign(n, 0);
    state.densification_gradient_max.assign(n, 0);
    state.densification_view_count.assign(n, 0);
    state.structure_stats.clear();
    state.adam.assign(n, GaussianAdamState{});
    state.moments_zeroed_step = 0;
    state.moment_start_step.assign(n, 0);
    state.adam_step = 0;
    state.iteration = 0;
    state.ema_opacity_logits.clear();
    state.ema_log_scale.clear();
    error.clear();
    return true;
}

bool prepare_adam_update(const TrainingModelState &state,
                 const std::vector<GaussianParameterGradient> &gradient,
                 std::uint64_t iteration, std::uint64_t total_iterations,
                 int sh_degree, const AdamConfig &config,
                 float &xyz_lr, float &scale_lr, float &rotation_lr, std::string &error) {
    if (!finite_config(config)) return fail(error, "Adam config must contain finite valid values");
    const std::size_t count = state.model.items.size();
    if (count == 0 || state.adam.size() != count || gradient.size() != count ||
        state.model.raw_dc.size() != count || state.model.raw_opacity.size() != count ||
        state.model.raw_scale.size() != count || state.model.raw_rotation.size() != count ||
        (!state.model.sh_rest.empty() &&
         (state.model.sh_rest.size() != count ||
          state.model.sh_rest_exponent.size() != (count + 31) / 32)) ||
        (state.model.sh_rest.empty() && !state.model.sh_rest_exponent.empty()) ||
        (!state.parent_index.empty() && state.parent_index.size() != count)) {
        error = "Adam storage mismatch: model=" + std::to_string(count) +
            " optimizer=" + std::to_string(state.adam.size()) +
            " gradient=" + std::to_string(gradient.size()) +
            " dc=" + std::to_string(state.model.raw_dc.size()) +
            " opacity=" + std::to_string(state.model.raw_opacity.size()) +
            " scale=" + std::to_string(state.model.raw_scale.size()) +
            " rotation=" + std::to_string(state.model.raw_rotation.size()) +
            " SH=" + std::to_string(state.model.sh_rest.size()) +
            " exponents=" + std::to_string(state.model.sh_rest_exponent.size());
        return false;
    }
    if (total_iterations == 0 || iteration == 0 || iteration > total_iterations ||
        sh_degree < 0 || sh_degree > 3)
        return fail(error, "Adam iteration or SH degree is outside the supported range");
    for (const auto &d : gradient) {
        if (!(d.entropy_inverse_counts >= 0.f && d.entropy_inverse_counts <= 8.f))
            return fail(error, "invalid entropy visibility weight");
        const float values[] = {d.position.x, d.position.y, d.position.z, d.dc.x, d.dc.y, d.dc.z,
            d.opacity_logit, d.log_scale.x, d.log_scale.y, d.log_scale.z, d.rotation[0],
            d.rotation[1], d.rotation[2], d.rotation[3]};
        for (float v : values) if (!std::isfinite(v)) return fail(error, "Adam gradient contains non-finite values");
        for (float v : d.sh_rest) if (!std::isfinite(v)) return fail(error, "Adam SH gradient contains non-finite values");
    }
    const float fraction = total_iterations > 1
        ? static_cast<float>(iteration - 1) / static_cast<float>(total_iterations - 1) : 1.0f;
    xyz_lr = exponential_rate(config.position_learning_rate_initial,
                                          config.position_learning_rate_final, fraction) *
                         config.position_lr_spatial_scale;
    scale_lr = exponential_rate(config.scale_learning_rate_initial,
                                            config.scale_learning_rate_final, fraction);
    rotation_lr = exponential_rate(config.rotation_learning_rate_initial,
                                               config.rotation_learning_rate_final, fraction);
    return true;
}

bool adam_update(TrainingModelState &state,
                 const std::vector<GaussianParameterGradient> &gradient,
                 std::uint64_t iteration, std::uint64_t total_iterations,
                 int sh_degree, const AdamConfig &config,
                 std::string &error) {
    float xyz_lr, scale_lr, rotation_lr;
    if (!prepare_adam_update(state, gradient, iteration, total_iterations, sh_degree, config,
                             xyz_lr, scale_lr, rotation_lr, error)) return false;
    const std::uint64_t next_step = state.adam_step + 1;
    auto update = [&](float &parameter, AdamElementState &moment, float grad, float lr) {
        const bool live = !config.quantized_sparse || std::fabs(grad) > config.sparse_gradient_threshold;
        if (!live) return 1.0f / config.epsilon;
        return adam_element(parameter, moment, grad, next_step, config.beta1, config.beta2,
                            config.epsilon, lr, config.quantized_sparse,
                            config.quantized_sparse);
    };
    each_gradient(state, gradient, next_step, config, xyz_lr, scale_lr, rotation_lr, sh_degree, update);
    state.adam_step = next_step;
    state.iteration = iteration;
    error.clear();
    return true;
}

namespace {

constexpr std::uint32_t kCheckpointVersion = 6;
constexpr std::size_t kAdamElementsPerGaussian = 3 + 3 + 1 + 3 + 4 + 45;

void write_u32(std::ofstream &out, std::uint32_t value) {
    const unsigned char bytes[4] = {static_cast<unsigned char>(value),
        static_cast<unsigned char>(value >> 8), static_cast<unsigned char>(value >> 16),
        static_cast<unsigned char>(value >> 24)};
    out.write(reinterpret_cast<const char *>(bytes), sizeof bytes);
}

void write_u64(std::ofstream &out, std::uint64_t value) {
    for (int shift = 0; shift < 64; shift += 32) write_u32(out, static_cast<std::uint32_t>(value >> shift));
}

void write_f32(std::ofstream &out, float value) {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof bits);
    write_u32(out, bits);
}

bool read_u32(std::ifstream &in, std::uint32_t &value) {
    unsigned char bytes[4];
    in.read(reinterpret_cast<char *>(bytes), sizeof bytes);
    if (!in) return false;
    value = static_cast<std::uint32_t>(bytes[0]) | (static_cast<std::uint32_t>(bytes[1]) << 8) |
            (static_cast<std::uint32_t>(bytes[2]) << 16) |
            (static_cast<std::uint32_t>(bytes[3]) << 24);
    return true;
}

bool read_u64(std::ifstream &in, std::uint64_t &value) {
    std::uint32_t low = 0, high = 0;
    if (!read_u32(in, low) || !read_u32(in, high)) return false;
    value = static_cast<std::uint64_t>(low) | (static_cast<std::uint64_t>(high) << 32);
    return true;
}

bool read_f32(std::ifstream &in, float &value) {
    std::uint32_t bits = 0;
    if (!read_u32(in, bits)) return false;
    std::memcpy(&value, &bits, sizeof value);
    return true;
}

std::filesystem::path checkpoint_dir(const std::string &model_path, std::uint64_t iteration) {
    return std::filesystem::path(model_path) / "point_cloud" /
           ("iteration_" + std::to_string(iteration));
}

} // namespace

bool training_checkpoint_save(const std::string &model_path, std::uint64_t iteration,
                              const TrainingModelState &state, std::string &error) {
    error.clear();
    const std::size_t count = state.model.items.size();
    if (state.moment_start_step.size() != count || state.moments_zeroed_step > state.adam_step ||
        std::any_of(state.moment_start_step.begin(), state.moment_start_step.end(),
                    [&](std::uint32_t start) { return start > state.adam_step; }))
        return fail(error, "invalid checkpoint moment ages");
    if ((!state.structure_stats.empty() && state.structure_stats.size() != count) ||
        model_path.empty() || iteration == 0 || count == 0 || state.adam.size() != count ||
        state.model.raw_dc.size() != count || state.model.raw_opacity.size() != count ||
        state.model.raw_scale.size() != count || state.model.raw_rotation.size() != count ||
        state.model.sh_rest.size() != count ||
        state.model.sh_rest_exponent.size() != (count + 31) / 32) {
        error = "training checkpoint state is incomplete";
        return false;
    }
    for (const auto *field : {&state.densification_gradient_sum, &state.densification_gradient_max,
                              &state.densification_view_count}) {
        if (field->size() != count || std::any_of(field->begin(), field->end(),
                [](float v) { return !std::isfinite(v) || v < 0; }))
            return fail(error, "invalid checkpoint density statistics");
    }
    const std::filesystem::path directory = checkpoint_dir(model_path, iteration);
    std::error_code ec;
    std::filesystem::create_directories(directory, ec);
    if (ec) {
        error = "cannot create checkpoint directory: " + ec.message();
        return false;
    }
    if (!ply_save_gaussians((directory / "point_cloud.ply").string(), state.model, error)) return false;

    std::ofstream out(directory / "optimizer_state.bin", std::ios::binary | std::ios::trunc);
    if (!out) {
        error = "cannot open optimizer checkpoint";
        return false;
    }
    out.write("IGSA", 4);
    write_u32(out, kCheckpointVersion);
    write_u64(out, state.iteration);
    write_u64(out, state.adam_step);
    write_u64(out, static_cast<std::uint64_t>(count));
    write_u64(out, static_cast<std::uint64_t>(state.ema_opacity_logits.size()));
    write_u64(out, static_cast<std::uint64_t>(state.ema_log_scale.size()));
    write_u32(out, state.moments_zeroed_step);
    for (std::uint32_t step : state.moment_start_step) write_u32(out, step);
    for (const auto &row : state.adam) out.put(row.ever_visible ? 1 : 0);
    for (const GaussianAdamState &gaussian : state.adam) {
        const AdamElementState *values[] = {
            &gaussian.position[0], &gaussian.position[1], &gaussian.position[2],
            &gaussian.dc[0], &gaussian.dc[1], &gaussian.dc[2], &gaussian.opacity,
            &gaussian.log_scale[0], &gaussian.log_scale[1], &gaussian.log_scale[2],
            &gaussian.rotation[0], &gaussian.rotation[1], &gaussian.rotation[2],
            &gaussian.rotation[3]};
        for (const AdamElementState *value : values) {
            write_f32(out, value->first_moment);
            write_f32(out, value->second_moment);
            out.put(static_cast<char>(value->first_moment_e4m3));
            out.put(static_cast<char>(value->root_moment_e4m3));
            out.put(static_cast<char>(value->first_moment_exponent));
            out.put(static_cast<char>(value->root_moment_exponent));
            out.put(static_cast<char>(value->active ? 1 : 0));
        }
        for (const AdamElementState &value : gaussian.sh_rest) {
            write_f32(out, value.first_moment);
            write_f32(out, value.second_moment);
            out.put(static_cast<char>(value.first_moment_e4m3));
            out.put(static_cast<char>(value.root_moment_e4m3));
            out.put(static_cast<char>(value.first_moment_exponent));
            out.put(static_cast<char>(value.root_moment_exponent));
            out.put(static_cast<char>(value.active ? 1 : 0));
        }
    }
    for (float value : state.ema_opacity_logits) write_f32(out, value);
    for (const auto &row : state.ema_log_scale)
        for (float value : row) write_f32(out, value);
    for (const auto *field : {&state.densification_gradient_sum, &state.densification_gradient_max,
                              &state.densification_view_count})
        for (float v : *field) write_f32(out, v);
    write_u32(out, !state.structure_stats.empty());
    for (const auto &stats : state.structure_stats) {
        write_f32(out, stats.high); write_f32(out, stats.low); write_f32(out, stats.importance);
        for (auto v : stats.split_k) write_u32(out, v);
        for (auto v : stats.probe_high) write_u32(out, v);
        for (auto v : stats.probe_count) write_u32(out, v);
        for (auto v : stats.probe_loss) write_f32(out, v);
    }
    out.close();
    if (!out) {
        std::filesystem::remove(directory / "optimizer_state.bin", ec);
        error = "failed to write optimizer checkpoint";
        return false;
    }
    return true;
}

bool training_checkpoint_load(const std::string &model_path, std::uint64_t iteration,
                              TrainingModelState &state, std::string &error) {
    error.clear();
    if (model_path.empty() || iteration == 0) {
        error = "invalid training checkpoint path or iteration";
        return false;
    }
    const std::filesystem::path directory = checkpoint_dir(model_path, iteration);
    gaussian_cloud model;
    if (!ply_load_gaussians((directory / "point_cloud.ply").string(), model, error)) return false;

    const std::filesystem::path sidecar = directory / "optimizer_state.bin";
    std::error_code ec;
    if (!std::filesystem::exists(sidecar, ec) || ec) {
        return fail(error, "resume requires the optimizer_state.bin sidecar; PLY-only checkpoints are weights-only");
    }
    std::ifstream in(sidecar, std::ios::binary);
    if (!in) {
        error = "cannot open optimizer checkpoint";
        return false;
    }
    char magic[4] = {};
    in.read(magic, sizeof magic);
    std::uint32_t version = 0;
    std::uint64_t stored_iteration = 0, adam_step = 0, count = 0, ema_count = 0, ema_scale_count = 0;
    if (!in || std::memcmp(magic, "IGSA", 4) != 0 || !read_u32(in, version) ||
        (version < 3 || version > kCheckpointVersion) || !read_u64(in, stored_iteration) ||
        !read_u64(in, adam_step) || !read_u64(in, count) || !read_u64(in, ema_count) ||
        !read_u64(in, ema_scale_count)) {
        error = "optimizer checkpoint header is invalid";
        return false;
    }
    if (stored_iteration > iteration || count != model.items.size() ||
        (ema_count != 0 && ema_count != count) ||
        (ema_scale_count != 0 && ema_scale_count != count) ||
        count > std::numeric_limits<std::size_t>::max() / sizeof(GaussianAdamState)) {
        error = "optimizer checkpoint does not match the Gaussian model";
        return false;
    }
    TrainingModelState loaded;
    loaded.model = std::move(model);
    loaded.parent_index.resize(static_cast<std::size_t>(count));
    std::iota(loaded.parent_index.begin(), loaded.parent_index.end(), 0);
    loaded.densification_gradient_sum.assign(static_cast<std::size_t>(count), 0.0f);
    loaded.densification_gradient_max.assign(static_cast<std::size_t>(count), 0.0f);
    loaded.densification_view_count.assign(static_cast<std::size_t>(count), 0.0f);
    loaded.adam_step = adam_step;
    loaded.iteration = stored_iteration;
    loaded.moment_start_step.assign(static_cast<std::size_t>(count), 0);
    if (version >= 6) {
        if (!read_u32(in, loaded.moments_zeroed_step) || loaded.moments_zeroed_step > adam_step)
            return fail(error, "optimizer checkpoint global reset step is invalid");
        for (std::uint32_t &step : loaded.moment_start_step)
            if (!read_u32(in, step) || step > adam_step)
                return fail(error, "optimizer checkpoint moment age is invalid");
    }
    loaded.adam.resize(static_cast<std::size_t>(count));
    if (version >= 6) {
        for (auto &row : loaded.adam) {
            const int visible = in.get();
            if (visible != 0 && visible != 1) return fail(error, "invalid checkpoint visibility flag");
            row.ever_visible = visible != 0;
        }
    }
    for (GaussianAdamState &gaussian : loaded.adam) {
        AdamElementState *values[] = {
            &gaussian.position[0], &gaussian.position[1], &gaussian.position[2],
            &gaussian.dc[0], &gaussian.dc[1], &gaussian.dc[2], &gaussian.opacity,
            &gaussian.log_scale[0], &gaussian.log_scale[1], &gaussian.log_scale[2],
            &gaussian.rotation[0], &gaussian.rotation[1], &gaussian.rotation[2],
            &gaussian.rotation[3]};
        auto read_state = [&](AdamElementState &value) {
            char first = 0, root = 0, first_exp = 0, root_exp = 0, active = 0;
            if (!read_f32(in, value.first_moment) || !read_f32(in, value.second_moment)) return false;
            in.get(first); in.get(root); in.get(first_exp); in.get(root_exp); in.get(active);
            if (!in || (active != 0 && active != 1)) return false;
            value.first_moment_e4m3 = static_cast<std::uint8_t>(first);
            value.root_moment_e4m3 = static_cast<std::uint8_t>(root);
            value.first_moment_exponent = static_cast<std::int8_t>(first_exp);
            value.root_moment_exponent = static_cast<std::int8_t>(root_exp);
            value.active = active != 0;
            return true;
        };
        for (AdamElementState *value : values)
            if (!read_state(*value)) {
                error = "optimizer checkpoint is truncated";
                return false;
            }
        for (AdamElementState &value : gaussian.sh_rest)
            if (!read_state(value)) {
                error = "optimizer checkpoint is truncated";
                return false;
            }
    }
    loaded.ema_opacity_logits.resize(static_cast<std::size_t>(ema_count));
    for (float &value : loaded.ema_opacity_logits)
        if (!read_f32(in, value)) {
            error = "optimizer checkpoint is truncated";
            return false;
        }
    loaded.ema_log_scale.resize(static_cast<std::size_t>(ema_scale_count));
    for (auto &row : loaded.ema_log_scale)
        for (float &value : row)
            if (!read_f32(in, value)) {
                error = "optimizer checkpoint is truncated";
                return false;
            }
    if (version >= 4) {
        for (auto *field : {&loaded.densification_gradient_sum, &loaded.densification_gradient_max,
                            &loaded.densification_view_count})
            for (float &v : *field)
                if (!read_f32(in, v) || !std::isfinite(v) || v < 0)
                    return fail(error, "invalid checkpoint density statistics");
    }
    if (version >= 5) {
        std::uint32_t present;
        if (!read_u32(in, present) || present > 1) return fail(error, "invalid structure stats flag");
        if (present) loaded.structure_stats.resize(count);
        for (auto &stats : loaded.structure_stats) {
            for (auto *v : {&stats.high, &stats.low, &stats.importance})
                if (!read_f32(in, *v) || !std::isfinite(*v) || *v < 0)
                    return fail(error, "invalid frequency stats");
            for (auto &k : stats.split_k) {
                std::uint32_t value;
                if (!read_u32(in, value) || value > UINT16_MAX) return fail(error, "invalid split grid");
                k = static_cast<std::uint16_t>(value);
            }
            for (auto *field : {&stats.probe_high, &stats.probe_count})
                for (auto &v : *field)
                    if (!read_u32(in, v)) return fail(error, "truncated probe counts");
            for (auto &v : stats.probe_loss)
                if (!read_f32(in, v) || !std::isfinite(v)) return fail(error, "invalid probe loss");
        }
    }
    if (version < 6) {
        for (std::size_t i = 0; i < count; ++i)
            loaded.adam[i].ever_visible = loaded.densification_view_count[i] > 0 ||
                (!loaded.structure_stats.empty() && loaded.structure_stats[i].importance > 0);
    }
    if (in.peek() != std::ifstream::traits_type::eof())
        return fail(error, "optimizer checkpoint contains trailing data");
    state = std::move(loaded);
    return true;
}

} // namespace instantgs
