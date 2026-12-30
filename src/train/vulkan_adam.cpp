#include "vulkan_adam.hpp"
#include "loss.hpp"
#include "parallel.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <future>
#include <thread>

namespace instantgs {
namespace {
using Word = std::uint32_t;
struct Push {
    Word count, base, components, step, sparse;
    float beta1, beta2, correction1, correction2_sqrt, epsilon, threshold;
    float xyz_lr, dc_lr, opacity_lr, scale_lr, rotation_lr, sh_lr;
    float scale_penalty, entropy, cutoff, limit;
    Word read_base, write_base, fallback, compact;
};

// Matching std430 state in adam.comp, including the raw SH code and exponent.
struct Output {
    float parameter, first, second;
    Word packed, flags;
};
static_assert(sizeof(Output) == 20);

Word float_bits(float value) {
    Word bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    return bits;
}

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
    pending_ = nullptr;
    batches_.clear();
    reused_batches_ = 0;
    VkPhysicalDeviceSubgroupProperties subgroup{};
    subgroup.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;
    VkPhysicalDeviceProperties2 props{};
    props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    props.pNext = &subgroup;
    vkGetPhysicalDeviceProperties2(context.physical_device(), &props);
    const VkSubgroupFeatureFlags needed =
        VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_SHUFFLE_BIT;
    const bool subgroup_reduce = (subgroup.supportedOperations & needed) == needed &&
        subgroup.subgroupSize > 0 && subgroup.subgroupSize <= 32 &&
        32 % subgroup.subgroupSize == 0;
    const char *shader = subgroup_reduce ? "adam_subgroup.comp.spv" : "adam.comp.spv";
    if (!pipeline_.initialize(context, shader, sizeof(Push), error)) return false;
    software_ = props.properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU;
    return true;
}

bool VulkanAdam::update(TrainingModelState &state,
                        const std::vector<GaussianParameterGradient> &gradient,
                        std::uint64_t iteration, std::uint64_t total_iterations, int sh_degree,
                        const AdamConfig &c, std::string &error, bool defer_moments) {
    reused_batches_ = 0;
    float xyz_lr, scale_lr, rotation_lr;
    if (!prepare_adam_update(state, gradient, iteration, total_iterations, sh_degree, c,
                             xyz_lr, scale_lr, rotation_lr, error)) return false;
    auto &model = state.model;
    const Word coefficients = model.sh_rest.empty() ? 0 : sh_degree * (sh_degree + 2);
    const Word components = 14 + 3 * coefficients;
    if (pending_ && (pending_ != &state || pending_step_ != state.adam_step ||
                     pending_count_ != gradient.size() || pending_components_ != components)) {
        error = "Adam resident sequence changed before moment synchronization";
        return false;
    }
    const auto step = state.adam_step + 1;
    Push push{0, 0, components, Word(step), c.quantized_sparse, c.beta1, c.beta2,
              1.f - std::pow(c.beta1, float(step)), std::sqrt(1.f - std::pow(c.beta2, float(step))),
              c.epsilon, c.sparse_gradient_threshold, xyz_lr, c.dc_learning_rate,
              c.opacity_learning_rate, scale_lr, rotation_lr, c.sh_rest_learning_rate,
              c.scale_regularization, c.opacity_entropy_weight,
              c.entropy_probability_cutoff, c.normalized_penalty_limit, 0, 0, 0, Word(defer_moments)};

    // Keep each dispatch within Vulkan's minimum 65535 groups and 128 MiB per buffer.
    const Word batch = software_ ? 32 * 1024 : batch_size(components);
    const auto count = (gradient.size() + batch - 1) / batch;
    if (count < batches_.size()) release_resident(pipeline_, count);
    batches_.resize(count);
    std::vector<Word> input;
    bool fallback = false;
    for (std::size_t base = 0; base < gradient.size(); base += batch) {
        push.base = Word(base);
        push.count = std::min<std::size_t>(batch, gradient.size() - base);
        const auto batch_index = base / batch;
        auto &cache = batches_[batch_index];
        auto &output = cache.mirror;
        const Word elements = push.count * components;
        input.resize(elements + 2 * push.count);
        bool seed = !cache.resident || output.size() != elements * 5;
        const bool reuse_device = pending_ && !seed;
        bool compact = defer_moments && !fallback;
        cache.resident = false; // Failed dispatches must never reuse a partially changed mirror.
        output.resize(elements * 5);
        auto transfer_range = [&](bool upload, Word begin, Word end, bool dirty) {
            constexpr Word kTile = 32;
            if (upload && reuse_device) {
                // Resident deferred updates only need gradients; transpose in 32-lane tiles
                // so writes into the SoA input buffer stay contiguous per component.
                for (Word tile = begin; tile < end; tile += kTile) {
                    const Word tile_end = std::min(end, tile + kTile);
                    const Word meta_base = elements + 2 * tile;
                    const Word count = tile_end - tile;
                    for (Word t = 0; t < count; ++t) {
                        const auto &d = gradient[base + tile + t];
                        input[meta_base + 2 * t] = Word(d.render_mask);
                        input[meta_base + 2 * t + 1] = float_bits(d.entropy_inverse_counts);
                    }
                    auto put_component = [&](Word component, auto &&getter) {
                        Word *dst = input.data() + component * push.count + tile;
                        for (Word t = 0; t < count; ++t)
                            dst[t] = float_bits(getter(gradient[base + tile + t]));
                    };
                    put_component(0, [](const auto &d) { return d.position.x; });
                    put_component(1, [](const auto &d) { return d.position.y; });
                    put_component(2, [](const auto &d) { return d.position.z; });
                    put_component(3, [](const auto &d) { return d.dc.x; });
                    put_component(4, [](const auto &d) { return d.dc.y; });
                    put_component(5, [](const auto &d) { return d.dc.z; });
                    put_component(6, [](const auto &d) { return d.opacity_logit; });
                    put_component(7, [](const auto &d) { return d.log_scale.x; });
                    put_component(8, [](const auto &d) { return d.log_scale.y; });
                    put_component(9, [](const auto &d) { return d.log_scale.z; });
                    for (int k = 0; k < 4; ++k)
                        put_component(10 + k, [k](const auto &d) { return d.rotation[k]; });
                    for (Word channel = 0; channel < 3; ++channel)
                        for (Word j = 0; j < coefficients; ++j) {
                            const Word k = channel * 15 + j;
                            put_component(14 + channel * coefficients + j,
                                          [k](const auto &d) { return d.sh_rest[k]; });
                        }
                }
                return false;
            }
            if (!upload && compact) {
                for (Word tile = begin; tile < end; tile += kTile) {
                    const Word tile_end = std::min(end, tile + kTile);
                    const Word count = tile_end - tile;
                    float old_opacity[kTile];
                    float old_scale[kTile][3];
                    std::uint8_t dirty_refresh[kTile]{};
                    for (Word t = 0; t < count; ++t) {
                        const Word i = base + tile + t;
                        old_opacity[t] = model.raw_opacity[i];
                        old_scale[t][0] = model.raw_scale[i][0]; old_scale[t][1] = model.raw_scale[i][1]; old_scale[t][2] = model.raw_scale[i][2];
                    }
                    auto read_component = [&](Word component, auto &&setter) {
                        const Word *src = output.data() + component * push.count + tile;
                        for (Word t = 0; t < count; ++t) {
                            float value = 0.0f;
                            std::memcpy(&value, &src[t], sizeof(value));
                            setter(base + tile + t, t, value);
                        }
                    };
                    read_component(0, [&](Word i, Word, float v) { model.items[i].position.x = v; });
                    read_component(1, [&](Word i, Word, float v) { model.items[i].position.y = v; });
                    read_component(2, [&](Word i, Word, float v) { model.items[i].position.z = v; });
                    for (int k = 0; k < 3; ++k)
                        read_component(3 + k, [&, k](Word i, Word t, float v) {
                            if (model.raw_dc[i][k] != v) { model.raw_dc[i][k] = v; dirty_refresh[t] = 1; }
                        });
                    read_component(6, [&](Word i, Word t, float v) {
                        if (model.raw_opacity[i] != v) { model.raw_opacity[i] = v; dirty_refresh[t] = 1; }
                    });
                    for (int k = 0; k < 3; ++k)
                        read_component(7 + k, [&, k](Word i, Word t, float v) {
                            if (model.raw_scale[i][k] != v) { model.raw_scale[i][k] = v; dirty_refresh[t] = 1; }
                        });
                    for (int k = 0; k < 4; ++k)
                        read_component(10 + k, [&, k](Word i, Word t, float v) {
                            if (model.raw_rotation[i][k] != v) { model.raw_rotation[i][k] = v; dirty_refresh[t] = 1; }
                        });
                    for (Word channel = 0; channel < 3; ++channel) {
                        for (Word j = 0; j < coefficients; ++j) {
                            const Word component = 14 + channel * coefficients + j;
                            const Word *src = output.data() + component * push.count + tile;
                            const Word k = channel * 15 + j;
                            for (Word t = 0; t < count; ++t) {
                                const Word i = base + tile + t;
                                const Word word = src[t];
                                model.sh_rest[i][k] = std::int8_t(word & 255u);
                                model.sh_rest_exponent[i / 32][k] = std::int8_t(word >> 8);
                            }
                        }
                    }
                    for (Word t = 0; t < count; ++t) {
                        const Word i = base + tile + t;
                        if (dirty_refresh[t]) refresh(model, i);
                        if (ema_weight_ != 0.0f) {
                            if (!state.ema_opacity_logits.empty()) {
                                const float delta = model.raw_opacity[i] - old_opacity[t];
                                if (delta != 0.0f)
                                    state.ema_opacity_logits[i] = round_to_half(
                                        std::fma(-delta, ema_weight_, state.ema_opacity_logits[i]));
                            }
                            if (!state.ema_log_scale.empty()) for (int k = 0; k < 3; ++k) {
                                const float delta = model.raw_scale[i][k] - old_scale[t][k];
                                if (delta != 0.0f)
                                    state.ema_log_scale[i][k] = round_to_half(
                                        std::fma(-delta, ema_weight_, state.ema_log_scale[i][k]));
                            }
                        }
                    }
                }
                return false;
            }
            if (!upload && !compact) {
                auto unpack_element = [](const Word *src, float &value, AdamElementState &m) {
                    Output result;
                    std::memcpy(&result, src, sizeof(result));
                    value = result.parameter;
                    m.first_moment = result.first;
                    m.second_moment = result.second;
                    m.first_moment_e4m3 = std::uint8_t(result.packed);
                    m.root_moment_e4m3 = std::uint8_t(result.packed >> 8);
                    m.first_moment_exponent = std::int8_t(result.packed >> 16);
                    m.root_moment_exponent = std::int8_t(result.packed >> 24);
                    m.active = (result.flags & 1u) != 0u;
                    m.updated = (result.flags & 2u) != 0u;
                    return result.flags;
                };
                for (Word tile = begin; tile < end; tile += kTile) {
                    const Word tile_end = std::min(end, tile + kTile);
                    const Word count = tile_end - tile;
                    float old_opacity[kTile];
                    float old_scale[kTile][3];
                    std::uint8_t dirty_refresh[kTile]{};
                    for (Word t = 0; t < count; ++t) {
                        const Word i = base + tile + t;
                        old_opacity[t] = model.raw_opacity[i];
                        old_scale[t][0] = model.raw_scale[i][0]; old_scale[t][1] = model.raw_scale[i][1]; old_scale[t][2] = model.raw_scale[i][2];
                    }
                    auto load_component = [&](Word component, auto &&fn) {
                        const Word *src = output.data() + 5 * (component * push.count + tile);
                        for (Word t = 0; t < count; ++t)
                            fn(base + tile + t, t, src + 5 * t);
                    };
                    load_component(0, [&](Word i, Word, const Word *s) {
                        unpack_element(s, model.items[i].position.x, state.adam[i].position[0]);
                    });
                    load_component(1, [&](Word i, Word, const Word *s) {
                        unpack_element(s, model.items[i].position.y, state.adam[i].position[1]);
                    });
                    load_component(2, [&](Word i, Word, const Word *s) {
                        unpack_element(s, model.items[i].position.z, state.adam[i].position[2]);
                    });
                    for (int k = 0; k < 3; ++k)
                        load_component(3 + k, [&, k](Word i, Word t, const Word *s) {
                            const float prev = model.raw_dc[i][k];
                            unpack_element(s, model.raw_dc[i][k], state.adam[i].dc[k]);
                            if (model.raw_dc[i][k] != prev) dirty_refresh[t] = 1;
                        });
                    load_component(6, [&](Word i, Word t, const Word *s) {
                        const float prev = model.raw_opacity[i];
                        unpack_element(s, model.raw_opacity[i], state.adam[i].opacity);
                        if (model.raw_opacity[i] != prev) dirty_refresh[t] = 1;
                    });
                    for (int k = 0; k < 3; ++k)
                        load_component(7 + k, [&, k](Word i, Word t, const Word *s) {
                            const float prev = model.raw_scale[i][k];
                            unpack_element(s, model.raw_scale[i][k], state.adam[i].log_scale[k]);
                            if (model.raw_scale[i][k] != prev) dirty_refresh[t] = 1;
                        });
                    for (int k = 0; k < 4; ++k)
                        load_component(10 + k, [&, k](Word i, Word t, const Word *s) {
                            const float prev = model.raw_rotation[i][k];
                            unpack_element(s, model.raw_rotation[i][k], state.adam[i].rotation[k]);
                            if (model.raw_rotation[i][k] != prev) dirty_refresh[t] = 1;
                        });
                    for (Word channel = 0; channel < 3; ++channel) {
                        for (Word j = 0; j < coefficients; ++j) {
                            const Word component = 14 + channel * coefficients + j;
                            const Word k = channel * 15 + j;
                            const Word *src = output.data() + 5 * (component * push.count + tile);
                            for (Word t = 0; t < count; ++t) {
                                const Word i = base + tile + t;
                                float value = 0.0f;
                                const Word flags = unpack_element(src + 5 * t, value, state.adam[i].sh_rest[k]);
                                model.sh_rest[i][k] = std::int8_t(value);
                                model.sh_rest_exponent[i / 32][k] = std::int8_t(flags >> 8);
                            }
                        }
                        for (Word t = 0; t < count; ++t) {
                            auto &a = state.adam[base + tile + t];
                            for (Word j = coefficients; j < 15; ++j)
                                a.sh_rest[channel * 15 + j].updated = false;
                        }
                    }
                    for (Word t = 0; t < count; ++t) {
                        const Word i = base + tile + t;
                        if (dirty_refresh[t]) refresh(model, i);
                        if (ema_weight_ != 0.0f) {
                            if (!state.ema_opacity_logits.empty()) {
                                const float delta = model.raw_opacity[i] - old_opacity[t];
                                if (delta != 0.0f)
                                    state.ema_opacity_logits[i] = round_to_half(
                                        std::fma(-delta, ema_weight_, state.ema_opacity_logits[i]));
                            }
                            if (!state.ema_log_scale.empty()) for (int k = 0; k < 3; ++k) {
                                const float delta = model.raw_scale[i][k] - old_scale[t][k];
                                if (delta != 0.0f)
                                    state.ema_log_scale[i][k] = round_to_half(
                                        std::fma(-delta, ema_weight_, state.ema_log_scale[i][k]));
                            }
                        }
                    }
                }
                return false;
            }
            for (Word lane = begin; lane < end; ++lane) {
                const auto i = base + lane;
                auto &a = state.adam[i];
                auto &p = model.items[i].position;
                const auto &d = gradient[i];
                Word index = lane;
                if (upload) {
                    input[elements + 2 * lane] = Word(d.render_mask);
                    std::memcpy(&input[elements + 2 * lane + 1], &d.entropy_inverse_counts, sizeof(float));
                }
                auto element = [&](float &value, float grad, AdamElementState &m, Word exponent = 0) {
                    Output result{};
                    if (upload) {
                        std::memcpy(&input[index], &grad, sizeof(float));
                        if (reuse_device) {
                            index += push.count;
                            return Word{0};
                        }
                        // Host state is publicly mutable, even without a step or size change.
                        const Output src{value, m.first_moment, m.second_moment, pack(m),
                                         Word(m.active) | (Word(m.updated) << 1) | (exponent << 8)};
                        auto *previous = output.data() + index * 5;
                        if (dirty || std::memcmp(previous, &src, sizeof(src)) != 0) {
                            dirty = true;
                            std::memcpy(previous, &src, sizeof(src));
                        }
                    } else if (compact) {
                        const Word word = output[index];
                        if (index < 14 * push.count) std::memcpy(&value, &word, sizeof(float));
                        else {
                            value = float(std::int8_t(word & 255u));
                            result.flags = word;
                        }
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
                            if (!upload && !compact) a.sh_rest[k].updated = false;
                            continue;
                        }
                        auto &code = model.sh_rest[i][k];
                        auto &exponent = model.sh_rest_exponent[i / 32][k];
                        float value = float(code);
                        const auto flags = element(value, d.sh_rest[k], a.sh_rest[k], std::uint8_t(exponent));
                        if (!upload) {
                            code = std::int8_t(value);
                            exponent = std::int8_t(flags >> 8);
                        }
                    }
                }
                if (!upload) { refresh(model, i); apply_ema(); }
            }
            return dirty;
        };
        const Word groups = (push.count + 31) / 32;
        // Keep all lanes sharing an SH exponent on the same worker.
        const Word limit = static_cast<Word>(std::min<std::size_t>(4, cpu_worker_count()));
        const Word workers = std::max(1u, std::min({limit, groups / 128}));
        auto transfer = [&](bool upload) {
            std::future<bool> jobs[3];
            Word begin = 0;
            for (Word w = 1; w < workers; ++w) {
                const Word end = (groups * w / workers) * 32;
                jobs[w - 1] = std::async(std::launch::async | std::launch::deferred,
                                         transfer_range, upload, begin, end, seed);
                begin = end;
            }
            bool dirty = transfer_range(upload, begin, push.count, seed);
            for (Word w = 1; w < workers; ++w) dirty |= jobs[w - 1].get();
            return dirty;
        };
        seed = transfer(true);
        if (!fallback) {
            push.read_base = cache.second ? elements : 0;
            push.write_base = cache.second ? 0 : elements;
            if (dispatch_resident(pipeline_, batch_index, input, seed ? &output : nullptr,
                                  output, !cache.second, &push, groups, components, error, fallback, compact)) {
                cache.second = !cache.second;
                cache.resident = true;
                if (!seed) ++reused_batches_;
            } else {
                if (!fallback || reuse_device) return false;
                release_resident(pipeline_, batch_index);
                for (auto j = batch_index; j < count; ++j) batches_[j].resident = false;
            }
        }
        if (fallback) {
            // Keep the original host-backed Vulkan path on memory-constrained devices.
            compact = false;
            push.compact = 0;
            push.fallback = 1;
            push.read_base = Word(input.size());
            push.write_base = 0;
            input.insert(input.end(), output.begin(), output.end());
            if (!dispatch_words(pipeline_, input, output, &push, groups, error, components)) return false;
        }
        transfer(false);
    }
    pending_ = defer_moments && batches_.front().resident ? &state : nullptr;
    pending_count_ = gradient.size();
    pending_components_ = components;
    pending_step_ = step;
    state.adam_step = step;
    state.iteration = iteration;
    error.clear();
    return true;
}
} // namespace instantgs
