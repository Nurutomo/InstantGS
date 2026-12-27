#include "densification.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>

namespace instantgs {

float optimizer_prune_score(const PruneInput &input, float beta2, float minimum) {
    constexpr float excluded = std::numeric_limits<float>::infinity();
    if (input.excluded) return excluded;
    const float opacity = sigmoid_f(input.opacity_logit);
    const float correction = 1.f - std::pow(beta2, input.age);
    const float moment = correction > 0 ? input.second_moment / correction : input.second_moment;
    if (!(opacity >= minimum && moment > 0)) return excluded;
    const float remaining = 1.f - opacity;
    return moment / std::max(remaining * remaining, 1e-6f);
}

namespace {

bool fail(std::string &error, const char *message) {
    error = message;
    return false;
}

float long_axis_score(float mean, float absolute_mean) {
    constexpr float epsilon = 1e-8f;
    const float ratio = std::clamp((mean + epsilon) / (absolute_mean + epsilon), 0.0f, 1.0f);
    const float x = 1.0f - ratio;
    const float x2 = x * x, x4 = x2 * x2, x8 = x4 * x4;
    return std::fabs(absolute_mean) * (0.8f + 25.0f * ((x8 * x4) * (x2 * x)));
}

float child_opacity_logit(float parent, float scale) {
    if (scale == 1.0f) return parent;
    return logit_f(std::clamp(sigmoid_f(parent) * scale, 1e-6f, 1.0f - 1e-6f));
}

int exponent_for(float maximum) {
    return maximum > 0.0f ? std::max(-126, std::ilogb(maximum) - 6) : -126;
}

void refresh_activated(gaussian &g, const std::array<float, 3> &dc, float opacity,
                       const std::array<float, 3> &scale,
                       const std::array<float, 4> &rotation) {
    g.color = v3(0.5f + 0.2820947918f * dc[0],
                 0.5f + 0.2820947918f * dc[1],
                 0.5f + 0.2820947918f * dc[2]);
    g.opacity = sigmoid_f(opacity);
    g.scale = v3(std::exp(scale[0]), std::exp(scale[1]), std::exp(scale[2]));
    g.rotation = quat_normalize({rotation[0], rotation[1], rotation[2], rotation[3]});
}

struct Row {
    std::size_t source;
    vec3 position;
    std::array<float, 3> scale;
    float opacity;
    bool fresh = false;
    bool prune = false;
};

float largest_scale(const Row &row) {
    return std::exp(*std::max_element(row.scale.begin(), row.scale.end()));
}

std::uint32_t probe_mask(const StructureStats &f, const StructureDensity &d) {
    if (d.probe_split_ratio_threshold <= 0) return (1u << 27) - 1;
    float sum = 0;
    int seen = 0;
    for (int j = 0; j < 27; ++j) {
        if (!f.probe_count[j]) continue;
        sum += f.probe_loss[j] / f.probe_count[j];
        ++seen;
    }
    const float mean = sum / std::max(1, seen);
    std::uint32_t mask = 0;
    for (int j = 0; j < 27; ++j) {
        const float n = f.probe_count[j];
        if (!n || f.probe_high[j] / n <= float(d.probe_split_ratio_threshold)) continue;
        const float relative = mean > 1e-12f ? f.probe_loss[j] / n / mean : 1.f;
        if (relative >= float(d.probe_loss_ratio_threshold)) mask |= 1u << j;
    }
    return mask;
}

bool append_grid(std::vector<Row> &rows, Row parent, const StructureStats &f,
                 const StructureDensity &d, const mat3 &rotation) {
    int k[3];
    float spacing[3];
    std::int64_t cells = 1;
    for (int a = 0; a < 3; ++a) {
        k[a] = std::max<int>(1, f.split_k[a]);
        cells *= k[a];
        if (k[a] == 65535 || cells > std::numeric_limits<int>::max()) return false;
        spacing[a] = std::sqrt(12.f) * std::exp(parent.scale[a]) / k[a];
        parent.scale[a] -= float(d.structure_child_scale_power) * std::log(float(k[a]));
    }
    const auto mask = probe_mask(f, d);
    if (!mask) return true;
    parent.opacity = child_opacity_logit(parent.opacity, float(d.structure_child_opacity_scale));
    parent.fresh = true;
    // Even axes have no center cell; odd axes have exactly one.
    const auto bin = [](int i, int n) { return (i >= n/2) + (i >= (n+1)/2); };
    const auto offset = [&](int i, int a) { return (i - (k[a]-1)*0.5f) * spacing[a]; };
    for (int x = 0; x < k[0]; ++x) {
        const auto slab = (mask >> (9 * bin(x, k[0]))) & 511u;
        if (!slab) continue;
        for (int y = 0; y < k[1]; ++y) {
            const auto line = (slab >> (3 * bin(y, k[1]))) & 7u;
            if (!line) continue;
            for (int z = 0; z < k[2]; ++z) {
                if (!(line & (1u << bin(z, k[2])))) continue;
                const vec3 local = v3(offset(x, 0), offset(y, 1), offset(z, 2));
                rows.push_back(parent);
                rows.back().position = v3add(parent.position, mat3_mulv(rotation, local));
            }
        }
    }
    return true;
}

bool plan_structure(const TrainingModelState &state, const DensityStep &step, const DensitySettings &settings,
                    std::vector<Row> &rows, DensificationResult &result, std::string &error, PruneScorer *scorer) {
    const auto &d = settings.structure;
    const auto &s = d.selection;
    const auto count = rows.size();
    std::vector<std::size_t> splits;
    std::vector<std::pair<float, std::size_t>> scores;
    const bool optimizer = step.kind == DensityKind::StructureWithOptimizerPrune && step.optimizer_prune_fraction > 0;
    if (optimizer && step.optimizer_prune_fraction > 1) return fail(error, "invalid optimizer prune fraction");
    std::vector<PruneInput> inputs;
    if (optimizer) inputs.reserve(count);
    const StructureStats empty{};
    for (std::size_t i = 0; i < count; ++i) {
        const auto &f = state.structure_stats.empty() ? empty : state.structure_stats[i];
        const float views = state.densification_view_count[i];
        const float grad = views > 0 ? std::fabs(state.densification_gradient_sum[i] / views) : 0;
        const float absolute = views > 0 ? std::fabs(state.densification_gradient_max[i] / views) : 0;
        const bool valid = f.importance > 0;
        const bool high = valid && f.high / f.importance > float(s.split_ratio_threshold) &&
                          grad >= float(s.split_ratio_grad_threshold);
        const bool important = f.importance > float(s.importance_score_threshold);
        const bool small = largest_scale(rows[i]) <= float(s.dense_extent_threshold);
        const bool clone = important && small && (high || grad >= float(s.structure_grad_threshold));
        const bool split = important && !small && (high || absolute >= float(s.structure_grad_abs_threshold));
        if (clone) {
            rows.push_back(rows[i]);
            rows.back().fresh = true;
            ++result.cloned;
        }
        if (split) splits.push_back(i);
        rows[i].prune = (valid && f.low / f.importance > float(s.prune_ratio_threshold)) ||
                        (!state.adam[i].ever_visible && views <= 0);
        if (!optimizer) continue;
        const auto start = std::max(state.moments_zeroed_step, state.moment_start_step[i]);
        const float age = state.adam_step > start ? float(state.adam_step - start) : 1.f;
        inputs.push_back({rows[i].opacity, state.adam[i].opacity.second_moment, age,
                          rows[i].prune || high || clone || split});
    }
    if (optimizer) {
        const float beta2 = float(settings.optimizer_beta2), minimum = float(settings.prune_min_opacity);
        std::vector<float> keys;
        if (scorer) {
            if (!scorer->score(inputs, beta2, minimum, keys, error)) return false;
            if (keys.size() != count) return fail(error, "invalid optimizer prune score count");
        }
        for (std::size_t i = 0; i < count; ++i) {
            const float score = scorer ? keys[i] : optimizer_prune_score(inputs[i], beta2, minimum);
            if (std::isfinite(score)) scores.emplace_back(score, i);
        }
    }
    if (!scores.empty()) {
        // Reference m = min(max_remove, P - ineligible - 1): keep at least one eligible row.
        const auto remove = std::min(std::size_t(count * step.optimizer_prune_fraction), scores.size()-1);
        std::nth_element(scores.begin(), scores.begin()+remove, scores.end());
        for (std::size_t j = 0; j < remove; ++j) rows[scores[j].second].prune = true;
    }
    for (auto i : splits) {
        const auto begin = rows.size();
        const auto &q = state.model.raw_rotation[i];
        if (!append_grid(rows, rows[i], state.structure_stats.empty() ? empty : state.structure_stats[i], d,
                         quat_to_mat3({q[0], q[1], q[2], q[3]})))
            return fail(error, "structure split grid exceeds int32 range");
        if (rows.size() != begin) {
            rows[i].prune = true;
            ++result.split;
        }
    }
    return true;
}

// Spread each 21-bit coordinate over every third bit of the Morton key.
std::uint64_t spread(std::uint64_t v) {
    v = (v | (v << 32)) & 0x001f00000000ffffULL;
    v = (v | (v << 16)) & 0x001f0000ff0000ffULL;
    v = (v | (v << 8)) & 0x100f00f00f00f00fULL;
    v = (v | (v << 4)) & 0x10c30c30c30c30c3ULL;
    return (v | (v << 2)) & 0x1249249249249249ULL;
}

void morton_order(std::vector<Row> &rows) {
    vec3 lo = rows.front().position, hi = lo;
    for (const auto &row : rows) {
        const auto p = row.position;
        lo = v3(std::min(lo.x,p.x), std::min(lo.y,p.y), std::min(lo.z,p.z));
        hi = v3(std::max(hi.x,p.x), std::max(hi.y,p.y), std::max(hi.z,p.z));
    }
    const auto axis = [](float x, float a, float b) {
        constexpr float max = (1 << 21) - 1;
        const float q = (x-a) * (max / std::max(b-a, 1e-12f));
        return spread(std::isfinite(q) ? std::clamp(q, 0.f, max) : 0.f);
    };
    std::vector<std::pair<std::uint64_t, std::size_t>> keys;
    keys.reserve(rows.size());
    for (std::size_t i = 0; i < rows.size(); ++i) {
        const auto p = rows[i].position;
        keys.emplace_back(axis(p.x,lo.x,hi.x) | axis(p.y,lo.y,hi.y)<<1 | axis(p.z,lo.z,hi.z)<<2, i);
    }
    std::sort(keys.begin(), keys.end());
    std::vector<Row> sorted;
    sorted.reserve(rows.size());
    for (auto key : keys) sorted.push_back(rows[key.second]);
    rows.swap(sorted);
}

} // namespace

bool apply_densification_event(TrainingModelState &state, const DensityStep &step,
                               const DensitySettings &settings, float scene_radius,
                               DensificationResult &result, std::string &error, PruneScorer *scorer) {
    result = {};
    error.clear();
    const std::size_t count = state.model.items.size();
    result.before = count;
    if (count == 0) return fail(error, "densification requires a non-empty model");
    if (state.adam.size() != count || state.moment_start_step.size() != count ||
        state.model.raw_dc.size() != count ||
        state.model.raw_opacity.size() != count || state.model.raw_scale.size() != count ||
        state.model.raw_rotation.size() != count ||
        (!state.model.sh_rest.empty() && state.model.sh_rest.size() != count) ||
        !std::isfinite(scene_radius) || scene_radius < 0.0f)
        return fail(error, "densification model storage or scene radius is invalid");
    if (state.densification_gradient_sum.size() != count ||
        state.densification_gradient_max.size() != count ||
        state.densification_view_count.size() != count)
        return fail(error, "densification statistics do not match Gaussian count");

    const bool structure = step.kind == DensityKind::Structure ||
                           step.kind == DensityKind::StructureWithOptimizerPrune;
    const bool long_axis = step.kind == DensityKind::LongAxis ||
                           step.kind == DensityKind::LongAxisWithOpacityGate;
    const auto placement = step.opacity_decay_placement;
    const bool decay = (structure && placement == OpacityDecayPlacement::AfterStructureCap) ||
                       (long_axis && placement == OpacityDecayPlacement::DuringLongAxisRebind) ||
                       (step.kind == DensityKind::None && placement == OpacityDecayPlacement::Standalone);
    const bool has_sh = !state.model.sh_rest.empty();
    if ((has_sh && state.model.sh_rest_exponent.size() != (count+31)/32) ||
        (!state.structure_stats.empty() && state.structure_stats.size() != count) ||
        (!state.ema_log_scale.empty() && state.ema_log_scale.size() != count) ||
        (!state.ema_opacity_logits.empty() && state.ema_opacity_logits.size() != count))
        return fail(error, "densification auxiliary storage does not match Gaussian count");
    std::vector<Row> rows;
    rows.reserve(count);
    for (std::size_t i = 0; i < count; ++i)
        rows.push_back({i, state.model.items[i].position, state.model.raw_scale[i], state.model.raw_opacity[i]});
    if (structure && !plan_structure(state, step, settings, rows, result, error, scorer)) return false;
    if (long_axis) {
        const auto &d = settings.long_axis;
        for (std::size_t i = 0; i < count; ++i) {
            const float views = state.densification_view_count[i];
            const float mean = views > 0 ? state.densification_gradient_sum[i] / views : 0;
            const float absolute = views > 0 ? state.densification_gradient_max[i] / views : 0;
            if (!(long_axis_score(mean, absolute) >= float(d.densify_split_threshold))) continue;
            Row child = rows[i];
            child.opacity = child_opacity_logit(child.opacity, float(d.densify_child_opacity_scale));
            if (step.kind == DensityKind::LongAxisWithOpacityGate &&
                sigmoid_f(child.opacity) < float(settings.prune_min_opacity)) continue;
            const auto &q = state.model.raw_rotation[i];
            const auto rotation = quat_to_mat3({q[0], q[1], q[2], q[3]});
            const int axis = std::max_element(child.scale.begin(), child.scale.end()) - child.scale.begin();
            const float distance = largest_scale(child) * float(d.densify_child_offset);
            const auto delta = mat3_mulv(rotation, v3(axis==0 ? distance : 0, axis==1 ? distance : 0, axis==2 ? distance : 0));
            const float shrink = float(d.densify_child_shrink);
            const float along = std::log(std::max(1.f-shrink, 1e-6f));
            const float cross = 0.5f * std::log(std::max(std::fma(-shrink, shrink, 1.f), 1e-6f));
            for (int j = 0; j < 3; ++j) child.scale[j] += axis == j ? along : cross;
            child.fresh = true;
            rows[i] = child;
            rows[i].position = v3add(child.position, delta);
            child.position = v3add(child.position, v3mul(delta, -1));
            rows.push_back(child);
            ++result.split;
        }
    }
    const auto prune = [&](float minimum) {
        const auto n = rows.size();
        const auto best = *std::max_element(rows.begin(), rows.end(), [](const Row &a, const Row &b) {
            return a.opacity < b.opacity;
        });
        rows.erase(std::remove_if(rows.begin(), rows.end(), [&](const Row &row) {
            return row.prune || sigmoid_f(row.opacity) < minimum ||
                   (settings.prune_max_scale > 0 && largest_scale(row) > float(settings.prune_max_scale));
        }), rows.end());
        if (rows.empty()) rows.push_back(best); // keep the host trainer's non-empty invariant
        result.pruned += n - rows.size();
    };
    if (structure) {
        prune(float(settings.prune_min_opacity));
        result.pruned -= result.split; // replacing a parent is not a prune
    }
    if (long_axis) prune(float(settings.long_axis.densify_prune_min_opacity));
    if (structure || decay) {
        for (auto &row : rows) {
            float opacity = sigmoid_f(row.opacity);
            if (structure) opacity = std::min(opacity, 0.8f);
            if (decay) opacity *= float(settings.opacity_reset_decay);
            row.opacity = logit_f(opacity);
        }
    }
    if (step.opacity_prune) prune(float(settings.prune_min_opacity));
    if (structure || long_axis || step.opacity_prune) morton_order(rows);

    gaussian_cloud compact;
    std::vector<GaussianAdamState> compact_adam(rows.size());
    std::vector<StructureStats> stats(state.structure_stats.empty() ? 0 : rows.size());
    std::vector<float> grad_sum, grad_max, view_count, ema_opacity;
    std::vector<std::uint32_t> moment_start_step;
    std::vector<std::array<float, 3>> ema_scale;
    compact.items.reserve(rows.size());
    compact.raw_dc.reserve(rows.size());
    compact.raw_rotation.reserve(rows.size());
    compact.raw_opacity.reserve(rows.size());
    compact.raw_scale.reserve(rows.size());
    std::vector<bool> seen(count);
    for (std::size_t j = 0; j < rows.size(); ++j) {
        const auto &row = rows[j];
        const auto i = row.source;
        if (!structure && !seen[i]) ++result.cloned;
        seen[i] = true;
        compact.items.push_back(state.model.items[i]);
        compact.raw_dc.push_back(state.model.raw_dc[i]);
        compact.raw_rotation.push_back(state.model.raw_rotation[i]);
        compact.items.back().position = row.position;
        compact.raw_scale.push_back(row.scale);
        compact.raw_opacity.push_back(row.opacity);
        if (row.fresh || structure || decay)
            refresh_activated(compact.items.back(), compact.raw_dc.back(), row.opacity, row.scale, compact.raw_rotation.back());
        if (!row.fresh && !structure) {
            if (!decay) compact_adam[j] = state.adam[i];
            compact_adam[j].ever_visible = state.adam[i].ever_visible || state.densification_view_count[i] > 0;
        }
        if (!row.fresh && !structure && !stats.empty()) stats[j] = state.structure_stats[i];
        moment_start_step.push_back(row.fresh || structure ?
            static_cast<std::uint32_t>(state.adam_step) : state.moment_start_step[i]);
        grad_sum.push_back(structure || row.fresh ? 0.f : state.densification_gradient_sum[i]);
        grad_max.push_back(structure || row.fresh ? 0.f : state.densification_gradient_max[i]);
        view_count.push_back(structure || row.fresh ? 0.f : state.densification_view_count[i]);
        if (!state.ema_opacity_logits.empty())
            ema_opacity.push_back(row.fresh || structure || decay ? row.opacity : state.ema_opacity_logits[i]);
        if (!state.ema_log_scale.empty()) ema_scale.push_back(row.fresh ? row.scale : state.ema_log_scale[i]);
    }
    if (has_sh) {
        compact.sh_rest_exponent.resize((compact.items.size() + 31) / 32);
        compact.sh_rest.resize(rows.size());
        for (std::size_t block = 0; block < compact.sh_rest_exponent.size(); ++block) {
            const std::size_t begin = block * 32;
            const std::size_t end = std::min(begin + 32, rows.size());
            auto &exponents = compact.sh_rest_exponent[block];
            for (std::size_t k = 0; k < exponents.size(); ++k) {
                float decoded[32];
                float maximum = 0;
                for (std::size_t i = begin; i < end; ++i) {
                    const auto source = rows[i].source;
                    const auto exponent = state.model.sh_rest_exponent[source / 32][k];
                    decoded[i-begin] = std::ldexp(float(state.model.sh_rest[source][k]), exponent);
                    maximum = std::max(maximum, std::fabs(decoded[i-begin]));
                }
                const int exponent = exponent_for(maximum);
                const float scale = std::ldexp(1.0f, exponent);
                exponents[k] = static_cast<std::int8_t>(exponent);
                for (std::size_t i = begin; i < end; ++i) {
                    const auto stream = static_cast<std::uint32_t>(288 + (k % 15) * 3 + k / 15);
                    const float draw = rounding_uniform(static_cast<std::uint32_t>(state.iteration),
                                                        stream, static_cast<std::uint32_t>(i));
                    const float quantized = std::floor(decoded[i-begin] / scale + draw);
                    compact.sh_rest[i][k] = static_cast<std::int8_t>(std::clamp(quantized, -128.f, 127.f));
                }
            }
        }
    }
    state.structure_stats = std::move(stats);
    state.model = std::move(compact);
    state.adam = std::move(compact_adam);
    state.moment_start_step = std::move(moment_start_step);
    if (structure || decay) {
        state.moments_zeroed_step = static_cast<std::uint32_t>(state.adam_step);
        std::fill(state.moment_start_step.begin(), state.moment_start_step.end(), state.moments_zeroed_step);
    }
    state.parent_index.clear();
    state.ema_opacity_logits = std::move(ema_opacity);
    state.ema_log_scale = std::move(ema_scale);
    state.densification_gradient_sum = std::move(grad_sum);
    state.densification_gradient_max = std::move(grad_max);
    state.densification_view_count = std::move(view_count);
    result.after = state.model.items.size();
    error.clear();
    return true;
}

} // namespace instantgs
