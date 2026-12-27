#ifndef INSTANTGS_TRAIN_DENSIFICATION_HPP
#define INSTANTGS_TRAIN_DENSIFICATION_HPP

#include "adam.hpp"
#include "schedule.hpp"

#include <cstddef>
#include <string>

namespace instantgs {

struct DensificationResult {
    std::size_t before = 0;
    std::size_t after = 0;
    std::size_t pruned = 0; // excludes parents replaced by split children
    std::size_t cloned = 0; // structure clones; otherwise legacy surviving source count
    std::size_t split = 0;  // parents that emitted at least one child before opacity pruning
};

struct PruneInput {
    float opacity_logit, second_moment, age;
    std::uint32_t excluded; // Already pruned or protected parent.
};

float optimizer_prune_score(const PruneInput &input, float beta2, float minimum);

struct PruneScorer {
    virtual ~PruneScorer() = default;
    virtual bool score(const std::vector<PruneInput> &inputs, float beta2, float minimum,
                       std::vector<float> &scores, std::string &error) = 0;
};

bool apply_densification_event(TrainingModelState &state, const DensityStep &step,
                               const DensitySettings &settings, float scene_radius,
                               DensificationResult &result, std::string &error,
                               PruneScorer *scorer = nullptr);

} // namespace instantgs

#endif
