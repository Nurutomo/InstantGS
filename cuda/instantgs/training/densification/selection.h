#pragma once
#include "common/constants.h"

struct MeanGradients { float grads, grads_abs; };
IGS_DEVICE MeanGradients meanGradients(const float xyz_gradient_accum, const float xyz_gradient_accum_abs,
	const uint32_t denom)
{
	const float inv_den = rcpApprox(float(denom));
	return {denom != 0u ? xyz_gradient_accum * inv_den : 0.0f, denom != 0u ? xyz_gradient_accum_abs * inv_den : 0.0f};
}

IGS_CONST float kScoreBase = 0.8f, kScoreWeight = 25.0f, kScoreRatioEpsilon = 1.0e-8f;
IGS_DEVICE float longAxisWeight(const float ratio)
{
	const float x = 1.0f - ratio;
	const float x2 = x * x, x4 = x2 * x2, x8 = x4 * x4;
	return kScoreBase + kScoreWeight * ((x8 * x4) * (x2 * x));
}

IGS_DEVICE float longAxisScore(const MeanGradients mean)
{
	const float ratio = divApprox(mean.grads + kScoreRatioEpsilon, mean.grads_abs + kScoreRatioEpsilon);
	return mean.grads_abs * longAxisWeight(fmin(1.0f, fmax(0.0f, ratio)));
}

struct StructureChoice { bool clone, split, prune, high_ratio_and_grad; };
IGS_DEVICE StructureChoice structureChoice(const MeanGradients mean, const float accum_view_count,
	const float eta_high_count, const float eta_low_count, const bool ever_visible, const vec3 raw_scale,
	IGS_IN(StructureSelection) by)
{
	const bool clone_grad_high = mean.grads >= by.structure_grad_threshold;
	const bool abs_high = mean.grads_abs >= by.structure_grad_abs_threshold;
	const bool ratio_grad_high = mean.grads >= by.split_ratio_grad_threshold;
	const bool valid = accum_view_count > 0.0f;
	const float inv_count = rcpApprox(accum_view_count);
	const float high_ratio = valid ? eta_high_count * inv_count : 0.0f;
	const float low_ratio = valid ? eta_low_count * inv_count : 0.0f;
	const bool high_ratio_and_grad = high_ratio > by.split_ratio_threshold && ratio_grad_high;
	const float max_scale = expApprox(fmax(raw_scale.x, fmax(raw_scale.y, raw_scale.z)));
	const bool is_small = max_scale <= by.dense_extent_threshold;
	const bool is_large = max_scale > by.dense_extent_threshold;
	const bool important = accum_view_count > by.importance_score_threshold;
	return {important && is_small && (high_ratio_and_grad || clone_grad_high),
		important && is_large && (high_ratio_and_grad || abs_high),
		(low_ratio > by.prune_ratio_threshold && valid) || !ever_visible, high_ratio_and_grad};
}

IGS_DEVICE bool shouldPruneByOpacity(const float opacity_logit, const float min_opacity)
{
	return sigmoidApprox(opacity_logit) < min_opacity;
}

IGS_DEVICE bool shouldPruneByScale(const vec3 raw_scale, const float max_scale)
{
	return expApprox(maxPropagateNaN(maxPropagateNaN(raw_scale.x, raw_scale.y), raw_scale.z)) > max_scale;
}
