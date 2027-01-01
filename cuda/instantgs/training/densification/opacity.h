#pragma once

IGS_DEVICE float childOpacityLogit(const float parent_logit, const float scale)
{
	const float child = logitApprox(sigmoidApprox(parent_logit) * scale);
	return scale == 1.0f ? parent_logit : child;
}

IGS_DEVICE uint32_t opacityPruneKey(const float root, const int steps, const float log2_beta2,
	const float opacity_logit, const float min_opacity, const bool pruned_or_protected)
{
	const float moment = divApprox(root * root, 1.0f - exp2Approx(float(max(steps, 1)) * log2_beta2));
	const float opacity = sigmoidApprox(opacity_logit);
	const float one_minus = 1.0f - opacity;
	const float denominator = fmax(one_minus * one_minus, 1e-6f);
	const float score = divApprox(moment, denominator);
	const bool eligible = !pruned_or_protected && opacity >= min_opacity && moment > 0.0f;
	return eligible ? orderedBits(score) : kOrderedInf;
}
