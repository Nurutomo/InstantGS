#pragma once

IGS_DEVICE float inverseDenominator(IGS_IN(AdamStep) step, const float root)
{
	return rcpPositive(fma(root, step.inv_bias_correction2_sqrt, step.eps));
}

// A lane without an update has a gradient of 0 and keeps its moments and its value: no branch parts the block.
struct LaneRates { float beta1, beta2, step_size; };
IGS_DEVICE LaneRates laneRates(IGS_IN(AdamStep) step, const bool update, const float step_size)
{
	return {update ? step.beta1 : 1.0f, update ? step.beta2 : 1.0f, update ? step_size : 0.0f};
}

IGS_DEVICE vec3 sharedSecondMomentStep(IGS_IN(AdamStep) step, IGS_IN(LaneRates) rates, IGS_INOUT(RgbMoments) s,
	const vec3 value, const vec3 g)
{
	const float square_sum = fma(g.z, g.z, fma(g.y, g.y, g.x * g.x));
	s.root = sqrtApprox(fma((1.0f - step.beta2) * (1.0f / 3.0f), square_sum, s.root * s.root * rates.beta2));
	const float rate = rates.step_size * inverseDenominator(step, s.root);
	vec3 next;
	IGS_UNROLL
	for (int k = 0; k < 3; ++k)
	{
		s.m1[k] = fma(1.0f - step.beta1, g[k], s.m1[k] * rates.beta1);
		next[k] = fma(-rate, s.m1[k], value[k]);
	}
	return next;
}

IGS_CONST float kEntropyProbabilityCutoff = 1e-6f;
IGS_DEVICE float opacityEntropy(IGS_IN(AdamStep) step, const float p, const float raw, const float inverse_counts,
	IGS_INOUT(bool) applies)
{
	applies = inverse_counts > 0.0f && !(p <= kEntropyProbabilityCutoff || p >= 1.0f - kEntropyProbabilityCutoff);
	return applies ? step.entropy_weight * inverse_counts * (p * (1.0f - p) * -raw) : 0.0f;
}

IGS_CONST float kNormalizedPenaltyLimit = 10.0f;
IGS_DEVICE float applyPenalty(const float raw, const float raw_lr, const float gradient, const float inv_denominator)
{
	return raw - raw_lr * fmin(fmax(gradient * inv_denominator, -kNormalizedPenaltyLimit), kNormalizedPenaltyLimit);
}

IGS_DEVICE float adamStepParam(IGS_IN(AdamStep) step, const float old_raw, const float step_size, const float moment1,
	const float root, const bool scale_reg, const float opacity_entropy)
{
	const float inv_denominator = inverseDenominator(step, root);
	float new_raw = fma(-step_size * inv_denominator, moment1, old_raw);
	if (scale_reg && step.scale_reg_coefficient != 0.0f)
		new_raw = applyPenalty(new_raw, step.scale_reg_raw_lr, step.scale_reg_coefficient * expApprox(old_raw),
			inv_denominator);
	if (opacity_entropy != 0.0f)
		new_raw = applyPenalty(new_raw, step.opacity_raw_lr, opacity_entropy, inv_denominator);
	return new_raw;
}
