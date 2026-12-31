#include "training/schedule.h"
#include <algorithm>
#include <cmath>
#include <c10/util/Half.h>

EmaSchedule::EmaSchedule(double beta, int64_t window_steps)
{
	if (beta == 0.0 || window_steps == 0)
		return;
	const double step_beta = static_cast<float>(beta);
	constexpr double kResidualBudget = 256.0;
	const double max_weight = kHalfMaxFinite / kResidualBudget;
	segment_steps = 1 + static_cast<int64_t>(std::log(max_weight) / -std::log(step_beta));
	update_weights.resize(std::min(window_steps, segment_steps));
	for (int64_t offset = 0; offset < static_cast<int64_t>(update_weights.size()); ++offset)
		update_weights[offset] = static_cast<float>(std::pow(step_beta, -offset));
	rebase_weight = static_cast<float>(std::pow(step_beta, segment_steps));
	commit_weight = static_cast<float>(std::pow(step_beta, (window_steps - 1) % segment_steps + 1));
}

std::vector<AdamValues> adamSchedule(const double beta1, const double beta2, const double eps, const double feature_lr,
	const double feature_rest_lr, const double opacity_lr, const std::vector<double>& xyz,
	const std::vector<double>& scaling, const std::vector<double>& rotation)
{
	std::vector<AdamValues> schedule(xyz.size());
	for (size_t step = 1; step < schedule.size(); ++step)
	{
		const double correction1 = 1.0 - std::pow(beta1, step);
		schedule[step] = {
			.xyz_step = static_cast<float>(xyz[step] / correction1),
			.dc_step = static_cast<float>(feature_lr / correction1),
			.sh_step = static_cast<float>(feature_rest_lr / correction1),
			.opacity_step = static_cast<float>(opacity_lr / correction1),
			.scale_step = static_cast<float>(scaling[step] / correction1),
			.rotation_step = static_cast<float>(rotation[step] / correction1),
			.opacity_raw_lr = static_cast<float>(opacity_lr),
			.beta1 = static_cast<float>(beta1),
			.beta2 = static_cast<float>(beta2),
			.eps = static_cast<float>(eps),
			.inv_bias_correction2_sqrt = static_cast<float>(1.0 / std::sqrt(1.0 - std::pow(beta2, step))),
			.scale_reg_raw_lr = static_cast<float>(scaling[step]),
			.adam_step = static_cast<uint32_t>(step)};
	}
	return schedule;
}

uint32_t freqTransmittanceGate(double threshold)
{
	const float scaled = static_cast<float>(threshold) * kHalfColorScale;
	const c10::Half rounded = scaled;
	uint16_t bits = rounded.x;
	if (static_cast<float>(rounded) > scaled)
		bits -= 1u;
	return static_cast<uint32_t>(bits) | (static_cast<uint32_t>(bits) << 16);
}
