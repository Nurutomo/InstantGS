#pragma once
#include <cstdint>
#include <vector>
#include "common/formats.h"

struct EmaSchedule
{
	EmaSchedule(double beta, int64_t window_steps);

	int64_t segment_steps = 0;  // 0: no average.
	std::vector<float> update_weights;
	float rebase_weight = 0.0f, commit_weight = 0.0f;
};

struct RetainedStatistics
{
	bool structure, densification;
};

std::vector<AdamValues> adamSchedule(double beta1, double beta2, double eps, double feature_lr, double feature_rest_lr,
	double opacity_lr, const std::vector<double>& xyz, const std::vector<double>& scaling,
	const std::vector<double>& rotation);
uint32_t freqTransmittanceGate(double threshold);
