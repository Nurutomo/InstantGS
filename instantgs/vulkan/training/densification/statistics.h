#pragma once
#include "common/programs.h"

inline const char* statisticsKernel(bool probes) { return probes ? "update_freq_stats_probes" : "update_freq_stats"; }

inline void loadFreqStatsKernels(instantgs::Programs& programs, bool probes)
{
	programs.add(statisticsKernel(probes));
}
