#pragma once
#include <cstdint>
#include <string>
#include "common/programs.h"
#include "training/loss_plan.h"

namespace instantgs {
struct ForwardScratch;
}

inline std::string lossKernel(const instantgs::Gpu& g)
{
	return "fusedssim_" + std::to_string(g.subgroup);
}

inline void loadLossKernel(instantgs::Programs& programs)
{
	programs.add(lossKernel(programs.g), programs.g.subgroup);
}

void recordLoss(VkCommandBuffer cmd, const instantgs::ForwardScratch& buffers, igs::Iteration& block, uint32_t k);
