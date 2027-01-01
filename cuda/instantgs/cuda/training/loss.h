#pragma once
#include <cstdint>
#include "training/loss_plan.h"

namespace launch_graph { class List; }

struct LossInputs {
  const uint8_t* targets[kMaxBatchViews];
  int views, height, width;
  LossWeights weights;
};

void recordLoss(launch_graph::List& list, const LossInputs& loss, const void* pixels, void* gradient);
void loadLossKernel();
