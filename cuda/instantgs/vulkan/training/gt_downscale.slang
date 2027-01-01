#include "math.slang"
#include "gt_downscale.h"

[[vk::binding(0, 0)]] ConstantBuffer<DownscaleArgs> args;

groupshared float rows_x[kDownscaleTileRows][kDownscaleTileW];
#include "training/downscale_tile.h"

[shader("compute")]
[numthreads(kDownscaleThreads, 1, 1)]
void main(uint3 group : SV_GroupID, uint thread : SV_GroupIndex)
{
    downscaleTile(args, int3(group), thread);
}
