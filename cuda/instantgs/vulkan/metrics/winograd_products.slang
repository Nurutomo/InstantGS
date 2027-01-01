#include "metric_args.h"

[[vk::binding(1, 0)]] StructuredBuffer<float4> weights;

static const uint kTiles = 16u, kBlocks = 2u;
static const uint kLanes = kGroupBlocks / kBlocks;

[shader("compute")]
[numthreads(kLanes, kGroupTiles / kTiles, 1)]
void main(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID, uint3 id : SV_DispatchThreadID)
{
    const uint first_tile = id.y * kTiles, first_block = gid.x * kGroupBlocks, first_product = gid.z * kStripBlocks;
    const uint first_weight = args.first_weight + (gid.z * args.out_blocks + first_block) * 4u * args.in_blocks;
    const Ptr<float4> source = args.source + first_product + first_tile * args.in_blocks;
    const Ptr<float4> destination =
        args.destination + first_product + first_tile * args.out_blocks + first_block + tid.x;
    float4 sums[kTiles][kBlocks] = {};
    for (uint i = 0u; i < args.in_blocks; ++i)
    {
        float4 inputs[kTiles];
        [ForceUnroll]
        for (uint t = 0u; t < kTiles; ++t)
            inputs[t] = source[t * args.in_blocks + i];
        [ForceUnroll]
        for (uint c = 0u; c < 4u; ++c)
            [ForceUnroll]
            for (uint b = 0u; b < kBlocks; ++b)
            {
                const float4 weight = weights[first_weight + (4u * i + c) * kGroupBlocks + b * kLanes + tid.x];
                [ForceUnroll]
                for (uint t = 0u; t < kTiles; ++t)
                    sums[t][b] = fma(weight, float4(inputs[t][c]), sums[t][b]);
            }
    }
    [ForceUnroll]
    for (uint t = 0u; t < kTiles; ++t)
        [ForceUnroll]
        for (uint b = 0u; b < kBlocks; ++b)
            destination[t * args.out_blocks + b * kLanes] = sums[t][b];
}
