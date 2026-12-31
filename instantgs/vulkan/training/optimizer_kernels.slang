#include "contract.slang"
[[vk::binding(1, 0)]] RWStructuredBuffer<float4> pos_opacity;
[[vk::binding(2, 0)]] RWStructuredBuffer<float> scaling;
[[vk::binding(3, 0)]] RWStructuredBuffer<uint> ema_residual;

[shader("compute")]
[numthreads(kRecordThreads, 1, 1)]
void main(uint3 gid : SV_GroupID, uint local_index : SV_GroupIndex)
{
    setHalfModes();
    const uint gaussian = groupIndex(gid) * kRecordThreads + local_index;
    if (gaussian >= it.P)
        return;
    const uint low = ema_residual[2u * gaussian], high = ema_residual[2u * gaussian + 1u];
    const float weight = it.adam.ema_weight;
#ifndef RESCALE_EMA
    const float4 delta = float4(unpackHalf2(low), unpackHalf2(high));
    pos_opacity[gaussian].w = fma(weight, delta.x, pos_opacity[gaussian].w);
    [ForceUnroll]
    for (uint k = 0u; k < 3u; ++k)
        scaling[3u * gaussian + k] = fma(weight, delta[k + 1u], scaling[3u * gaussian + k]);
#else
    const float2 a = unpackHalf2(low) * weight, b = unpackHalf2(high) * weight;
    ema_residual[2u * gaussian] = packHalf2(a.x, a.y);
    ema_residual[2u * gaussian + 1u] = packHalf2(b.x, b.y);
#endif
}
