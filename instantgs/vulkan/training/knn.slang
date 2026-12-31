#include "math.slang"
#include "contract.h"
#include "block32.slang"

[[vk::binding(1, 0)]] StructuredBuffer<uint> event;
[[vk::binding(2, 0)]] StructuredBuffer<float4> pos_opacity;
[[vk::binding(3, 0)]] RWStructuredBuffer<uint> bounds;
[[vk::binding(4, 0)]] RWStructuredBuffer<uint> sort_key;
[[vk::binding(5, 0)]] RWStructuredBuffer<uint> sort_value;
[[vk::binding(6, 0)]] RWStructuredBuffer<float4> sorted;
[[vk::binding(7, 0)]] RWStructuredBuffer<uint> boxes;
[[vk::binding(8, 0)]] RWStructuredBuffer<float> scaling;

#ifdef POINT_BOUNDS
[shader("compute")]
[numthreads(kHilbertThreads, 1, 1)]
void main(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID)
{
    setFloatModes();
    const uint P = event[kEvSurvivors];
    clearGroupBounds(tid.x);
    GroupMemoryBarrierWithGroupSync();
    Bounds b = Bounds();
    for (uint i = groupIndex(gid) * kHilbertThreads + tid.x; i < P; i += kBoundsBlocks * kHilbertThreads)
        b.add(pos_opacity[i].xyz);
    b.reduceWarp();
    if (WaveIsFirstLane())
        b.flush();
    GroupMemoryBarrierWithGroupSync();
    flushGroupBounds(tid.x, bounds);
}

#elif defined(COORD2_HILBERT)
[shader("compute")]
[numthreads(kHilbertThreads, 1, 1)]
void main(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID)
{
    setFloatModes();
    const uint group = groupIndex(gid), idx = group * kHilbertThreads + tid.x, P = event[kEvSurvivors];
    if (group * kHilbertThreads >= P)
        return;
    if (idx < levelOffset(P, topLevel(P) + 1))
        for (uint c = 0u; c < 6u; ++c)
            boxes[6u * idx + c] = c < 3u ? 0xffffffffu : 0u;
    if (idx >= P)
        return;
    const float3 lo = float3(orderedFloat(bounds[0]), orderedFloat(bounds[1]), orderedFloat(bounds[2])),
        hi = float3(orderedFloat(bounds[3]), orderedFloat(bounds[4]), orderedFloat(bounds[5]));
    sort_key[idx] = coord2Hilbert((pos_opacity[idx].xyz - lo) / (hi - lo));
    sort_value[idx] = idx;
}

#elif defined(BOX_MIN_MAX)
[shader("compute")]
[numthreads(kTreeBoxSize, 1, 1)]
void main(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID)
{
    setFloatModes();
    const uint group = groupIndex(gid), idx = group * kTreeBoxSize + tid.x, P = event[kEvSurvivors];
    if (group * kTreeBoxSize >= P)
        return;
    clearGroupBounds(tid.x);
    GroupMemoryBarrierWithGroupSync();
    Bounds b = Bounds();
    if (idx < P)
    {
        const float4 p = pos_opacity[sort_value[idx]];
        sorted[idx] = p;
        b.add(p.xyz);
    }
    else
        // A NaN distance is never nearer: the search needs no test for the lanes past the last point.
        sorted[idx] = float4(asfloat(0x7fc00000u));
    b.reduceWarp();
    if (WaveIsFirstLane())
        b.flush();
    GroupMemoryBarrierWithGroupSync();
    for (int level = 0; level <= topLevel(P); ++level)
        flushGroupBounds(tid.x, boxes, 6u * (levelOffset(P, level) + ancestorIndex(group, level)));
}

#else
struct LeafSearch
{
    uint P, leaf, lane;
    Bounds bounds;
    float3 p, best;
};
float3 leafPoint(LeafSearch s, uint i) { return sorted[i].xyz; }
Bounds treeBox(LeafSearch s, uint i)
{
    Bounds box;
    box.lo = uint3(boxes[6u * i], boxes[6u * i + 1u], boxes[6u * i + 2u]);
    box.hi = uint3(boxes[6u * i + 3u], boxes[6u * i + 4u], boxes[6u * i + 5u]);
    return box;
}
void reduceLeaf(inout Bounds bounds)
{
    bounds.reduceWarp();
    if (WaveIsFirstLane())
        bounds.flush();
    GroupMemoryBarrierWithGroupSync();
    bounds.lo = uint3(s_bounds[0], s_bounds[1], s_bounds[2]);
    bounds.hi = uint3(s_bounds[3], s_bounds[4], s_bounds[5]);
}

groupshared float3 s_query[kTreeBoxSize];
groupshared float s_third[kTreeBoxSize], s_distance[kTreeBoxSize];
#include "training/leaf_search.h"

[shader("compute")]
[numthreads(kTreeBoxSize, 1, 1)]
void main(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID)
{
    setFloatModes();
    const uint leaf = groupIndex(gid), idx = leaf * kTreeBoxSize + tid.x, P = event[kEvSurvivors];
    if (leaf * kTreeBoxSize >= P)
        return;
    clearGroupBounds(tid.x);
    const float scale = initialScale({ P, leaf, tid.x, Bounds(), float3(0.0f), float3(0.0f) });
    if (idx < P)
        for (uint c = 0u; c < 3u; ++c)
            scaling[3u * sort_value[idx] + c] = scale;
}
#endif
