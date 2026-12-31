#include "contract.slang"
#include "rasterizer.h"
#include "gaussian.slang"
#include "layout.slang"
#include "training/densification/frequency.h"

#pragma warning (disable : 41035)  // In main, the first view that counts loads the Gaussian.
[[vk::binding(1, 0)]] StructuredBuffer<uint> overflow_flag;
[[vk::binding(2, 0)]] StructuredBuffer<uint2> visibility_slots;
[[vk::binding(3, 0)]] StructuredBuffer<Mean2DConicOpacity> means2D_conic_opacity;
[[vk::binding(4, 0)]] StructuredBuffer<float> projected_grads;
[[vk::binding(5, 0)]] StructuredBuffer<float4> pos_opacity;
[[vk::binding(6, 0)]] StructuredBuffer<float4> rotation;
[[vk::binding(7, 0)]] StructuredBuffer<float> scaling;
[[vk::binding(8, 0)]] RWStructuredBuffer<uint> freq_stats;
#ifdef PROBE
[[vk::binding(9, 0)]] StructuredBuffer<uint> dL_dpixels_px2;
[[vk::binding(10, 0)]] StructuredBuffer<uint> probe_slot;
[[vk::binding(11, 0)]] RWStructuredBuffer<uint> probe_count;
[[vk::binding(12, 0)]] RWStructuredBuffer<float> probe_lossgrad;
#endif

typealias FreqCamera = View;

float sampleFrequency(FreqCamera cam, float px, float py)
{
    return sampleFrequency(bit_cast<Ptr<half>>(uint2(cam.map_lo, cam.map_hi)), px, py, int(it.W), int(it.H));
}

bool activeGaussian(uint idx, uint splat)
{
    const float max_T = projected_grads[gradWord(splat, kRecordFloats + kMaxTHit, it.splat_cap, it.flags)];
    const float opacity = pos_opacity[idx].w;
    const float x = projected_grads[kRecordFloats * splat], y = projected_grads[kRecordFloats * splat + 1u];
    return all(bool3(max_T != 0.0f, sigmoidApprox(opacity) > it.freq.opacity_threshold,
        x * x + y * y > it.freq.grad_threshold2));
}

struct Geometry
{
    float3x3 rotation;
    float3 scale;
};

void accumulateFreqCamera(FreqCamera cam, uint idx, uint splat, Geometry geometry, inout FreqStats stats)
{
    const uint first = kRecordFloats * splat + kCov2DDepth;
    const float3 cov = float3(projected_grads[first], projected_grads[first + 1u], projected_grads[first + 2u]);
    const float depth = projected_grads[first + 3u];
    const float2 mean2D = means2D_conic_opacity[splat].xy;
    const float2 sampled = splatSample(mean2D, cov.x, cov.y, cov.z, hashNormal2(cam.freq_seed0, cam.freq_seed1, idx));
    const float inv_wavelength_min = sampleFrequency(cam, sampled.x, sampled.y);
    const ProjectionJacobian J = projectionJacobian(cam.intrinsics, (mean2D.x - imageCentre().x) * cam.inv_focal_x,
        (mean2D.y - imageCentre().y) * cam.inv_focal_y, rcpApprox(depth));
    const float3 a2 = projectedAxesLengthSq(viewRotation(cam.view, geometry.rotation), geometry.scale, J);
    countView(stats, a2, inv_wavelength_min, it.freq);
}

#ifdef PROBE
static const uint kGroup = 8u, kLaneCells = (uint(kProbeCells) + kGroup - 1u) / kGroup;
groupshared uint s_active_count;
groupshared uint s_active_views[kStatisticsThreads];
groupshared Geometry s_geometry[kStatisticsThreads];

void accumulateProbeCameras(uint idx, uint views, Geometry geometry, uint lane)
{
    const uint first = probe_slot[idx] * kProbeCells;
    uint count[kLaneCells];
    float lossgrad[kLaneCells];
    [ForceUnroll]
    for (uint k = 0u; k < kLaneCells; ++k)
    {
        const uint cell = lane + kGroup * k;
        if (cell < kProbeCells)
        {
            count[k] = probe_count[first + cell];
            // Only the counts are ever cleared: a sum without a count is an old one.
            lossgrad[k] = (count[k] & 0xffffu) != 0u ? probe_lossgrad[first + cell] : 0.0f;
        }
    }
    for (uint v = 0u; v < it.views; ++v)
    {
        if (!viewVisible(views, v))
            continue;
        const FreqCamera cam = it.cams[v];
        const uint splat = splatSlot(visibility_slots[v * visibilityWords(it.P) + (idx >> 5)], idx);
        const float2 mean2D = means2D_conic_opacity[splat].xy;
        const float depth = projected_grads[kRecordFloats * splat + kCov2DDepth + 3u];
        const float3x3 Rt = viewRotation(cam.view, geometry.rotation);
        const float3 centre = float3((mean2D.x - imageCentre().x) * (depth * cam.inv_focal_x),
            (mean2D.y - imageCentre().y) * (depth * cam.inv_focal_y), depth);
        [ForceUnroll]
        for (uint k = 0u; k < kLaneCells; ++k)
        {
            const uint cell = lane + kGroup * k;
            if (cell >= kProbeCells)
                continue;
            const ProbePoint at = probePoint(cam.intrinsics, centre, Rt, geometry.scale, cell, it.freq.probe_radius,
                imageCentre().x, imageCentre().y, it.W, it.H);
            if (!at.visible)
                continue;
            const ProjectionJacobian J = projectionJacobian(cam.intrinsics, at.x_z, at.y_z, at.inv_z);
            const float eta_max = largestEta(projectedAxesLengthSq(Rt, geometry.scale, J),
                sampleFrequency(cam, at.px, at.py));
            count[k] += eta_max > it.freq.eta_high_threshold ? 0x10001u : 1u;
            lossgrad[k] += imageGradMagnitude(dL_dpixels_px2, v, at.px, at.py, int(it.W), int(it.H))
                * it.probe_grad_scale;
        }
    }
    [ForceUnroll]
    for (uint k = 0u; k < kLaneCells; ++k)
    {
        const uint cell = lane + kGroup * k;
        if (cell < kProbeCells)
        {
            probe_count[first + cell] = count[k];
            probe_lossgrad[first + cell] = lossgrad[k];
        }
    }
}
#endif

[shader("compute")]
[numthreads(kStatisticsThreads, 1, 1)]
void main(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID)
{
    setFloatModes();
    if (overflow_flag[0u] != 0u)
        return;
    const uint row = tid.x, first = groupIndex(gid) * kStatisticsThreads, idx = first + row;
    uint views = 0u;
#ifdef PROBE
    if (row == 0u)
        s_active_count = 0u;
    GroupMemoryBarrierWithGroupSync();
#endif
    if (idx < it.P)
    {
        Geometry geometry;
        FreqStats stats;
        for (uint v = 0u; v < it.views; ++v)
        {
            const uint2 seen = visibility_slots[v * visibilityWords(it.P) + (idx >> 5)];
            if (!gaussianVisible(seen, idx))
                continue;
            const uint splat = splatSlot(seen, idx);
            if (!activeGaussian(idx, splat))
                continue;
            if (views == 0u)
            {
                geometry = { quatToRotation(activateRotation(rotation[idx])), activateScale(loadScale(scaling, idx)) };
                stats = loadFreqStats(freq_stats, idx);
            }
            views |= 1u << v;
            accumulateFreqCamera(it.cams[v], idx, splat, geometry, stats);
        }
        if (views != 0u)
        {
            storeFreqStats(freq_stats, idx, stats);
#ifdef PROBE
            uint at;
            InterlockedAdd(s_active_count, 1u, at);
            s_active_views[at] = row | (views << 8);
            s_geometry[row] = geometry;
#endif
        }
    }
#ifdef PROBE
    GroupMemoryBarrierWithGroupSync();
    for (uint item = row; item < kGroup * s_active_count; item += kStatisticsThreads)
    {
        const uint packed = s_active_views[item / kGroup], active_row = packed & 0xffu;
        accumulateProbeCameras(first + active_row, packed >> 8, s_geometry[active_row], item % kGroup);
    }
#endif
}
