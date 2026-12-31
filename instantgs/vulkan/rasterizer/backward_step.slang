#define BLOCK_SLOTS 8
#include "projection.slang"
#include "block32.slang"
#include "layout.slang"
#include "adam.slang"

[[vk::binding(1, 0)]] RWStructuredBuffer<float4> pos_opacity;
[[vk::binding(2, 0)]] RWStructuredBuffer<float4> rotation;
[[vk::binding(3, 0)]] RWStructuredBuffer<float> scaling;
[[vk::binding(4, 0)]] RWStructuredBuffer<uint> sh_rest;
[[vk::binding(5, 0)]] RWStructuredBuffer<uint> moments;
[[vk::binding(6, 0)]] RWStructuredBuffer<uint2> moment_exponents;
[[vk::binding(7, 0)]] RWStructuredBuffer<uint> sh_moments;
[[vk::binding(8, 0)]] RWStructuredBuffer<uint> sh_exponents;
[[vk::binding(9, 0)]] RWStructuredBuffer<uint> densification_stats;
[[vk::binding(10, 0)]] RWStructuredBuffer<uint> ema_residual;
[[vk::binding(11, 0)]] StructuredBuffer<uint2> visibility_slots;
[[vk::binding(12, 0)]] StructuredBuffer<uint> clamped_bits;
[[vk::binding(13, 0)]] RWStructuredBuffer<float4> projected_grads;
[[vk::binding(14, 0)]] StructuredBuffer<float> grad_words;
[[vk::binding(15, 0)]] StructuredBuffer<float> entropy_reciprocals;
[[vk::binding(16, 0)]] StructuredBuffer<uint> overflow_flag;
[[vk::binding(17, 0)]] RWStructuredBuffer<BlockBounds> block_bounds;
[[vk::binding(18, 0)]] RWStructuredBuffer<float> dc;

struct Mean2DConicColorGrad
{
    float2 dL_dmean2D;
    float3 dL_dconic2D;
    float3 dL_dcolors;
    float opacity;
    float2 mean_abs;
};
#include "rasterizer/gaussian_backward.h"

Mean2DConicColorGrad loadProjectedGrad(uint splat)
{
    Mean2DConicColorGrad g = {};
    const float4 a = projected_grads[2u * splat], b = projected_grads[2u * splat + 1u];
    g.dL_dmean2D = a.xy;
    g.dL_dconic2D = float3(a.zw, b.x);
    g.dL_dcolors = b.yzw;
    g.opacity = grad_words[gradWord(splat, kRecordFloats, it.splat_cap, it.flags)];
    if ((it.flags & FLAG_ABS_GRAD) != 0u)
        g.mean_abs = float2(grad_words[gradWord(splat, kRecordFloats + kAbsMean, it.splat_cap, it.flags)],
            grad_words[gradWord(splat, kRecordFloats + kAbsMean + 1u, it.splat_cap, it.flags)]);
    return g;
}

// When it is 0, so is the gradient of the opacity, outside the record: it comes from the same pixels.
uint unsignedBits(Mean2DConicColorGrad g)
{
    const uint3 bits = asuint(g.dL_dconic2D) | asuint(g.dL_dcolors);
    return (asuint(g.dL_dmean2D.x) | asuint(g.dL_dmean2D.y) | bits.x | bits.y | bits.z) & 0x7fffffffu;
}

void addDensificationStats(inout DensificationStats stats, float2 abs_grad)
{
    stats.xyz_gradient_accum_abs += length2D(abs_grad);
    stats.meta = (stats.meta & ~kDensificationViewLimit) | ((stats.meta + 1u) & kDensificationViewLimit)
        | (1u << kDensificationCountBits);
}

struct RenderGradient
{
    float3 mean, scale;
    float4 rotation;
    float opacity;
    float3 color[kRegisterViews], dc;
    uint color_views;
    bool nonzero;
};

uint4 loadClampedBits(uint view, uint idx)
{
    const uint words = visibilityWords(it.P), plane = it.views * words, word = view * words + (idx >> 5);
    return uint4(clamped_bits[word], clamped_bits[word + plane], clamped_bits[word + 2u * plane], 0u);
}

RenderGradient sumViewGradients(uint idx, uint visible_views, float3 mean, float3 scale_raw, float4 rotation_raw)
{
    RenderGradient sum = {};
    const GaussianActivations act = activateGaussian(scale_raw, rotation_raw);
    const float3x3 R = quatToRotation(act.rotation);
    float3x3 grad_scaled_rotation = float3x3(0.0f);
    const bool gather = (it.flags & FLAG_ABS_GRAD) != 0u, with_statistics = (it.flags & FLAG_FREQ_STATS) != 0u;
    DensificationStats stats = {};
    if (gather)
        stats = loadDensificationStats(densification_stats, idx);
    uint record_bits = 0u;
    [ForceUnroll]
    for (uint v = 0u; v < VIEWS; ++v)
    {
        if (!viewVisible(visible_views, v))
            continue;
        const uint splat = splatSlot(visibility_slots[v * visibilityWords(it.P) + (idx >> 5)], idx);
        const Mean2DConicColorGrad g = loadProjectedGrad(splat);
        if (gather)
            addDensificationStats(stats, g.mean_abs);
        const uint bits = unsignedBits(g);
        record_bits |= bits;
        if (bits == 0u)
            continue;
        const float3 color = colorGradient(g.dL_dcolors, loadClampedBits(v, idx), idx);
        sum.color_views |= uint(any(color != 0.0f)) << v;
        sum.dc += SH_C0 * color;
        if (v < kRegisterViews)
            sum.color[v] = color;
        else
            storeStaged(stagedGradient(v, idx % kBlockThreads), color);
        float2 grad2d;
        float4 cov2D_depth;
        float inv_filter_opacity;
        sum.mean += computeCov2DBackward(mean, act.scale, R, it.cams[v].intrinsics, it.cams[v].view, g,
            grad_scaled_rotation, grad2d, cov2D_depth, inv_filter_opacity);
        const float2 dL_dmean2D = float2(float(it.W), float(it.H)) * grad2d;
        if (gather)
            stats.xyz_gradient_accum += length2D(dL_dmean2D);
        sum.opacity += inv_filter_opacity * g.opacity;
        if (with_statistics)
        {
            projected_grads[2u * splat] = float4(dL_dmean2D, g.dL_dconic2D.xy);
            projected_grads[(kRecordFloats * splat + kCov2DDepth) / 4u] = cov2D_depth;
        }
    }
    if (gather)
        storeDensificationStats(densification_stats, idx, stats);
    sum.nonzero = record_bits != 0u;
    if (sum.nonzero)
        scaleRotationGrad(act, R, grad_scaled_rotation, sum.scale, sum.rotation);
    return sum;
}

void loadRestCoefficients(uint idx, int degree, out float3 sh[kShRestCoefficients])
{
    [ForceUnroll]
    for (int band = 1; band <= kShMaxDegree; ++band)
        if (band <= degree)
            [ForceUnroll]
            for (int k = band * band - 1; k < band * (band + 2); ++k)
                sh[k] = loadShRest(sh_rest, idx, uint(k));
}

uint visibleViews(uint block, uint idx, inout uint block_visible)
{
    uint views = 0u;
    [ForceUnroll]
    for (uint v = 0u; v < VIEWS; ++v)
    {
        const uint2 seen = visibility_slots[v * visibilityWords(it.P) + block];
        block_visible |= seen.x;
        views |= uint(gaussianVisible(seen, idx)) << v;
    }
    return views;
}

[shader("compute")]
[numthreads(kBlockThreads, 1, 1)]
void main(uint3 gid : SV_GroupID, uint local_index : SV_GroupIndex)
{
    setHalfModes();
    const bool overflow = overflow_flag[0u] != 0u;
    // The blocks run backwards: the next projection finds the first Gaussians in the cache.
    const uint group = blocksFor(it.P, kBlockThreads) - 1u - groupIndex(gid);
    const uint block = group * (kBlockThreads / kExponentBlockGaussians) + blockStart(local_index);
    const uint idx = block * kExponentBlockGaussians + blockLane();
    if (block * kExponentBlockGaussians >= it.P)
        return;
    const bool live = idx < it.P;

    uint block_visible = 0u;
    const uint visible_views = visibleViews(block, idx, block_visible);
    const bool sparse = (it.flags & FLAG_SPARSE) != 0u;
    if (overflow || (sparse && block_visible == 0u))
        return;
    const bool visible = visible_views != 0u;

    float4 position = float4(0.0f);
    RenderGradient gradient = {};
    if (visible)
    {
        const float3 scale_raw = loadScale(scaling, idx);
        const float4 rotation_raw = rotation[idx];
        position = pos_opacity[idx];
        gradient = sumViewGradients(idx, visible_views, position.xyz, scale_raw, rotation_raw);
    }
    const bool update = live && (!sparse || gradient.nonzero);

    float opacity_gradient = 0.0f, opacity_entropy = 0.0f;
    bool entropy_applies = false;
    if (visible)
    {
        const float p = sigmoidApprox(position.w);
        if (it.adam.entropy_weight != 0.0f)
            opacity_entropy = opacityEntropy(p, position.w, visible_views, entropy_applies);
        opacity_gradient = gradient.opacity * (1.0f - p);
    }
    const bool update_opacity = update || entropy_applies;
    uint any_update[2] = { update ? 1u : 0u, update_opacity ? 1u : 0u };
    blockMax<2>(any_update);
    const bool block_updates = any_update[0] != 0u;

    scaleRotationAdamStepGaussian(idx, block, gradient.scale, gradient.rotation, block_updates, live, update);

    float3 direction[kRegisterViews] = {};
    if (it.sh_degree > 0u && gradient.color_views != 0u)
    {
        float3 sh[kShRestCoefficients];
        loadRestCoefficients(idx, it.sh_degree, sh);
        [ForceUnroll]
        for (uint v = 0u; v < VIEWS; ++v)
        {
            if (!viewVisible(gradient.color_views, v))
                continue;
            const float3 gradient_v = v < kRegisterViews ? gradient.color[v]
                : loadStaged(stagedGradient(v, idx % kBlockThreads));
            float3 direction_v = float3(0.0f);
            g_view = v;
            gradient.mean += computeColorFromSHPositionGradient(it.sh_degree, position.xyz, cameraCentre(), sh,
                gradient_v, direction_v);
            if (v < kRegisterViews)
                direction[v] = direction_v;
            else
                storeStaged(stagedDirection(v, idx % kBlockThreads), direction_v);
        }
    }
    dcAdamStepGaussian(idx, block, gradient.dc, block_updates, live, update);

    xyzOpacityAdamStepGaussian(idx, block, gradient.mean, block_updates, live, update, update_opacity,
        any_update[1] != 0u, opacity_gradient, opacity_entropy);
    if (VIEWS <= kBlockBoundsViews)
        storeBlockBounds(block_bounds, idx, pos_opacity, scaling);

    // The SH rest of a Gaussian that no view sees stays as it is, in a dense step too.
    if (block_updates && block_visible != 0u)
        shAdamStepGaussian(idx, block, direction, gradient.color, gradient.color_views, live, update && visible);
}
