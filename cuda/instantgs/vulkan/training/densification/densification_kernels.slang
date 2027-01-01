#include "densification_kernels.h"
#include "gaussian.slang"
#include "layout.slang"
#include "training/densification/opacity.h"
#include "training/densification/selection.h"
#include "training/densification/split.h"

static const uint kGroupWords = kDensityGroup / 32u;
static const uint kDensityRows = kDensityGroup / kDensityThreads;
bool bitOf(uint word, uint i) { return ((word >> (i & 31u)) & 1u) != 0u; }

#if defined(DENSIFY_AND_CLONE) || defined(LONG_AXIS_SPLIT) || defined(SURVIVORS_LIST)
groupshared uint s_words[kGroupWords], s_before[kGroupWords];
void countWords(uint k, uint before)
{
    GroupMemoryBarrierWithGroupSync();
    if (k < kGroupWords)
    {
        for (uint q = 0u; q < k; ++q)
            before += countbits(s_words[q]);
        s_before[k] = before;
    }
    GroupMemoryBarrierWithGroupSync();
}
uint rankOf(uint at) { return s_before[at >> 5] + countbits(s_words[at >> 5] & ((1u << (at & 31u)) - 1u)); }

void appendGaussians<let KIND : uint, let COLUMN : uint>(uint k, uint group, uint gaussians)
{
    const uint base = group * kDensityGroup;
    if (k < kGroupWords)
        s_words[k] = base + 32u * k < gaussians ? masks[MK_KINDS * ((base >> 5) + k) + KIND] : 0u;
    countWords(k, group_starts[GC_COLUMNS * group + COLUMN]);
    for (uint at = k; at < kDensityGroup; at += kDensityThreads)
        if (bitOf(s_words[at >> 5], at))
            appendGaussian(base + at, rankOf(at));
}
#endif

MeanGradients meanGradients(DensificationStats stats)
{
    return meanGradients(stats.xyz_gradient_accum, stats.xyz_gradient_accum_abs, stats.meta & kDensificationViewLimit);
}

#ifdef SELECT_LONG_AXIS_PARENTS
[[vk::binding(1, 0)]] StructuredBuffer<float4> pos_opacity;
[[vk::binding(2, 0)]] StructuredBuffer<uint> densification_stats;
[[vk::binding(3, 0)]] RWStructuredBuffer<uint> masks;
[[vk::binding(4, 0)]] RWStructuredBuffer<uint> group_counts;

groupshared uint s_bits[kGroupWords];
groupshared uint s_parents;

[shader("compute")]
[numthreads(kDensityThreads, 1, 1)]
void main(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID)
{
    setFloatModes();
    const uint k = tid.x, group = groupIndex(gid), base = group * kDensityGroup;
    if (k < kGroupWords)
        s_bits[k] = 0u;
    if (k == 0u)
        s_parents = 0u;
    GroupMemoryBarrierWithGroupSync();
    for (uint at = k; at < kDensityGroup && base + at < ev.P; at += kDensityThreads)
    {
        const uint i = base + at;
        bool parent = longAxisScore(meanGradients(loadDensificationStats(densification_stats, i)))
            >= ev.split.threshold;
        if (ev.opacity_gate != 0u)
            parent = parent && sigmoidApprox(childOpacityLogit(pos_opacity[i].w, ev.split.child_opacity_scale))
                >= ev.prune_min_opacity;
        if (parent)
            InterlockedOr(s_bits[at >> 5], 1u << (at & 31u));
    }
    GroupMemoryBarrierWithGroupSync();
    if (k < kGroupWords && base + 32u * k < ev.P)
    {
        masks[MK_KINDS * ((base >> 5) + k) + MK_PARENT] = s_bits[k];
        InterlockedAdd(s_parents, countbits(s_bits[k]));
    }
    GroupMemoryBarrierWithGroupSync();
    if (k == GC_PARENTS || k == GC_CHILDREN)
        group_counts[GC_COLUMNS * group + k] = s_parents;
}
#endif

#ifdef STRUCTURE_DENSIFY_SELECT
[[vk::binding(1, 0)]] StructuredBuffer<uint> densification_stats;
[[vk::binding(2, 0)]] StructuredBuffer<uint> freq_stats;
[[vk::binding(3, 0)]] StructuredBuffer<float> scaling;
[[vk::binding(4, 0)]] RWStructuredBuffer<uint> masks;
#ifdef OPTIMIZER_PRUNE
[[vk::binding(5, 0)]] StructuredBuffer<float4> pos_opacity;
[[vk::binding(6, 0)]] StructuredBuffer<uint> moments;
[[vk::binding(7, 0)]] StructuredBuffer<uint> moment_exponents;
[[vk::binding(8, 0)]] RWStructuredBuffer<uint> prune_keys;
[[vk::binding(9, 0)]] RWStructuredBuffer<uint> select_work;
groupshared uint s_hist[1u << kPruneBits];

uint optimizerPruneKey(uint i, uint moment_start_step, bool pruned_or_protected)
{
    const uint moment_word = moments[wideWord(i, 1u, kMomentWords)] >> 16;
    const uint exponents = kMomentExponentWords * (i / kExponentBlockGaussians) + kOpacityExponents;
    float moment1, root;
    dequantize(moment_word, uint2(moment_exponents[exponents], moment_exponents[exponents + 1u]), 0u, moment1, root);
    const int start_step = max(int(moment_start_step), int(ev.moments_zeroed_step));
    return opacityPruneKey(root, int(ev.iteration) - start_step, ev.log2_beta2, pos_opacity[i].w, ev.prune_min_opacity,
        pruned_or_protected);
}
#endif

static const uint kWords = kPruneGroup / 32u;
groupshared uint s_bits[3u * kWords];

[shader("compute")]
[numthreads(kDensityThreads, 1, 1)]
void main(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID)
{
    setFloatModes();
    const uint k = tid.x, base = groupIndex(gid) * kPruneGroup;
    for (uint b = k; b < 3u * kWords; b += kDensityThreads)
        s_bits[b] = 0u;
#ifdef OPTIMIZER_PRUNE
    for (uint b = k; b < (1u << kPruneBits); b += kDensityThreads)
        s_hist[b] = 0u;
#endif
    GroupMemoryBarrierWithGroupSync();
    for (uint at = k; at < kPruneGroup && base + at < ev.P; at += kDensityThreads)
    {
        const uint i = base + at;
        const DensificationStats stats = loadDensificationStats(densification_stats, i);
        const FreqStats freq = loadFreqStats(freq_stats, i);
        const bool ever_visible = ((stats.meta >> kDensificationCountBits) & 1u) != 0u;
        const StructureChoice choice = structureChoice(meanGradients(stats), float(freq.accum_view_count),
            float(freq.eta_high_count), float(freq.eta_low_count), ever_visible, loadScale(scaling, i), ev.selection);

        const uint word = 3u * (at >> 5), bit = 1u << (at & 31u);
        if (choice.clone)
            InterlockedOr(s_bits[word], bit);
        if (choice.split)
            InterlockedOr(s_bits[word + 1u], bit);
        if (choice.prune)
            InterlockedOr(s_bits[word + 2u], bit);
#ifdef OPTIMIZER_PRUNE
        const uint key = optimizerPruneKey(i, stats.meta >> kMomentStartStepShift,
            choice.prune || choice.high_ratio_and_grad || choice.clone || choice.split);
        prune_keys[i] = key;
        InterlockedAdd(s_hist[key >> (32u - kPruneBits)], 1u);
#endif
    }
    GroupMemoryBarrierWithGroupSync();
    if (k < kWords && base + 32u * k < ev.P)
    {
        const uint word = MK_KINDS * ((base >> 5) + k);
        masks[word + MK_CLONE] = s_bits[3u * k];
        masks[word + MK_PARENT] = s_bits[3u * k + 1u];
        masks[word + MK_PRUNE] = s_bits[3u * k + 2u];
    }
#ifdef OPTIMIZER_PRUNE
    for (uint b = k; b < (1u << kPruneBits); b += kDensityThreads)
        if (s_hist[b] != 0u)
            InterlockedAdd(select_work[b], s_hist[b]);
#endif
}
#endif

uint3 splitGrid(FreqStats stats) { return max(stats.split_k, uint3(1u)); }

#ifdef SPLIT_PARENT_KEEP_COUNT
[[vk::binding(1, 0)]] StructuredBuffer<uint> freq_stats;
[[vk::binding(2, 0)]] StructuredBuffer<uint> probe_slot;
[[vk::binding(3, 0)]] StructuredBuffer<uint> probe_count;
[[vk::binding(4, 0)]] StructuredBuffer<float> probe_lossgrad;
[[vk::binding(5, 0)]] RWStructuredBuffer<uint> masks;
[[vk::binding(6, 0)]] RWStructuredBuffer<uint> keep_bits;
[[vk::binding(7, 0)]] RWStructuredBuffer<uint> group_counts;
[[vk::binding(8, 0)]] RWStructuredBuffer<uint> event;
[[vk::binding(9, 0)]] RWStructuredBuffer<uint> child_counts;

groupshared uint s_bits[kGroupWords];
groupshared uint s_counts[GC_KEEP];

// Order of the sums: cell j in lane j % 8, then lanes 4, 2, 1 apart.
uint probeKeepBits(uint slot)
{
    uint cells[kProbeCells];
    float inv_seen[kProbeCells], lossgrad[kProbeCells];
    float lane_sum[8];
    float seen_cells = 0.0f;
    [ForceUnroll]
    for (uint l = 0u; l < 8u; ++l)
        lane_sum[l] = 0.0f;
    [ForceUnroll]
    for (uint j = 0u; j < kProbeCells; ++j)
    {
        cells[j] = probe_count[slot * kProbeCells + j];
        lossgrad[j] = probe_lossgrad[slot * kProbeCells + j];
        const float seen = float(cells[j] & 0xffffu);
        inv_seen[j] = rcpApprox(max(seen, 1.0f));
        if (seen > 0.0f)
        {
            lane_sum[j & 7u] += lossgrad[j] * inv_seen[j];
            seen_cells += 1.0f;
        }
    }
    const float grad_sum = ((lane_sum[0] + lane_sum[4]) + (lane_sum[2] + lane_sum[6]))
        + ((lane_sum[1] + lane_sum[5]) + (lane_sum[3] + lane_sum[7]));
    const float mean_lossgrad = grad_sum * rcpApprox(max(seen_cells, 1.0f));
    const float inv_mean_lossgrad = rcpApprox(fmax(mean_lossgrad, kProbeLossEpsilon));
    uint bits = 0u;
    [ForceUnroll]
    for (uint j = 0u; j < kProbeCells; ++j)
    {
        const bool base_keep = (cells[j] & 0xffffu) != 0u
            && float(cells[j] >> 16) * inv_seen[j] > ev.selection.probe_split_ratio_threshold;
        const float loss_rel = mean_lossgrad > kProbeLossEpsilon ? lossgrad[j] * inv_seen[j] * inv_mean_lossgrad : 1.0f;
        if (base_keep && loss_rel >= ev.selection.probe_loss_ratio_threshold)
            bits |= 1u << j;
    }
    return bits;
}

[shader("compute")]
[numthreads(kDensityThreads, 1, 1)]
void main(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID)
{
    setFloatModes();
    const uint k = tid.x, group = groupIndex(gid), base = group * kDensityGroup;
    if (k < kGroupWords)
        s_bits[k] = 0u;
    if (k < GC_CHILDREN)
        s_counts[k] = 0u;
    GroupMemoryBarrierWithGroupSync();
    const bool probes = ev.probes != 0u;
    uint children = 0u, total_children;
    for (uint at = k; at < kDensityGroup && base + at < ev.P; at += kDensityThreads)
    {
        const uint i = base + at;
        if (!bitOf(masks[MK_KINDS * (i >> 5) + MK_PARENT], i))
            continue;
        uint bits = 0u;
        if (probes)
        {
            bits = probeKeepBits(probe_slot[i]);
            keep_bits[i] = bits;
        }
        const uint3 grid = splitGrid(loadFreqStats(freq_stats, i));
        if (!gridFits(grid))
            InterlockedOr(event[kEvGridOverflow], 1u);
        const uint count = childCount(bits, grid, probes);
        child_counts[i] = count;
        if (count != 0u)
            InterlockedOr(s_bits[at >> 5], 1u << (at & 31u));
        children = addSat(children, count);
    }
    groupPrefix(k, children, total_children);
    if (k < kGroupWords && base + 32u * k < ev.P)
    {
        const uint w = MK_KINDS * ((base >> 5) + k);
        masks[w + MK_PRUNE] |= s_bits[k];
        InterlockedAdd(s_counts[GC_CLONES], countbits(masks[w + MK_CLONE]));
        InterlockedAdd(s_counts[GC_PARENTS], countbits(s_bits[k]));
    }
    GroupMemoryBarrierWithGroupSync();
    if (k < GC_KEEP)
        group_counts[GC_COLUMNS * group + k] = k == GC_CHILDREN ? total_children : s_counts[k];
}
#endif

#if defined(SPLIT_PLAN_TOTALS) || defined(SURVIVOR_TOTALS)
[[vk::binding(1, 0)]] StructuredBuffer<uint> group_counts;
[[vk::binding(2, 0)]] RWStructuredBuffer<uint> group_starts;
[[vk::binding(3, 0)]] RWStructuredBuffer<uint> event;
[[vk::binding(4, 0)]] RWStructuredBuffer<uint> event_args;

uint sumColumn(uint k, uint groups, uint column)
{
    const uint chunk = blocksFor(groups, kDensityThreads), lo = min(k * chunk, groups), hi = min(lo + chunk, groups);
    uint sum = 0u, total;
    for (uint g = lo; g < hi; ++g)
        sum = addSat(sum, group_counts[GC_COLUMNS * g + column]);
    uint run = groupPrefix(k, sum, total);
    for (uint g = lo; g < hi; ++g)
    {
        group_starts[GC_COLUMNS * g + column] = run;
        run = addSat(run, group_counts[GC_COLUMNS * g + column]);
    }
    return total;
}

[shader("compute")]
[numthreads(kDensityThreads, 1, 1)]
void main(uint3 tid : SV_GroupThreadID)
{
    const uint k = tid.x;
#ifdef SPLIT_PLAN_TOTALS
    const uint groups = blocksFor(ev.P, kDensityGroup);
    const uint clones = sumColumn(k, groups, GC_CLONES), parents = sumColumn(k, groups, GC_PARENTS);
    const uint children = sumColumn(k, groups, GC_CHILDREN), added = addSat(clones, children);
    if (k != 0u)
        return;
    const bool fits = event[kEvGridOverflow] == 0u && addSat(ev.P, added) <= ev.capacity
        && (ev.probes == 0u || addSat(ev.probe_used, added) <= ev.capacity);
    event[kEvClone] = clones;
    event[kEvSplit] = parents;
    event[kEvTotal] = children;
    event[kEvFits] = fits ? 1u : 0u;
    dispatchArgs(event_args, EA_APPEND, fits ? groups : 0u);
    dispatchArgs(event_args, EA_CHILDREN, fits ? blocksFor(children, kDensityThreads) : 0u);
    dispatchArgs(event_args, EA_GAUSSIANS, fits ? blocksFor(ev.P + added, kDensityGroup) : 0u);
#else
    const uint added = event[kEvClone] + event[kEvTotal];
    const uint survivors = sumColumn(k, event[kEvFits] != 0u ? blocksFor(ev.P + added, kDensityGroup) : 0u, GC_KEEP);
    if (k != 0u)
        return;
    event[kEvSurvivors] = survivors;
    dispatchArgs(event_args, EA_SURVIVORS, blocksFor(survivors, kDensityThreads));
    dispatchArgs(event_args, EA_SORT, blocksFor(survivors, kRadixBlock));
    dispatchArgs(event_args, EA_SCAN, survivors != 0u ? kRadixDigits : 0u);
    dispatchArgs(event_args, EA_GATHER, blocksFor(survivors, kRecordThreads));
    dispatchArgs(event_args, EA_GATHER_BLOCKS, blocksFor(survivors, kExponentBlockGaussians));
#endif
}
#endif

#if defined(DENSIFY_AND_CLONE) || defined(DENSIFY_AND_SPLIT) || defined(LONG_AXIS_SPLIT)
[[vk::binding(1, 0)]] RWStructuredBuffer<float4> pos_opacity;
[[vk::binding(2, 0)]] RWStructuredBuffer<float> scaling;
[[vk::binding(3, 0)]] StructuredBuffer<uint> event;
[[vk::binding(4, 0)]] RWStructuredBuffer<uint> append_source;
[[vk::binding(5, 0)]] RWStructuredBuffer<uint> parent_list;  // Parent, first child.
#ifndef DENSIFY_AND_SPLIT
[[vk::binding(6, 0)]] StructuredBuffer<uint> masks;
[[vk::binding(7, 0)]] StructuredBuffer<uint> group_starts;
#endif

void storeScale(uint i, float3 s)
{
    scaling[3u * i] = s.x;
    scaling[3u * i + 1u] = s.y;
    scaling[3u * i + 2u] = s.z;
}

#ifdef DENSIFY_AND_CLONE
[[vk::binding(8, 0)]] StructuredBuffer<uint> child_counts;

void listParents(uint k, uint group)
{
    const uint first_gaussian = group * kDensityGroup + k * kDensityRows, row = GC_COLUMNS * group;
    uint counts[kDensityRows];
    uint children = 0u, parents = 0u;
    [ForceUnroll]
    for (uint r = 0u; r < kDensityRows; ++r)
    {
        const uint i = first_gaussian + r;
        const bool parent = i < ev.P && bitOf(masks[MK_KINDS * (i >> 5) + MK_PARENT], i);
        counts[r] = parent ? child_counts[i] : 0u;
        children += counts[r];
        parents += counts[r] != 0u ? 1u : 0u;
    }
    uint first = group_starts[row + GC_CHILDREN] + groupPrefix(k, children);
    uint at = group_starts[row + GC_PARENTS] + groupPrefix(k, parents);
    [ForceUnroll]
    for (uint r = 0u; r < kDensityRows; ++r)
        if (counts[r] != 0u)
        {
            parent_list[2u * at] = first_gaussian + r;
            parent_list[2u * at + 1u] = first;
            ++at;
            first += counts[r];
        }
}

void appendGaussian(uint i, uint j)
{
    pos_opacity[ev.P + j] = pos_opacity[i];
    storeScale(ev.P + j, loadScale(scaling, i));
    append_source[j] = i;
}

[shader("compute")]
[numthreads(kDensityThreads, 1, 1)]
void main(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID)
{
    setFloatModes();
    const uint group = groupIndex(gid);
    appendGaussians<MK_CLONE, GC_CLONES>(tid.x, group, ev.P);
    listParents(tid.x, group);
}

#elif defined(DENSIFY_AND_SPLIT)
[[vk::binding(6, 0)]] StructuredBuffer<float4> rotation;
[[vk::binding(7, 0)]] StructuredBuffer<uint> freq_stats;
[[vk::binding(8, 0)]] StructuredBuffer<uint> keep_bits;

uint lastStartLE(uint j)
{
    uint lo = 0u, hi = event[kEvSplit] - 1u;
    do
    {
        const uint mid = (lo + hi + 1u) >> 1;
        if (parent_list[2u * mid + 1u] <= j)
            lo = mid;
        else
            hi = mid - 1u;
    } while (lo < hi);
    return lo;
}

void writeAnalyticSplitChild(uint j)
{
    const uint p = lastStartLE(j);
    const uint parent = parent_list[2u * p], r = j - parent_list[2u * p + 1u];
    const uint3 k = splitGrid(loadFreqStats(freq_stats, parent));
    const uint3 cell = ev.probes != 0u ? keptCell(keep_bits[parent], k, r) : gridCell(k, r);
    const float3 raw = loadScale(scaling, parent);
    const float4 old = pos_opacity[parent];
    const float3 new_xyz = offsetSplitCentre(old.xyz, quatToRotation(activateRotation(rotation[parent])),
        splitOffset(cell.x, k.x, raw.x), splitOffset(cell.y, k.y, raw.y), splitOffset(cell.z, k.z, raw.z));
    const uint added = event[kEvClone] + j, dst = ev.P + added;
    pos_opacity[dst] = float4(new_xyz, childOpacityLogit(old.w, ev.selection.structure_child_opacity_scale));
    storeScale(dst, splitChildScale(raw, k, ev.selection.structure_child_scale_power));
    append_source[added] = parent;
}

[shader("compute")]
[numthreads(kDensityThreads, 1, 1)]
void main(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID)
{
    setFloatModes();
    const uint j = groupIndex(gid) * kDensityThreads + tid.x;
    if (j < event[kEvTotal])
        writeAnalyticSplitChild(j);
}

#else
[[vk::binding(8, 0)]] StructuredBuffer<float4> rotation;
[[vk::binding(9, 0)]] StructuredBuffer<uint> probe_slot;
[[vk::binding(10, 0)]] RWStructuredBuffer<uint> probe_count;

void appendGaussian(uint i, uint j)
{
    const float4 old = pos_opacity[i];
    const float3 raw = loadScale(scaling, i);
    const int axis = longAxis(raw);
    const float max_s = expApprox(raw[axis]);
    const float3 scale = longAxisChildScale(raw, axis, ev.split.log_long_axis_scale, ev.split.log_other_axis_scale);
    const float3x3 R = quatToRotation(activateRotation(rotation[i]));
    const float3 direction = float3(R[0][axis], R[1][axis], R[2][axis]);
    const float local_offset = max_s * ev.split.child_offset;
    precise const float3 displacement = direction * local_offset;
    const float opacity = childOpacityLogit(old.w, ev.split.child_opacity_scale);
    pos_opacity[i] = float4(old.xyz + displacement, opacity);
    pos_opacity[ev.P + j] = float4(old.xyz - displacement, opacity);
    storeScale(i, scale);
    storeScale(ev.P + j, scale);
    append_source[j] = i;
    if (ev.probes != 0u)
    {
        const uint cells = probe_slot[i] * kProbeCells;
        for (uint c = 0u; c < kProbeCells; ++c)
            probe_count[cells + c] = 0u;
    }
}

[shader("compute")]
[numthreads(kDensityThreads, 1, 1)]
void main(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID)
{
    setFloatModes();
    appendGaussians<MK_PARENT, GC_PARENTS>(tid.x, groupIndex(gid), ev.P);
}
#endif

#endif

#if defined(PRUNE_MASK) || defined(SURVIVORS_LIST)
[[vk::binding(1, 0)]] StructuredBuffer<uint> event;

#ifdef PRUNE_MASK
[[vk::binding(2, 0)]] StructuredBuffer<float4> pos_opacity;
[[vk::binding(3, 0)]] StructuredBuffer<float> scaling;
[[vk::binding(4, 0)]] RWStructuredBuffer<uint> masks;
[[vk::binding(5, 0)]] RWStructuredBuffer<uint> group_counts;
groupshared uint s_bits[kGroupWords];
groupshared uint s_count;

[shader("compute")]
[numthreads(kDensityThreads, 1, 1)]
void main(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID)
{
    setFloatModes();
    const uint k = tid.x, group = groupIndex(gid), base = group * kDensityGroup;
    const uint gaussians = ev.P + event[kEvClone] + event[kEvTotal];
    if (k < kGroupWords)
        s_bits[k] = 0u;
    if (k == 0u)
        s_count = 0u;
    GroupMemoryBarrierWithGroupSync();
    for (uint at = k; at < kDensityGroup && base + at < gaussians; at += kDensityThreads)
    {
        const uint i = base + at;
        const bool pruned = (ev.structure != 0u && i < ev.P && bitOf(masks[MK_KINDS * (i >> 5) + MK_PRUNE], i))
            || shouldPruneByOpacity(pos_opacity[i].w, ev.survivor_min_opacity)
            || (ev.max_scale > 0.0f && shouldPruneByScale(loadScale(scaling, i), ev.max_scale));
        if (!pruned)
            InterlockedOr(s_bits[at >> 5], 1u << (at & 31u));
    }
    GroupMemoryBarrierWithGroupSync();
    if (k < kGroupWords && base + 32u * k < gaussians)
    {
        masks[MK_KINDS * ((base >> 5) + k) + MK_KEEP] = s_bits[k];
        InterlockedAdd(s_count, countbits(s_bits[k]));
    }
    GroupMemoryBarrierWithGroupSync();
    if (k == 0u)
        group_counts[GC_COLUMNS * group + GC_KEEP] = s_count;
}

#else
[[vk::binding(2, 0)]] StructuredBuffer<uint> masks;
[[vk::binding(3, 0)]] StructuredBuffer<uint> group_starts;
[[vk::binding(4, 0)]] RWStructuredBuffer<uint> sort_value;

void appendGaussian(uint i, uint j) { sort_value[j] = i; }

[shader("compute")]
[numthreads(kDensityThreads, 1, 1)]
void main(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID)
{
    appendGaussians<MK_KEEP, GC_KEEP>(tid.x, groupIndex(gid), ev.P + event[kEvClone] + event[kEvTotal]);
}
#endif
#endif

#ifdef ENCODE_HILBERT_KEYS
[[vk::binding(1, 0)]] StructuredBuffer<uint> event;
[[vk::binding(2, 0)]] RWStructuredBuffer<uint> sort_value;
[[vk::binding(3, 0)]] RWStructuredBuffer<uint> sort_key;
[[vk::binding(4, 0)]] StructuredBuffer<float4> pos_opacity;
[[vk::binding(5, 0)]] StructuredBuffer<uint> masks;

[shader("compute")]
[numthreads(kDensityThreads, 1, 1)]
void main(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID)
{
    setFloatModes();
    const uint at = groupIndex(gid) * kDensityThreads + tid.x;
    if (at >= event[kEvSurvivors])
        return;
    const uint gaussian = sort_value[at];
    const bool reset = ev.long_axis != 0u
        && (gaussian >= ev.P || bitOf(masks[MK_KINDS * (gaussian >> 5) + MK_PARENT], gaussian));
    const float3 centre = float3(ev.scene_x, ev.scene_y, ev.scene_z);
    float3 coord = pos_opacity[gaussian].xyz;
    [ForceUnroll]
    for (uint c = 0u; c < 3u; ++c)
        coord[c] = contracted(coord[c], centre[c], ev.scene_inv_extent);
    sort_key[at] = coord2Hilbert(coord);
    sort_value[at] = gaussian | (reset ? kMomentReset : 0u);
}
#endif
