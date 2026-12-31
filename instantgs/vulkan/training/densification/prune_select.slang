#include "densification_kernels.h"
#include "math.slang"

[[vk::binding(1, 0)]] StructuredBuffer<uint> prune_keys;
[[vk::binding(2, 0)]] RWStructuredBuffer<uint> select_work;
[[vk::binding(3, 0)]] RWStructuredBuffer<uint> masks;

groupshared uint s_found[3];
#include "training/densification/prune_cut.h"

#ifdef DIGIT
static const uint kShift = DIGIT == 1 ? kPruneLastBits : 0u, kBins = 1u << (DIGIT == 1 ? kPruneBits : kPruneLastBits);
static const uint kPrefixShift = DIGIT == 1 ? 32u - kPruneBits : kPruneLastBits;
static const uint kOut = uint(DIGIT) << kPruneBits;
groupshared uint s_hist[kBins];

void flushBins(uint k)
{
    GroupMemoryBarrierWithGroupSync();
    for (uint b = k; b < kBins; b += kDensityThreads)
        if (s_hist[b] != 0u)
            InterlockedAdd(select_work[kOut + b], s_hist[b]);
}

[shader("compute")]
[numthreads(kDensityThreads, 1, 1)]
void main(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID)
{
    const uint k = tid.x, base = groupIndex(gid) * kPruneGroup, end = min(base + kPruneGroup, ev.P);
    uint prefix = 0u, rank = 0u, count = 0u;
    if (!cutPrefix(select_work, k, DIGIT, int(ev.P), int(ev.max_remove), prefix, rank, count))
        return;
    for (uint b = k; b < kBins; b += kDensityThreads)
        s_hist[b] = 0u;
    GroupMemoryBarrierWithGroupSync();
    for (uint i = base + k; i < end; i += kDensityThreads)
    {
        const uint key = prune_keys[i];
        if ((key >> kPrefixShift) == prefix)
            InterlockedAdd(s_hist[(key >> kShift) & (kBins - 1u)], 1u);
    }
    flushBins(k);
}

#else
static const uint kWords = kPruneGroup / 32u;
groupshared uint s_bits[kWords];
void flushBits(uint k, uint base)
{
    if (k < kWords && s_bits[k] != 0u)
        masks[MK_KINDS * ((base >> 5) + k) + MK_PRUNE] |= s_bits[k];
}

#ifdef MARK
groupshared uint s_ties;

[shader("compute")]
[numthreads(kDensityThreads, 1, 1)]
void main(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID)
{
    const uint k = tid.x, group = groupIndex(gid), base = group * kPruneGroup;
    uint cut = 0u, rank = 0u, count = 0u;
    const bool any = cutPrefix(select_work, k, 3u, int(ev.P), int(ev.max_remove), cut, rank, count);
    if (group == 0u && k == 0u)
    {
        select_work[kPruneCut] = cut;
        select_work[kPruneCut + 1u] = rank;
        select_work[kPruneCut + 2u] = count;
    }
    if (!any)
        return;
    if (k < kWords)
        s_bits[k] = 0u;
    if (k == 0u)
        s_ties = 0u;
    GroupMemoryBarrierWithGroupSync();
    const bool all_equal = rank == count;
    uint equal = 0u;
    for (uint at = k; at < kPruneGroup && base + at < ev.P; at += kDensityThreads)
    {
        const uint key = prune_keys[base + at];
        if (key < cut || (all_equal && key == cut))
            InterlockedOr(s_bits[at >> 5], 1u << (at & 31u));
        equal += key == cut ? 1u : 0u;
    }
    if (equal != 0u)
        InterlockedAdd(s_ties, equal);
    GroupMemoryBarrierWithGroupSync();
    flushBits(k, base);
    if (k == 0u)
        select_work[kPruneTies + group] = s_ties;
}

#else
[shader("compute")]
[numthreads(kDensityThreads, 1, 1)]
void main(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID)
{
    const uint k = tid.x, group = groupIndex(gid), base = group * kPruneGroup;
    const uint take = select_work[kPruneCut + 1u];
    if (take == 0u || take == select_work[kPruneCut + 2u] || select_work[kPruneTies + group] == 0u)
        return;
    const uint cut = select_work[kPruneCut];
    uint earlier = 0u, total;
    for (uint b = k; b < group; b += kDensityThreads)
        earlier += select_work[kPruneTies + b];
    groupPrefix(k, earlier, total);
    uint rank = total;
    if (rank >= take)
        return;
    if (k < kWords)
        s_bits[k] = 0u;
    GroupMemoryBarrierWithGroupSync();
    for (uint row = 0u; row < kPruneGroup / kDensityThreads && rank < take; ++row)
    {
        const uint at = row * kDensityThreads + k;
        const uint equal = base + at < ev.P && prune_keys[base + at] == cut ? 1u : 0u;
        const uint offset = groupPrefix(k, equal, total);
        if (equal != 0u && rank + offset < take)
            InterlockedOr(s_bits[at >> 5], 1u << (at & 31u));
        rank += total;
    }
    GroupMemoryBarrierWithGroupSync();
    flushBits(k, base);
}
#endif
#endif
