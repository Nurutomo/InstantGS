#include "contract.slang"
#include "block32.slang"
#include "kernels.h"

[[vk::binding(1, 0)]] RWStructuredBuffer<uint> status;

#ifdef PLACE_TILES
[[vk::binding(2, 0)]] StructuredBuffer<uint> tile_count;
[[vk::binding(3, 0)]] RWStructuredBuffer<uint> plan_sums;
[[vk::binding(4, 0)]] RWStructuredBuffer<uint> long_tiles;
[[vk::binding(5, 0)]] RWStructuredBuffer<uint2> ranges;
[[vk::binding(6, 0)]] RWStructuredBuffer<uint> deep_first;
groupshared uint s_hist[kLengthBins];
groupshared uint s_sums[kPlanChunkWords];

void listLongTile(uint tile, uint count)
{
    const uint parts = longTileParts(count);
    uint at;
    InterlockedAdd(status[TS_LONG_TILES], parts, at);
    const uint groups = at + parts;
    InterlockedMax(status[TS_IND_LONG], min(groups, kDispatchRow));
    InterlockedMax(status[TS_IND_LONG + 1u], blocksFor(groups, kDispatchRow));
    for (uint part = 0u; part < parts; ++part)
        long_tiles[at + part] = tile;
}

[shader("compute")]
[numthreads(kPlanChunk, 1, 1)]
void main(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID)
{
    const uint k = tid.x, chunk = groupIndex(gid), tile = chunk * kPlanChunk + k, num_tiles = tileTotal();
    s_hist[k] = 0u;
    if (k < kPlanChunkWords)
        s_sums[k] = 0u;
    if (tile < TS_WORDS - TS_COUNTS)
        status[TS_COUNTS + tile] = 0u;
    const uint count = tile < num_tiles ? tile_count[tile] : 0u;
    uint first;
    InterlockedAdd(status[TS_PAIRS], count, first);
    GroupMemoryBarrierWithGroupSync();
    if (tile < num_tiles)
    {
        ranges[tile] = { first, first + count };
        InterlockedAdd(s_hist[binOf(count)], 1u);
    }
    [ForceUnroll]
    for (uint w = 0u; w < kPlanChunkWords; ++w)
    {
        const uint buckets = bucketsOf(count, kMinBucketShift + w);
        if (buckets != 0u)
            InterlockedAdd(s_sums[w], buckets);
    }
    if (count > it.tile_cap)
    {
        uint deep;
        InterlockedAdd(status[TS_DEEP], count - it.tile_cap, deep);
        deep_first[tile] = num_tiles * it.tile_cap + deep - it.tile_cap;
    }
    // The list has room for the long tiles of pair_cap pairs, no more.
    if (count > kSortCap && first + count <= it.pair_cap)
        listLongTile(tile, count);
    GroupMemoryBarrierWithGroupSync();
    const uint in_bin = s_hist[k];
    if (in_bin != 0u)
        InterlockedAdd(plan_sums[k], in_bin);
    if (k < kPlanChunkWords)
        plan_sums[chunkAt(chunk) + k] = s_sums[k];
    if (tile == 0u)
    {
        dispatchArgs(status, TS_IND_SPILL, blocksFor(status[TS_SPILLED], kRecordThreads));
        status[TS_IND_LONG + 2u] = 1u;
    }
}
#endif

uint neededPairs() { return neededPairs(status[TS_PAIRS], status[TS_SPILLED], status[TS_LARGE]); }

#ifdef PLACE_SPILLED_PAIRS
[[vk::binding(2, 0)]] StructuredBuffer<uint4> spill;
[[vk::binding(3, 0)]] StructuredBuffer<uint> deep_first;
[[vk::binding(4, 0)]] RWStructuredBuffer<uint2> pairs;

[shader("compute")]
[numthreads(kRecordThreads, 1, 1)]
void main(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID)
{
    const uint i = groupIndex(gid) * kRecordThreads + tid.x;
    if (neededPairs() > it.pair_cap || i >= status[TS_SPILLED])
        return;
    const uint4 e = spill[i];
    pairs[deep_first[e.x] + e.y] = e.zw;
}
#endif

#ifdef SORT
[[vk::binding(2, 0)]] StructuredBuffer<uint2> ranges;
[[vk::binding(3, 0)]] StructuredBuffer<uint> deep_first;
[[vk::binding(4, 0)]] StructuredBuffer<uint2> pairs;
[[vk::binding(5, 0)]] RWStructuredBuffer<uint> point_list;

#ifdef LONG
[[vk::binding(6, 0)]] StructuredBuffer<uint> long_tiles;
static const uint kThreads = kLongSortThreads;
groupshared uint s_entries[kLongSortCap];
groupshared uint s_near, s_far;
#else
static const uint kThreads = kSortThreads;
groupshared uint s_entries[kSortCap];
#endif

#ifdef WAVE
static const uint kWave = WAVE;
#else
static const uint kWave = 1u;  // Waves of an unknown size: every thread for itself, the threads meet in shared memory.
#endif

[ForceInline]
void compareExchange<let E : int>(inout uint r[E], uint flip, uint top)
{
    if (flip < uint(E))
    {
        [ForceUnroll]
        for (uint e = 0u; e < uint(E); ++e)
            if ((e & top) == 0u)
                order2(r[e], r[e ^ flip]);
        return;
    }
    uint other[E];
    [ForceUnroll]
    for (uint e = 0u; e < uint(E); ++e)
        other[e] = fromPartner(r[e ^ (flip % uint(E))], flip / uint(E));
    [ForceUnroll]
    for (uint e = 0u; e < uint(E); ++e)
        r[e] = minOrMax(r[e], other[e], (WaveGetLaneIndex() & (top / uint(E))) != 0u);
}

[ForceInline]
void bitonicSortWarp<let E : int>(inout uint r[E])
{
    [ForceUnroll]
    for (uint size = 2u; size <= kWave * uint(E); size *= 2u)
    {
        compareExchange(r, size - 1u, size / 2u);
        [ForceUnroll]
        for (uint step = size / 4u; step >= 1u; step /= 2u)
            compareExchange(r, step, step);
    }
}

[ForceInline]
void storeEntries<let E : int>(uint r[E], uint k)
{
    [ForceUnroll]
    for (uint e = 0u; e < uint(E); ++e)
        s_entries[uint(E) * k + e] = r[e];
    GroupMemoryBarrierWithGroupSync();
}

[ForceInline]
void compareExchangeWarps<let E : int>(inout uint r[E], uint flip, uint k)
{
    storeEntries(r, k);
    const uint first = uint(E) * k, partner = first ^ (flip & ~(uint(E) - 1u));
    const bool mirrored = (flip & 1u) != 0u;
    [ForceUnroll]
    for (uint e = 0u; e < uint(E); ++e)
        r[e] = minOrMax(r[e], mirrored ? s_entries[partner + uint(E) - 1u - e] : s_entries[partner + e],
            (first ^ flip) < first);
    GroupMemoryBarrierWithGroupSync();
}

// Entries past n hold the largest value: of several waves, one that starts beyond n has only those, nothing to sort.
[ForceInline]
void sortEntries<let E : int>(inout uint r[E], uint n, uint k)
{
    const bool idle = kThreads > kWave && WaveActiveAllTrue(uint(E) * k >= n);
    if (!idle)
        bitonicSortWarp(r);
    for (uint size = 2u * kWave * uint(E); size <= kThreads * uint(E) && size / 2u < n; size *= 2u)
    {
        compareExchangeWarps(r, size - 1u, k);
        for (uint step = size / 4u; step >= kWave * uint(E); step /= 2u)
            compareExchangeWarps(r, step, k);
        if (!idle)
        {
            [ForceUnroll]
            for (uint step = kWave * uint(E) / 2u; step >= 1u; step /= 2u)
                compareExchange(r, step, step);
        }
    }
    storeEntries(r, k);
}

struct TilePairs
{
    uint room, deep;
    __subscript(uint i) -> uint2 { get { return pairs[(i < it.tile_cap ? room : deep) + i]; } }
};
TilePairs tilePairs(uint tile, uint n)
{
    return {tile * it.tile_cap, n > it.tile_cap ? deep_first[tile] : 0u};
}

// A pair is a number of 64 bits in two words, the depth in the upper one: y.
bool less(uint2 a, uint2 b) { return a.y < b.y || (a.y == b.y && a.x < b.x); }

void writeOrder(uint n, uint slot_bits, TilePairs tile_pairs, uint first_out, uint k)
{
    const uint slot_mask = (1u << slot_bits) - 1u;
    for (uint i = k; i < n; i += kThreads)
    {
        const uint e = s_entries[i], key = e >> slot_bits;
        const uint2 pair = tile_pairs[e & slot_mask];
        uint at = i;
        const bool tied_before = i > 0u && (s_entries[i - 1u] >> slot_bits) == key;
        const bool tied_after = i + 1u < n && (s_entries[i + 1u] >> slot_bits) == key;
        if (tied_before || tied_after)
        {
            uint j = i;
            while (j > 0u && (s_entries[j - 1u] >> slot_bits) == key) --j;
            at = j;
            for (; j < n && (s_entries[j] >> slot_bits) == key; ++j)
                at += uint(less(tile_pairs[s_entries[j] & slot_mask], pair));
        }
        point_list[first_out + at] = splatOf(pair.x);
    }
}

#ifndef LONG
[ForceInline]
void sortTile<let E : int>(TilePairs tile_pairs, uint n, uint k)
{
    uint r[E];
    // The threads of a wave read adjacent pairs together; without waves the last threads take the padding, see idle.
    [ForceUnroll]
    for (uint e = 0u; e < uint(E); ++e)
    {
        const uint i = kWave == 32u ? kThreads * e + k : uint(E) * k + e;
        r[e] = i < n ? ((tile_pairs[i].y >> kSortSlotBits) << kSortSlotBits) | i : 0xffffffffu;
    }
    sortEntries(r, n, k);
}

[shader("compute")]
[numthreads(kThreads, 1, 1)]
void main(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID)
{
    const uint k = blockThread(tid.x);
    const uint tile = groupIndex(gid);
    if (tile >= tileTotal())
        return;
    const uint2 range = ranges[tile];
    const uint n = range.y - range.x;
    if (n == 0u || n > kSortCap || neededPairs() > it.pair_cap)
        return;
    const TilePairs tile_pairs = tilePairs(tile, n);
    if (n <= 64u)
        sortTile<1>(tile_pairs, n, k);
    else if (n <= 128u)
        sortTile<2>(tile_pairs, n, k);
    else if (n <= 256u)
        sortTile<4>(tile_pairs, n, k);
    else
        sortTile<8>(tile_pairs, n, k);
    writeOrder(n, kSortSlotBits, tile_pairs, range.x, k);
}
#else
static const uint kCutBits = 10u, kCutBins = 1u << kCutBits, kCutBinsPerThread = kCutBins / kThreads;
groupshared uint s_bin, s_before, s_count, s_taken;

struct Cut { uint2 pair; uint rank; };

uint2 minus(uint2 a, uint2 b) { return uint2(a.x - b.x, a.y - b.y - uint(a.x < b.x)); }
uint2 shiftedLeft(uint a, uint n) { return n < 32u ? uint2(a << n, (a >> 1) >> (31u - n)) : uint2(0u, a << (n - 32u)); }
uint2 shiftedRight(uint2 a, uint n)
{
    return n < 32u ? uint2(((a.y << 1) << (31u - n)) | (a.x >> n), a.y >> n) : uint2(a.y >> (n - 32u), 0u);
}

Cut cutBefore(uint target, TilePairs tile_pairs, uint n, uint near_key, uint bits, uint k)
{
    Cut cut = {uint2(0u, near_key), 0u};
    do
    {
        bits = max(bits, kCutBits) - kCutBits;
        for (uint b = k; b < kCutBins; b += kThreads)
            s_entries[b] = 0u;
        GroupMemoryBarrierWithGroupSync();
        for (uint i = k; i < n; i += kThreads)
        {
            // A pair before the cut wraps round to a large number.
            const uint2 bin = shiftedRight(minus(tile_pairs[i], cut.pair), bits);
            if (bin.y == 0u && bin.x < kCutBins)
                InterlockedAdd(s_entries[bin.x], 1u);
        }
        GroupMemoryBarrierWithGroupSync();
        uint sum = 0u;
        [ForceUnroll]
        for (uint b = 0u; b < kCutBinsPerThread; ++b)
            sum += s_entries[k * kCutBinsPerThread + b];
        uint before = cut.rank + groupPrefix(k, sum);
        [ForceUnroll]
        for (uint b = 0u; b < kCutBinsPerThread; ++b)
        {
            const uint bin = k * kCutBinsPerThread + b, count = s_entries[bin];
            if (target - before < count)
            {
                s_bin = bin;
                s_before = before;
                s_count = count;
            }
            before += count;
        }
        GroupMemoryBarrierWithGroupSync();
        cut.pair += shiftedLeft(s_bin, bits);  // No carry: the low word is 0 until its bits are cut.
        cut.rank = s_before;
    } while (s_count > kLongSortCap - kLongSortPart);
    return cut;
}

[ForceInline]
void sortLongEntries<let E : int>(uint n, bool whole, uint near_key, uint drop, uint slot_bits, uint k)
{
    uint r[E];
    [ForceUnroll]
    for (uint e = 0u; e < uint(E); ++e)
    {
        const uint j = uint(E) * k + e;
        r[e] = j >= n ? 0xffffffffu : whole ? (((s_entries[j] - near_key) >> drop) << slot_bits) | j : s_entries[j];
    }
    sortEntries(r, n, k);
}

// Keys are relative to the nearest one of the tile or part and may lose low bits: writeOrder ranks by the pair.
[shader("compute")]
[numthreads(kThreads, 1, 1)]
void main(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID)
{
    const uint k = blockThread(tid.x), i = groupIndex(gid);
    if (i >= status[TS_LONG_TILES] || neededPairs() > it.pair_cap)
        return;
    const uint tile = long_tiles[i];
    const uint2 range = ranges[tile];
    uint n = range.y - range.x, first_out = range.x;
    const TilePairs tile_pairs = tilePairs(tile, n);
    const bool whole = n <= kLongSortCap;
    if (k == 0u)
    {
        s_near = 0xffffffffu;
        s_far = 0u;
        s_taken = 0u;
    }
    GroupMemoryBarrierWithGroupSync();
    uint near_key = 0xffffffffu, far_key = 0u;
    for (uint e = k; e < n; e += kThreads)
    {
        const uint key = tile_pairs[e].y;
        if (whole)
            s_entries[e] = key;
        near_key = min(near_key, key);
        far_key = max(far_key, key);
    }
    InterlockedMin(s_near, near_key);
    InterlockedMax(s_far, far_key);
    GroupMemoryBarrierWithGroupSync();
    near_key = s_near;
    far_key = s_far;
    const uint slot_bits = bitWidth(n);
    uint drop = droppedBits(near_key, far_key, slot_bits);
    if (!whole)
    {
        uint part = 0u;
        while (part < i && long_tiles[i - part - 1u] == tile) ++part;
        const uint first = part * kLongSortPart, bits = 32u + bitWidth(far_key - near_key);
        Cut begin = {uint2(0u, near_key), 0u}, end = {uint2(0xffffffffu), n};
        if (first != 0u)
            begin = cutBefore(first, tile_pairs, n, near_key, bits, k);
        if (first + kLongSortPart < n)
            end = cutBefore(first + kLongSortPart, tile_pairs, n, near_key, bits, k);
        near_key = begin.pair.y;
        far_key = min(far_key, end.pair.y);
        drop = droppedBits(near_key, far_key, slot_bits);
        for (uint e = k; e < n; e += kThreads)
        {
            const uint2 pair = tile_pairs[e];
            if (!less(pair, begin.pair) && less(pair, end.pair))
            {
                uint at;
                InterlockedAdd(s_taken, 1u, at);
                s_entries[at] = (((pair.y - near_key) >> drop) << slot_bits) | e;
            }
        }
        GroupMemoryBarrierWithGroupSync();
        first_out += begin.rank;
        n = end.rank - begin.rank;
    }
    if (n <= kLongSortCap / 2u)
        sortLongEntries<int(kLongSortCap / kThreads / 2u)>(n, whole, near_key, drop, slot_bits, k);
    else
        sortLongEntries<int(kLongSortCap / kThreads)>(n, whole, near_key, drop, slot_bits, k);
    writeOrder(n, slot_bits, tile_pairs, first_out, k);
}
#endif
#endif

#ifdef TILE_SCHEDULE_SCATTER
[[vk::binding(2, 0)]] StructuredBuffer<uint2> ranges;
[[vk::binding(3, 0)]] RWStructuredBuffer<uint> plan_sums;
[[vk::binding(4, 0)]] RWStructuredBuffer<uint> tile_order;
groupshared uint s_bins[kLengthBins];
groupshared uint s_first[kLengthBins];

[shader("compute")]
[numthreads(kLengthBins, 1, 1)]
void main(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID)
{
    const uint k = tid.x, from_deepest = kLengthBins - 1u - k;
    s_bins[k] = 0u;
    const uint before_bin = groupPrefix(k, plan_sums[from_deepest]);
    const uint tile = groupIndex(gid) * kLengthBins + k;
    const bool valid = tile < tileTotal();
    const uint bin = valid ? binOf(ranges[tile].y - ranges[tile].x) : 0u;
    uint rank = 0u;
    if (valid)
        InterlockedAdd(s_bins[bin], 1u, rank);
    GroupMemoryBarrierWithGroupSync();
    const uint in_bin = s_bins[from_deepest];
    uint placed = 0u;
    if (in_bin != 0u)
        InterlockedAdd(plan_sums[kLengthBins + from_deepest], in_bin, placed);
    s_first[from_deepest] = before_bin + placed;
    GroupMemoryBarrierWithGroupSync();
    if (valid)
        tile_order[s_first[bin] + rank] = tile;
}
#endif

#ifdef COUNT_TILE_BUCKETS
[[vk::binding(2, 0)]] StructuredBuffer<uint2> ranges;
[[vk::binding(3, 0)]] StructuredBuffer<uint> plan_sums;
[[vk::binding(4, 0)]] RWStructuredBuffer<uint> bucket_offsets;
[[vk::binding(5, 0)]] RWStructuredBuffer<uint> overflow_flag;
[[vk::binding(6, 0)]] RWStructuredBuffer<uint2> tile_split_list;
[[vk::binding(7, 0)]] RWStructuredBuffer<ReadbackSlot> history;
groupshared uint s_before;

void publishPairCount(bool overflow)
{
    const ReadbackSlot count = {neededPairs(), status[TS_VISIBLE], uint(overflow)};
    history[it.pair_slot % kRing] = count;
    if (overflow)
        overflow_flag[0u] = 1u;
}

void claimTileSplits(uint tile, uint n)
{
    uint first_split;
    InterlockedAdd(status[TS_IND_PARTS], n, first_split);
    for (uint p = 0u; p < n; ++p)
        tile_split_list[first_split + p] = uint2(tile, p);
}

[shader("compute")]
[numthreads(kPlanChunk, 1, 1)]
void main(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID)
{
    const uint k = tid.x, chunk = groupIndex(gid), tile = chunk * kPlanChunk + k;
    const uint num_tiles = tileTotal();
    const uint tile_split_len = tileSplitLength(status[TS_PAIRS], it.pairs_per_tile_split);
    const uint bucket_shift = tileBucketShift(status[TS_PAIRS], it.light_pairs, it.heavy_pairs);
    const bool overflow = neededPairs() > it.pair_cap || status[TS_VISIBLE] > it.splat_cap;
    if (tile == 0u)
    {
        status[TS_SPLIT_LEN] = tile_split_len;
        status[TS_BUCKET_SHIFT] = bucket_shift;
        status[TS_OVERFLOW] = uint(overflow);
        publishPairCount(overflow);
        dispatchArgs(status, TS_IND_CLEAR, overflow ? 0u : blocksFor(status[TS_VISIBLE], kRecordThreads));
        status[TS_IND_PARTS + 1u] = 1u;
        status[TS_IND_PARTS + 2u] = 1u;
    }
    if (k == 0u)
        s_before = 0u;
    const uint count = tile < num_tiles ? ranges[tile].y - ranges[tile].x : 0u;
    GroupMemoryBarrierWithGroupSync();
    uint before = 0u;
    for (uint c = k; c < chunk; c += kPlanChunk)
        before += plan_sums[chunkAt(c) + bucket_shift - kMinBucketShift];
    if (before != 0u)
        InterlockedAdd(s_before, before);
    const uint mine = bucketsOf(count, bucket_shift);
    const uint bucket_run = groupPrefix(k, mine);
    if (tile < num_tiles)
        bucket_offsets[tile] = s_before + bucket_run;
    const uint n = tileSplitCount(count, tile_split_len);
    if (n != 0u && !overflow)
        claimTileSplits(tile, n);
}
#endif

#ifdef CLEAR_COUNTS
[[vk::binding(2, 0)]] RWStructuredBuffer<uint> tile_count;
[[vk::binding(3, 0)]] RWStructuredBuffer<uint> plan_sums;

[shader("compute")]
[numthreads(kClearThreads, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint words, stride;
    tile_count.GetDimensions(words, stride);
    if (id.x < words)
        tile_count[id.x] = 0u;
    if (id.x < kPlanBinWords)
        plan_sums[id.x] = 0u;
    if (id.x < TS_COUNTS)
        status[id.x] = 0u;
}
#endif
