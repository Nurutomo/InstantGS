#include "math.slang"
#include "radix_sort.h"

[[vk::binding(0, 0)]] ConstantBuffer<RadixPass> pass;
[[vk::binding(1, 0)]] StructuredBuffer<uint> event;
[[vk::binding(2, 0)]] RWStructuredBuffer<uint> table;
uint keyCount() { return event[kEvSurvivors]; }
uint digitOf(uint key) { return (key >> pass.shift) & (kRadixDigits - 1u); }

#ifdef HISTOGRAM
[[vk::binding(3, 0)]] StructuredBuffer<uint> keys_in;
static const uint kThreads = kRadixDigits;
groupshared uint s_hist[kRadixDigits];

[shader("compute")]
[numthreads(kThreads, 1, 1)]
void main(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID)
{
    const uint k = tid.x, block = groupIndex(gid), base = block * kRadixBlock, n = keyCount();
    s_hist[k] = 0u;
    GroupMemoryBarrierWithGroupSync();
    for (uint at = k; at < kRadixBlock && base + at < n; at += kThreads)
        InterlockedAdd(s_hist[digitOf(keys_in[base + at])], 1u);
    GroupMemoryBarrierWithGroupSync();
    table[kRadixDigits + k * blocksFor(n, kRadixBlock) + block] = s_hist[k];
}

#elif defined(RADIX_SCAN)
static const uint kThreads = 256u;

[shader("compute")]
[numthreads(kThreads, 1, 1)]
void main(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID)
{
    const uint k = tid.x, digit = gid.x, blocks = blocksFor(keyCount(), kRadixBlock);
    const uint chunk = blocksFor(blocks, kThreads), row = kRadixDigits + digit * blocks;
    const uint lo = min(k * chunk, blocks), hi = min(lo + chunk, blocks);
    uint sum = 0u, total;
    for (uint b = lo; b < hi; ++b)
        sum += table[row + b];
    uint run = groupPrefix(k, sum, total);
    for (uint b = lo; b < hi; ++b)
    {
        const uint c = table[row + b];
        table[row + b] = run;
        run += c;
    }
    if (k == 0u)
        table[digit] = total;
}

#else
#include "lanes.slang"

[[vk::binding(3, 0)]] StructuredBuffer<uint> keys_in;
[[vk::binding(4, 0)]] StructuredBuffer<uint> values_in;
[[vk::binding(5, 0)]] RWStructuredBuffer<uint> keys_out;
[[vk::binding(6, 0)]] RWStructuredBuffer<uint> values_out;

static const uint kWaves = 8u;
static const uint kThreads = kWaves * WAVE;
static const uint kKeys = kRadixBlock / kThreads;
static const uint kWaveKeys = kKeys * WAVE;
groupshared uint s_items[kRadixBlock];
groupshared uint s_wave[kWaves * kRadixDigits];
groupshared uint s_digit[kRadixDigits];
groupshared uint s_total[kRadixDigits];
groupshared uint s_total16[16], s_digit16[16];

// The rank of each key among the keys of its subgroup that share its digit; s_wave holds the counts.
void rankKeys(uint wave, uint lane, uint key[kKeys], out uint rank[kKeys])
{
    [ForceUnroll]
    for (uint r = 0u; r < kKeys; ++r)
    {
        const uint digit = digitOf(key[r]);
        Lanes peers = 0xffffffffu;
        [ForceUnroll]
        for (uint b = 0u; b < kRadixBits; ++b)
            peers &= lanesOfBit(digit, 1u << b);
        const uint slot = wave * kRadixDigits + digit, before = laneCount(peers & lanesBelow(lane));
        const uint first = s_wave[slot];
        rank[r] = first + before;
        subgroupBarrier();
        if (before == 0u)
            s_wave[slot] = first + laneCount(peers);
        subgroupBarrier();
    }
    GroupMemoryBarrierWithGroupSync();
}

// Then s_wave holds where a digit of a subgroup starts in the block; s_digit + place in the block = place in all keys.
void sumDigits(uint k, uint block, uint blocks)
{
    for (uint d = k; d < kRadixDigits; d += kThreads)
    {
        uint sum = 0u;
        [ForceUnroll]
        for (uint w = 0u; w < kWaves; ++w)
        {
            const uint c = s_wave[w * kRadixDigits + d];
            s_wave[w * kRadixDigits + d] = sum;
            sum += c;
        }
        s_total[d] = sum;
        s_digit[d] = table[d];
    }
    GroupMemoryBarrierWithGroupSync();
    for (uint d = k; d < kRadixDigits; d += kThreads)
        if ((d & 15u) == 0u)
        {
            uint sum = 0u, all = 0u;
            for (uint q = 0u; q < 16u; ++q)
            {
                const uint c = s_total[d + q], a = s_digit[d + q];
                s_total[d + q] = sum;
                s_digit[d + q] = all;
                sum += c;
                all += a;
            }
            s_total16[d >> 4] = sum;
            s_digit16[d >> 4] = all;
        }
    GroupMemoryBarrierWithGroupSync();
    for (uint d = k; d < kRadixDigits; d += kThreads)
    {
        uint local = 0u, global = 0u;
        for (uint q = 0u; q < (d >> 4); ++q)
        {
            local += s_total16[q];
            global += s_digit16[q];
        }
        local += s_total[d];
        s_digit[d] = s_digit[d] + global + table[kRadixDigits + d * blocks + block] - local;
        [ForceUnroll]
        for (uint w = 0u; w < kWaves; ++w)
            s_wave[w * kRadixDigits + d] += local;
    }
    GroupMemoryBarrierWithGroupSync();
}

void scatterKeys(uint k, uint valid, uint key[kKeys], uint rank[kKeys], out uint place[kKeys])
{
    [ForceUnroll]
    for (uint r = 0u; r < kKeys; ++r)
        s_items[rank[r]] = key[r];
    GroupMemoryBarrierWithGroupSync();
    [ForceUnroll]
    for (uint r = 0u; r < kKeys; ++r)
    {
        const uint at = r * kThreads + k;
        const uint item = s_items[at];
        place[r] = at < valid ? s_digit[digitOf(item)] + at : 0xffffffffu;
        if (at < valid)
            keys_out[place[r]] = item;
    }
    GroupMemoryBarrierWithGroupSync();
}

void scatterValues(uint k, uint value[kKeys], uint rank[kKeys], uint place[kKeys])
{
    [ForceUnroll]
    for (uint r = 0u; r < kKeys; ++r)
        s_items[rank[r]] = value[r];
    GroupMemoryBarrierWithGroupSync();
    [ForceUnroll]
    for (uint r = 0u; r < kKeys; ++r)
        if (place[r] != 0xffffffffu)
            values_out[place[r]] = s_items[r * kThreads + k];
}

[shader("compute")]
[numthreads(kThreads, 1, 1)]
void main(uint3 gid : SV_GroupID)
{
    const uint wave = WaveGetWaveIndex(), lane = WaveGetLaneIndex(), k = wave * WAVE + lane;
    const uint block = groupIndex(gid), base = block * kRadixBlock, n = keyCount();
    const uint valid = min(n - base, kRadixBlock);
    for (uint d = k; d < kWaves * kRadixDigits; d += kThreads)
        s_wave[d] = 0u;
    GroupMemoryBarrierWithGroupSync();

    uint key[kKeys], value[kKeys], rank[kKeys], place[kKeys];
    [ForceUnroll]
    for (uint r = 0u; r < kKeys; ++r)
    {
        const uint at = wave * kWaveKeys + r * WAVE + lane;
        // A lane past the last key takes the last digit, which ranks it behind all keys.
        key[r] = at < valid ? keys_in[base + at] : 0xffffffffu;
        value[r] = at < valid ? values_in[base + at] : 0u;
    }
    rankKeys(wave, lane, key, rank);
    sumDigits(k, block, blocksFor(n, kRadixBlock));
    [ForceUnroll]
    for (uint r = 0u; r < kKeys; ++r)
        rank[r] += s_wave[wave * kRadixDigits + digitOf(key[r])];
    scatterKeys(k, valid, key, rank, place);
    scatterValues(k, value, rank, place);
}
#endif
