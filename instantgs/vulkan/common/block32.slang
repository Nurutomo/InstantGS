// Vulkan does not promise which threads share a subgroup, so blockThread numbers them by subgroup and lane.
#pragma once

#ifndef WAVE
groupshared uint s_block_or[8];
#endif

uint blockThread(uint local_index)
{
#ifdef WAVE
    return WaveGetWaveIndex() * WAVE + WaveGetLaneIndex();
#else
    return local_index;
#endif
}

T fromPartner<T : __BuiltinArithmeticType>(T x, uint bit)
{
    return spirv_asm { OpCapability GroupNonUniformShuffle; result:$$T = OpGroupNonUniformShuffleXor Subgroup $x $bit };
}

uint blockBits(uint thread, bool value)
{
#ifdef WAVE
    return WaveActiveBallot(value)[(thread & (WAVE - 1u)) >> 5];
#else
    if ((thread & 31u) == 0u)
        s_block_or[thread >> 5] = 0u;
    GroupMemoryBarrierWithGroupSync();
    if (value)
        InterlockedOr(s_block_or[thread >> 5], 1u << (thread & 31u));
    GroupMemoryBarrierWithGroupSync();
    const uint word = s_block_or[thread >> 5];
    GroupMemoryBarrierWithGroupSync();
    return word;
#endif
}

#ifdef BLOCK_WORKGROUP
static const uint kBlockThreads = kExponentBlockGaussians;
#ifndef BLOCK_SLOTS
#define BLOCK_SLOTS 28
#endif
groupshared uint block_slots[3][BLOCK_SLOTS];
static uint block_round = 0u;
static uint block_lane;

uint blockStart(uint local_index)
{
    block_lane = local_index;
    if (local_index < uint(BLOCK_SLOTS))
    {
        block_slots[0][local_index] = 0u;
        block_slots[1][local_index] = 0u;
    }
    GroupMemoryBarrierWithGroupSync();
    return 0u;
}
uint blockLane() { return block_lane; }

void blockMax<let N : int>(inout uint value[N])
{
    const uint slot = block_round % 3u, clear_slot = (block_round + 2u) % 3u;
    [ForceUnroll]
    for (int k = 0; k < N; ++k)
        if (value[k] != 0u)
            InterlockedMax(block_slots[slot][k], value[k]);
    GroupMemoryBarrierWithGroupSync();
    [ForceUnroll]
    for (int k = 0; k < N; ++k)
        value[k] = block_slots[slot][k];
    if (block_lane < uint(BLOCK_SLOTS))
        block_slots[clear_slot][block_lane] = 0u;
    block_round += 1u;
}

groupshared uint block_bytes[kBlockThreads];

uint blockBytes(uint byte)
{
    block_bytes[block_lane] = byte;
    GroupMemoryBarrierWithGroupSync();
    const uint first = 4u * (block_lane & 7u);
    return block_bytes[first] | (block_bytes[first + 1u] << 8) | (block_bytes[first + 2u] << 16)
        | (block_bytes[first + 3u] << 24);
}
#else
static const uint kBlockThreads = kRecordThreads;
uint blockStart(uint local_index) { return WaveGetWaveIndex(); }
uint blockLane() { return WaveGetLaneIndex(); }
void blockMax<let N : int>(inout uint value[N])
{
    [ForceUnroll]
    for (int k = 0; k < N; ++k)
        value[k] = WaveActiveMax(value[k]);
}
uint blockBytes(uint byte)
{
    const uint first = 4u * (blockLane() & 7u);
    return WaveReadLaneAt(byte, first) | (WaveReadLaneAt(byte, first + 1u) << 8)
        | (WaveReadLaneAt(byte, first + 2u) << 16) | (WaveReadLaneAt(byte, first + 3u) << 24);
}
#endif
