#pragma once
#include "kernels.h"
#include "projection.slang"

typealias TileMask = uint2;
uint2 lowBits(uint n)
{
    const uint bits = (1u << (n & 31u)) - 1u;
    return n < 32u ? uint2(bits, 0u) : uint2(0xffffffffu, n < 64u ? bits : 0xffffffffu);
}
void addTiles(inout TileMask mask, int2 tiles, int base)
{
    mask |= lowBits(uint(base + tiles.y)) ^ lowBits(uint(base + tiles.x));
}

bool isEmpty(TileMask mask) { return (mask.x | mask.y) == 0u; }

#include "rasterizer/tile_walk.h"

void storePair(RWStructuredBuffer<uint2> pairs, RWStructuredBuffer<uint4> spill, RWStructuredBuffer<uint> status,
    uint tile, uint n, uint2 pair)
{
    if (n < it.tile_cap)
        pairs[tile * it.tile_cap + n] = pair;
    else
    {
        uint at;
        InterlockedAdd(status[TS_SPILLED], 1u, at);
        if (at < it.pair_cap / uint(kPairsPerSpilled))
            spill[at] = uint4(tile, n, pair);
    }
}
