#pragma once
#include "rasterizer/kernels.h"
#include "rasterizer/projection.cuh"

using TileMask = uint64_t;
__device__ __forceinline__ void addTiles(TileMask& mask, const int2 tiles, const int base)
{
	mask |= (~uint64_t(0) >> (64 - (tiles.y - tiles.x))) << (base + tiles.x);
}

__device__ __forceinline__ bool isEmpty(const TileMask mask) { return mask == 0u; }

#include "rasterizer/tile_walk.h"

__device__ __forceinline__ void storePair(const TileRooms& rooms, const uint32_t tile, const uint32_t n,
	const uint2 pair)
{
	if (n < rooms.tile_cap)
		rooms.pairs[tile * rooms.tile_cap + n] = uint64_t(pair.y) << 32 | pair.x;
	else
	{
		const uint32_t at = atomicAdd(rooms.counts + kSpilledPairs, 1u);
		if (at < rooms.pair_cap / kPairsPerSpilled)
			rooms.spill[at] = make_uint4(tile, n, pair.x, pair.y);
	}
}
