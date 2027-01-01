#pragma once
#include "contract.slang"
#include "rasterizer.h"
#include "block32.slang"
#include "gaussian.slang"
#include "rasterizer/projection.h"

uint halfRoundedUp(float x)
{
    const uint h = opaque(packHalf2(x, 0.0f));
    return unpackHalf2(h).x < x ? h + 1u : h;
}

void storeBlockBounds<Positions : IArray<float4>, Scales : IArray<float>>(RWStructuredBuffer<BlockBounds> block_bounds,
    uint idx, Positions pos_opacity, Scales scales)
{
    const bool live = idx < it.P;
    const float3 p = live ? pos_opacity[idx].xyz : float3(0.0f), s = live ? loadScale(scales, idx) : float3(0.0f);
    const float value[7] = { p.x, p.y, p.z, -p.x, -p.y, -p.z, fmax(s.x, fmax(s.y, s.z)) };
    uint word[7];
    [ForceUnroll]
    for (int k = 0; k < 7; ++k)
        word[k] = live ? orderedBits(value[k]) : 0u;
    blockMax<7>(word);
    float largest[7];
    [ForceUnroll]
    for (int k = 0; k < 7; ++k)
        largest[k] = orderedFloat(word[k]);
    if (blockLane() != 0u)
        return;
    const float3 hi = float3(largest[0], largest[1], largest[2]), lo = -float3(largest[3], largest[4], largest[5]);
    const BoundingSphere sphere = boundingSphere(lo, hi);
    block_bounds[idx / kExponentBlockGaussians] = { sphere.centre, halfRoundedUp(sphere.radius)
        | (halfRoundedUp(kBoundsMargin * expApprox(largest[6])) << 16) };
}

TileGrid tileGrid()
{
    return { { it.grid_x, it.horizontal_blocks_reciprocal }, { it.grid_x * it.grid_y, it.tiles_per_image_reciprocal } };
}
float2 lastPixelCentre() { return float2(it.last_x, it.last_y); }
TileCamera tileCamera(uint tile_id) { return tileCamera(tile_id, tileGrid(), true); }
