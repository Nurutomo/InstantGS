#include "tile_walk.slang"
#include "layout.slang"

#ifdef TRAIN
static const bool kTraining = true;
#else
static const bool kTraining = false;
#endif

#ifdef BLOCK_BOUNDS
[[vk::binding(1, 0)]] StructuredBuffer<float4> pos_opacity;
[[vk::binding(2, 0)]] StructuredBuffer<float> scaling;
[[vk::binding(3, 0)]] RWStructuredBuffer<BlockBounds> block_bounds;

[shader("compute")]
[numthreads(kBlockThreads, 1, 1)]
void main(uint3 gid : SV_GroupID, uint local_index : SV_GroupIndex)
{
    const uint block = groupIndex(gid) * (kBlockThreads / kExponentBlockGaussians) + blockStart(local_index);
    if (block * kExponentBlockGaussians < it.P)
        storeBlockBounds(block_bounds, block * kExponentBlockGaussians + blockLane(), pos_opacity, scaling);
}
#endif

#ifdef PREPROCESS
#include "lanes.slang"
typealias ShRestSource = EvictFirst<uint>;
#include "rasterizer/sh_color.h"

[[vk::binding(1, 0)]] StructuredBuffer<float4> pos_opacity;
[[vk::binding(2, 0)]] StructuredBuffer<uint> sh_rest;
[[vk::binding(3, 0)]] RWStructuredBuffer<Mean2DConicOpacity> means2D_conic_opacity;
[[vk::binding(4, 0)]] RWStructuredBuffer<RGBOpacity> rgb_opacity;
[[vk::binding(5, 0)]] RWStructuredBuffer<uint> tile_count;
[[vk::binding(6, 0)]] RWStructuredBuffer<uint2> pairs;
[[vk::binding(7, 0)]] RWStructuredBuffer<uint4> large_splat_list;
[[vk::binding(8, 0)]] RWStructuredBuffer<uint> status;
[[vk::binding(9, 0)]] StructuredBuffer<float> scaling;
[[vk::binding(10, 0)]] StructuredBuffer<float4> rotation;
[[vk::binding(11, 0)]] StructuredBuffer<BlockBounds> block_bounds;
[[vk::binding(14, 0)]] RWStructuredBuffer<uint4> spill;
[[vk::binding(15, 0)]] StructuredBuffer<float> dc;
#ifdef TRAIN
[[vk::binding(12, 0)]] RWStructuredBuffer<uint2> visibility_slots;
[[vk::binding(13, 0)]] RWStructuredBuffer<uint> clamped_bits;
#endif

bool blockOffTileGrid(uint block)
{
    const View v = it.cams[g_view];
    const float2 radius_scale = unpackHalf2(block_bounds[block].radius_scale);
    return blockOffTileGrid(block_bounds[block].centre, radius_scale.x, radius_scale.y, v.view,
        v.limits_x, v.limits_y, it.off_grid.tmax_rotation);
}

// The lanes, of those with a pair, whose pair lies in the same tile.
Lanes lanesOfTile(bool dealt, uint tile)
{
    Lanes same = lanesOf(WaveActiveBallot(dealt));
    const uint differ = WaveActiveBitOr(dealt ? tile ^ WaveReadLaneAt(tile, 0u) : 0u);
    for (uint bit = 1u; bit <= differ; bit <<= 2)
        same &= lanesOfBit(tile, bit) & lanesOfBit(tile, bit << 1);
    return same;
}

groupshared uint4 s_walk[kPreprocessThreads];
groupshared uint4 s_pair[kPreprocessThreads];
static const uint kRounds = 2u;

// A warp's pairs are dealt anew, one a lane and round; a lane's splat is the last that starts at or before its pair.
void emitPackedPairsWarp(TileWalk w, uint2 own, uint warp_first)
{
    const uint lane = WaveGetLaneIndex();
    const uint count = countbits(w.mask.x) + countbits(w.mask.y);
    const Lanes busy = lanesOf(WaveActiveBallot(count != 0u));
    if (all(busy == 0u))
        return;
    const uint before = WavePrefixSum(count), total = WaveReadLaneAt(before + count, WAVE - 1u);
    if (count != 0u)
    {
        const uint at = warp_first + laneCount(busy & lanesBelow(lane));
        s_walk[at] = uint4(w.first, w.mask, w.extent);
        s_pair[at] = uint4(own, before, 0u);
    }
    subgroupBarrier();
    for (uint begin = 0u; begin < total; begin += WAVE * kRounds)
    {
        uint tiles[kRounds], slots[kRounds];
        Lanes sames[kRounds];
        uint2 values[kRounds];
        [ForceUnroll]
        for (uint r = 0u; r < kRounds; ++r)
        {
            const uint round = begin + WAVE * r, pair = round + lane;
            const Lanes starts =
                WaveActiveBitOr(count != 0u && before - round < WAVE ? laneSet(before - round) : Lanes(0u));
            const uint started = laneCount(lanesOf(WaveActiveBallot(count != 0u && before < round)));
            tiles[r] = 0u;
            if (pair < total)
            {
                const uint at = warp_first + started + laneCount(starts & (lanesBelow(lane) | laneSet(lane))) - 1u;
                const uint4 walk = s_walk[at], from = s_pair[at];
                tiles[r] = walk.x + tileOfBit(nthBit(walk.yz, pair - from.z), walk.w, it.grid_x);
                values[r] = from.xy;
            }
            sames[r] = lanesOfTile(pair < total, tiles[r]);
            slots[r] = 0u;
            if (pair < total && lane == firstLane(sames[r]))
                InterlockedAdd(tile_count[tiles[r]], laneCount(sames[r]), slots[r]);
        }
        [ForceUnroll]
        for (uint r = 0u; r < kRounds; ++r)
        {
            const uint first = WaveReadLaneAt(slots[r], firstLane(sames[r]));
            if (begin + WAVE * r + lane < total)
                storePair(pairs, spill, status, tiles[r], first + laneCount(sames[r] & lanesBelow(lane)), values[r]);
        }
    }
}

void queueLargeSplat(TileWalk w, uint2 pair)
{
    uint first;
    InterlockedAdd(status[TS_LARGE], w.large_parts, first);
    for (uint part = 0u; part < w.large_parts && first + part < it.large_cap; ++part)
        large_splat_list[first + part] = uint4(pair, (part << 16) | w.large_parts, g_view * it.grid_x * it.grid_y);
}

struct ProjectedSplat
{
    Mean2DConicOpacity mean2D_conic_opacity;
    float3 position;
};

bool preprocessGaussian(uint idx, out ProjectedSplat o, out TileWalk walk)
{
    o = {};
    walk = {};
    if (idx >= it.P || it.views <= uint(kBlockBoundsViews) && blockOffTileGrid(idx >> 5))
        return false;
    const float4 p0 = evictFirst(pos_opacity)[idx];
    float3 p_view = float3(0.0f);
    if (!inFrontOfNearPlane(p0.xyz, it.cams[g_view].view, p_view))
        return false;

    const float inv_z = rcpApprox(p_view.z);
    const ViewIntrinsics intrinsics = it.cams[g_view].intrinsics;
    const float2 point_image = projectToPixel(p_view, inv_z, intrinsics, imageCentre());
    const float3 scale = activateScale(loadScale(evictFirst(scaling), idx));
    bool centre_off = false;
    if (offTileGridForAnyRotation(p_view, inv_z, point_image, scale, it.cams[g_view].view, intrinsics,
            it.off_grid, centre_off))
        return false;

    const float4 cov = computeCov2D(p_view, inv_z, intrinsics, scale, activateRotation(evictFirst(rotation)[idx]),
        it.cams[g_view].view);
    const float det = determinant(cov);
    if (!(det > kMinSplatVariance * fmax(cov.x, cov.z) && det < kMaxSplatVariance * fmin(cov.x, cov.z)))
        return false;
    if (centre_off && offTileGridForCovariance(point_image, cov, det, it.off_grid))
        return false;
    const float det_inv = rcpApprox(det);

    const float opacity_raw = p0.w, unfiltered_determinant = cov.w;
    const float opacity = sigmoidApprox(opacity_raw) * sqrtApprox(unfiltered_determinant * det_inv);
    o.position = p0.xyz;
    o.mean2D_conic_opacity = packConicOpacity(point_image, conicCholesky(cov, det_inv), opacity);
    const TileWalkGeometry g = prepareTileWalk(o.mean2D_conic_opacity, gridMax(), it.compact_box_mult,
        lastPixelCentre());
    if (!g.valid)
        return false;
    return walkTiles(g, point_image, p_view.z, int(it.depth_bits), it.depth_scale,
        g_view * it.grid_x * it.grid_y, it.grid_x, kTraining, walk);
}

groupshared uint s_visible[kPreprocessThreads / 32], s_first;

[shader("compute")]
[numthreads(kPreprocessThreads, 1, 1)]
void main(uint3 gid : SV_GroupID, uint local_index : SV_GroupIndex)
{
    setHalfModes();
#ifdef TRAIN
    const uint part = divide(groupIndex(gid), { it.views, it.views_reciprocal }, g_view);
#else
    const uint part = groupIndex(gid);
#endif
    if (part >= blocksFor(it.P, kPreprocessThreads))
        return;
    const uint thread = blockThread(local_index), lane = thread & 31u, warp = thread >> 5;
    const uint idx = part * kPreprocessThreads + thread;
    ProjectedSplat o;
    TileWalk walk;
    const bool visible = preprocessGaussian(idx, o, walk);
    const uint visible_word = blockBits(thread, visible);
    // The slots of a block follow each other, so that neighbors in space share cache lines in the backward.
    if (lane == 0u)
        s_visible[warp] = countbits(visible_word);
    GroupMemoryBarrierWithGroupSync();
    uint before = 0u, in_block = 0u;
    [ForceUnroll]
    for (uint w = 0u; w < kPreprocessThreads / 32u; ++w)
    {
        before += w < warp ? s_visible[w] : 0u;
        in_block += s_visible[w];
    }
    if (thread == 0u)
    {
        uint base = 0u;
        if (in_block != 0u)
            InterlockedAdd(status[TS_VISIBLE], in_block, base);
        s_first = base;
#ifdef TRAIN
        if (it.adam.entropy_weight != 0.0f && in_block != 0u)
            InterlockedAdd(status[TS_VIEW_VISIBLE + g_view], in_block);
#endif
    }
    // The color is computed while the atomic is on its way.
    uint clamp_bits = 0u;
    RGBOpacity color = {};
    if (!isEmpty(walk.mask) || walk.large_parts != 0u)
    {
        let base = evictFirst(dc);
        const float3 result = computeColorFromSH({ base[3u * idx], base[3u * idx + 1u], base[3u * idx + 2u] },
            evictFirst(sh_rest), idx, int(it.sh_degree), o.position, cameraCentre(), clamp_bits);
        color = { packHalf2(result.x, result.y),
            packHalf2(result.z, opacityExponent(splatOpacity(o.mean2D_conic_opacity))) };
    }
    GroupMemoryBarrierWithGroupSync();
    const uint first = s_first + before, splat = first + countbits(visible_word & ((1u << lane) - 1u));
    const uint camera_words = visibilityWords(it.P), block = g_view * camera_words + (idx >> 5);
#ifdef TRAIN
    if (lane == 0u && idx < it.P)
        visibility_slots[block] = uint2(visible_word, first);
    if (WaveActiveAllTrue(visible_word == 0u))
        return;
    // A wave of 64 lanes holds two blocks, of which the second may lie past the last Gaussian.
    [ForceUnroll]
    for (uint c = 0u; c < 3u; ++c)
    {
        const uint clamped = blockBits(thread, bool((clamp_bits >> c) & 1u));
        if (lane == 0u && visible_word != 0u)
            clamped_bits[c * it.views * camera_words + block] = clamped;
    }
#endif
    if (visible && splat < it.splat_cap)
    {
        means2D_conic_opacity[splat] = o.mean2D_conic_opacity;
        rgb_opacity[splat] = color;
    }
    else
        walk = {};  // A splat without a slot has no pairs: the draw is repeated.
    const uint2 pair = { (block << splatBits()) | splat,
        (walk.depth_key << (32u - it.depth_bits)) | (block >> (32u - splatBits())) };
    if (walk.large_parts != 0u)
        queueLargeSplat(walk, pair);
    emitPackedPairsWarp(walk, pair, thread & ~(WAVE - 1u));
}
#endif

#ifdef WALK_LARGE_SPLATS
[[vk::binding(1, 0)]] StructuredBuffer<uint4> large_splat_list;
[[vk::binding(2, 0)]] StructuredBuffer<Mean2DConicOpacity> means2D_conic_opacity;
[[vk::binding(3, 0)]] RWStructuredBuffer<uint> tile_count;
[[vk::binding(4, 0)]] RWStructuredBuffer<uint2> pairs;
[[vk::binding(5, 0)]] RWStructuredBuffer<uint> status;
[[vk::binding(6, 0)]] RWStructuredBuffer<uint4> spill;

[shader("compute")]
[numthreads(kLargeSplatThreads, 1, 1)]
void main(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID)
{
    setHalfModes();
    const uint count = min(status[TS_LARGE], it.large_cap);
    for (uint i = gid.x; i < count; i += groupCount().x)
    {
        const uint4 item = large_splat_list[i];
        const Mean2DConicOpacity mean2D_conic_opacity = means2D_conic_opacity[splatOf(item.x)];
        const TileWalkGeometry g = prepareTileWalk(mean2D_conic_opacity, gridMax(), it.compact_box_mult,
            lastPixelCentre());
        // Only splats of more than kLargeSplatTiles tiles are listed, so the range is never empty.
        const uint slices = uint(g.cut_hi.x - g.cut_lo.x);
        const uint threads = (item.z & 0xffffu) * kLargeSplatThreads, k = (item.z >> 16) * kLargeSplatThreads + tid.x;
        const uint parts = max(1u, threads / slices), part = k / slices;
        if (part >= parts)
            continue;
        for (uint s = k % slices; s < slices; s += threads)
        {
            const int u = g.cut_lo.x + int(s);
            const int2 span = sliceSpan(g, mean2D_conic_opacity.xy, g.cut_lo, g.cut_hi, u);
            for (int v = span.x + int(part); v < span.y; v += int(parts))
            {
                const uint tile = item.w + walkTileId(g.along_y, u, v, it.grid_x);
                uint n;
                InterlockedAdd(tile_count[tile], 1u, n);
                storePair(pairs, spill, status, tile, n, item.xy);
            }
        }
    }
}
#endif

#if defined(RENDER) || defined(RENDER_SPLIT)
#if defined(TRAIN) || defined(RENDER_SPLIT)
[[vk::binding(1, 0)]] RWStructuredBuffer<uint> status;
#else
[[vk::binding(1, 0)]] StructuredBuffer<uint> status;
#endif
[[vk::binding(2, 0)]] StructuredBuffer<uint2> ranges;
[[vk::binding(5, 0)]] StructuredBuffer<uint> point_list;
[[vk::binding(6, 0)]] StructuredBuffer<uint4> means2D_conic_opacity;
[[vk::binding(7, 0)]] StructuredBuffer<uint2> rgb_opacity;
#ifdef TRAIN
[[vk::binding(8, 0)]] RWStructuredBuffer<half> image;
[[vk::binding(9, 0)]] RWStructuredBuffer<uint> n_contrib;
[[vk::binding(10, 0)]] StructuredBuffer<uint> bucket_offsets;
[[vk::binding(11, 0)]] RWStructuredBuffer<uint2> sampled_T_ar;
[[vk::binding(12, 0)]] RWStructuredBuffer<uint2> live_buckets;
#elif defined(FP16)
typealias OutValue = half;
#else
typealias OutValue = uint8_t;
#endif

static const uint kEntries = uint(BLOCK_SIZE) / 2u;
groupshared uint4 s_rows[BLOCK_Y * kEntries / 2u];
groupshared uint2 s_slope[kEntries / 2u];
groupshared uint4 s_rgb[kEntries];

uint colorPlanePixels() { return it.W * (kTraining ? 2u * pixel2Rows(it.H) : it.H); }

TilePixel tilePixel(uint tile_id, uint2 t)
{
    return tilePixel(tileCamera(tile_id, tileGrid(), kTraining), t, it.W, it.H, colorPlanePixels(), kTraining);
}

// Precise: blendAlpha rounds the weight too, and the T of a part must be the one that it blends to.
half stepTransmittance(half T, half alpha)
{
    precise const half weight = T * alpha;
    return T - weight;
}

bool belowMinAlpha(half power) { return power < half(kMinAlphaLog2); }

[ForceInline]
void blendAlpha(inout PixelBlend px, bool skip, half alpha, uint rg, uint blue_and_neg_one, inout uint last,
    uint contributor)
{
    // One select of a word: a select of two halves compiles to more instructions.
    const half2 weight = bitsHalf2(select(skip, 0u, half2Bits(half2(px.T() * alpha))));
    px.C_rg = half2Bits(fma(bitsHalf2(rg), weight, bitsHalf2(px.C_rg)));
    px.C_bT = half2Bits(fma(bitsHalf2(blue_and_neg_one), weight, bitsHalf2(px.C_bT)));
    last = select(skip, last, contributor);
}

#ifdef TRAIN
void storeBucketState(uint slot, uint local_pixel_id, half T, float3 color)
{
    sampled_T_ar[slot * uint(BLOCK_SIZE) + bucketStateIndex(local_pixel_id)] = packBucketState(halfBits(T), color);
}
#endif

void storeRows(uint j, TileCholeskyTerms q[2])
{
    [unroll]
    for (uint r = 0u; r < uint(BLOCK_Y); ++r)
    {
        const uint2 row = rowCoefficients(q[0], q[1], float(int(r) - BLOCK_Y / 2));
        s_rows[r * (kEntries / 2u) + (j >> 1)][2u * (j & 1u)] = row.x;
        s_rows[r * (kEntries / 2u) + (j >> 1)][2u * (j & 1u) + 1u] = row.y;
    }
    s_slope[j >> 1][j & 1u] = packHalf2(q[0].factor.s, q[1].factor.s);
}

static const uint kNegOne = 0xbc000000u;
void fetchRound(uint j, uint begin, uint chunk, float2 tile_centre, bool color)
{
    if (2u * j < chunk)
    {
        const bool pad = 2u * j + 1u >= chunk;
        TileCholeskyTerms q[2];
        RGBOpacity appearance[2];
        [ForceUnroll]
        for (uint i = 0u; i < 2u; ++i)
        {
            const uint id = point_list[begin + 2u * j + (pad ? 0u : i)];
            const Mean2DConicOpacity splat = bit_cast<Mean2DConicOpacity>(means2D_conic_opacity[id]);
            appearance[i] = bit_cast<RGBOpacity>(rgb_opacity[id]);
            q[i] = tileCholeskyTerms(splat.xy, unpackCholesky(splat), tile_centre, unpackHalf2(appearance[i].bo).y);
        }
        if (pad)
        {
            q[1] = { { 0.0f, 0.0f, 0.0f }, 0.0f, 0.0f, asfloat(0xff800000u) };
            appearance[1] = { 0u, 0u };
        }
        storeRows(j, q);
        if (color)
            s_rgb[j] = uint4(appearance[0].rg, appearance[1].rg, (appearance[0].bo & 0xffffu) | kNegOne,
                (appearance[1].bo & 0xffffu) | kNegOne);
    }
    GroupMemoryBarrierWithGroupSync();
}

bool stopped(half T, half stop_T) { return !(T > stop_T); }

[ForceInline]
void blendSplat2(inout PixelBlend px, Splat2Alpha a, uint4 rgb, bool stop, inout uint last, uint member)
{
    blendAlpha(px, belowMinAlpha(a.power.x) || stop, a.alpha.x, rgb.x, rgb.z, last, member + 1u);
    blendAlpha(px, belowMinAlpha(a.power.y) || stop, a.alpha.y, rgb.y, rgb.w, last, member + 2u);
}

struct Splat4Alpha { Splat2Alpha alpha[2]; };
[ForceInline]
Splat4Alpha splat4Alpha(uint j_begin, uint i, uint row, half lx)
{
    const uint4 rows = s_rows[((row + j_begin) >> 1) + i];
    const uint2 slopes = s_slope[(j_begin >> 1) + i];
    return { { splat2Alpha(rows.xy, slopes.x, lx), splat2Alpha(rows.zw, slopes.y, lx) } };
}

[ForceInline]
bool blendChunk<let NO_TILE_SPLIT : bool>(inout PixelBlend px, uint j_begin, uint j_end, uint row, half lx,
    uint member, half stop_T)
{
    if (j_begin + kBlendChunkSize / 2u <= j_end)
    {
        uint last = 0u;
        [ForceUnroll]
        for (uint i = 0u; i < 4u; ++i)
        {
            const uint earlier = last;
            const Splat4Alpha s = splat4Alpha(j_begin, i, row, lx);
            const bool stop = (!NO_TILE_SPLIT || i != 0u) && stopped(px.T(), stop_T);
            blendSplat2(px, s.alpha[0], s_rgb[j_begin + 2u * i], stop, last, 4u * i);
            blendSplat2(px, s.alpha[1], s_rgb[j_begin + 2u * i + 1u], NO_TILE_SPLIT ? stop : stopped(px.T(), stop_T),
                last, 4u * i + 2u);
            if (NO_TILE_SPLIT)
                last = stop ? earlier : 4u * i + 4u;
        }
        px.last_contributor = last != 0u ? member + last : px.last_contributor;
    }
    else
        for (uint j = j_begin; j < j_end; j += 2u)
        {
            if (stopped(px.T(), stop_T))
                break;
            const Splat4Alpha s = splat4Alpha(j, 0u, row, lx);
            const uint at = member + 2u * (j - j_begin);
            blendSplat2(px, s.alpha[0], s_rgb[j], false, px.last_contributor, at);
            blendSplat2(px, s.alpha[1], s_rgb[min(j + 1u, j_end - 1u)],
                j + 1u >= j_end || stopped(px.T(), stop_T), px.last_contributor, at + 2u);
        }
    // A stop on the last pair is left to the next part, whose threshold is rounded anew and may let one more pair in.
    return stopped(px.T(), stop_T)
        && (NO_TILE_SPLIT || px.last_contributor != member + min(2u * (j_end - j_begin), uint(kBlendChunkSize)));
}

groupshared Atomic<uint> s_live_round;
void beginWalk(uint local_pixel_id)
{
    if (local_pixel_id == 0u)
        s_live_round.store(0u);
}
bool allDone(bool done, uint round)
{
    if (!done)
        s_live_round.store(round);
    GroupMemoryBarrierWithGroupSync();
    return s_live_round.load() != round;
}

[ForceInline]
void renderWalk<let SCALED : bool>(uint local_pixel_id, uint begin, uint count, uint contributor, TilePixel pixel,
    inout bool done, inout PixelBlend px, inout uint bucket_slot, float T_start)
{
    const half stop_T = stopThreshold(T_start);
    const uint exit_mask = kTraining ? (1u << status[TS_BUCKET_SHIFT]) - 1u : uint(kColorFlushMask);
    beginWalk(local_pixel_id);
    for (uint first = 0u; first < count; first += uint(BLOCK_SIZE))
    {
        if (first != 0u && allDone(done, first))
            break;
        const uint chunk = min(uint(BLOCK_SIZE), count - first);
        fetchRound(local_pixel_id, begin + first, chunk, pixel.tile_centre, true);
        const uint limit = (chunk + 1u) >> 1;
        for (uint j_begin = 0u; !done && j_begin < limit; j_begin += kBlendChunkSize / 2u)
        {
            const uint depth = first + 2u * j_begin;
            if (depth != 0u && (depth & exit_mask) == 0u)
            {
                const float3 exit = blendedColor(px, T_start);
                if ((depth & kColorFlushMask) == 0u)
                    flushColor(px, exit);
#ifdef TRAIN
                storeBucketState(bucket_slot++, local_pixel_id, SCALED ? half(T_start * float(px.T())) : px.T(), exit);
#endif
            }
            done = blendChunk<!SCALED>(px, j_begin, limit, pixel.row, pixel.lx, contributor + depth, stop_T);
        }
    }
}

#ifdef RENDER_SPLIT
// No uint2: a read of y alone would read x, where other groups publish.
struct TileSplitPart { Atomic<uint> x; uint y; };
[[vk::binding(13, 0)]] globallycoherent RWStructuredBuffer<TileSplitPart> tile_split_list;
[[vk::binding(14, 0)]] globallycoherent RWStructuredBuffer<half> tile_split_local_T;
[[vk::binding(15, 0)]] globallycoherent RWStructuredBuffer<uint2> tile_split_exit;
[[vk::binding(16, 0)]] globallycoherent RWStructuredBuffer<uint> tile_split_last;

[ForceInline]
void passSplat2(inout half T, Splat2Alpha a, bool stop)
{
    T = stepTransmittance(T, select(belowMinAlpha(a.power.x) || stop, 0.0h, a.alpha.x));
    T = stepTransmittance(T, select(belowMinAlpha(a.power.y) || stop, 0.0h, a.alpha.y));
}

half localExitTransmittance(uint local_pixel_id, uint begin, uint count, TilePixel pixel, bool done)
{
    half T = half(kHalfColorScale);
    const half stop_T = stopThreshold(1.0f);
    beginWalk(local_pixel_id);
    for (uint first = 0u; first < count; first += uint(BLOCK_SIZE))
    {
        if (first != 0u && allDone(done, first))
            break;
        const uint chunk = min(uint(BLOCK_SIZE), count - first);
        fetchRound(local_pixel_id, begin + first, chunk, pixel.tile_centre, false);
        const uint limit = (chunk + 1u) >> 1;
        for (uint j = 0u; !done && j < limit; j += 2u)
        {
            const Splat4Alpha splats = splat4Alpha(j, 0u, pixel.row, pixel.lx);
            passSplat2(T, splats.alpha[0], false);
            passSplat2(T, splats.alpha[1], j + 1u >= limit || stopped(T, stop_T));
            done = stopped(T, stop_T);
        }
    }
    return T;
}

[[vk::binding(3, 0)]] RWStructuredBuffer<uint> draw_fault;
// Bounded: Vulkan does not promise that a started workgroup runs on while others wait for it.
static const uint kMostPolls = 1u << 20;
groupshared uint s_work;
void publishTileSplit(uint local_pixel_id, uint part, uint ready)
{
    AllMemoryBarrierWithGroupSync();
    if (local_pixel_id == 0u)
        tile_split_list[part].x.or(ready);
}
void waitTileSplits(uint local_pixel_id, uint first_tile_split, uint n, uint ready)
{
    if (local_pixel_id == 0u)
        for (uint q = 0u; q < n; ++q)
            for (uint polls = 0u;; ++polls)
            {
                // Not load(): the memory model lets a plain read return an older value, without a limit in time.
                if ((tile_split_list[first_tile_split + q].x.or(0u) & ready) != 0u)
                    break;
                if (polls % 1024u == 1023u)
                {
                    uint fault;
                    InterlockedOr(status[TS_FAULT], polls + 1u >= kMostPolls ? FAULT_WAIT : 0u, fault);
                    if ((fault & FAULT_WAIT) != 0u)
                    {
                        InterlockedOr(draw_fault[0u], 1u);
                        break;
                    }
                }
            }
    AllMemoryBarrierWithGroupSync();
}
#endif

#ifdef TRAIN
groupshared uint s_last;

void writeBucketTiles(uint local_pixel_id, uint tile_id)
{
    if (!WaveActiveAnyTrue(local_pixel_id == 0u))
        return;
    const uint bucket_shift = status[TS_BUCKET_SHIFT], length = 1u << bucket_shift;
    const uint full = s_last >> bucket_shift, rest = s_last & (length - 1u);
    const uint view = tileCamera(tile_id).cam;
    uint base = 0u;
    if (WaveIsFirstLane())
    {
        if (full != 0u)
            InterlockedAdd(status[TS_BUCKET_LISTS + view], full, base);
        if (rest != 0u)
        {
            const uint bin = (rest * kPartialBins) >> bucket_shift;
            uint at;
            InterlockedAdd(status[TS_BUCKET_LISTS + kBucketLists - 1u - bin], 1u, at);
            live_buckets[it.bucket_cap + bin * tileTotal() + at] = uint2(tile_id, full | (rest << 16));
        }
    }
    base = WaveReadLaneFirst(base) + bucket_offsets[view * tileGrid().tiles_per_image.d];
    const uint lanes = WaveActiveCountBits(true);
    for (uint b = WavePrefixCountBits(true); b < full; b += lanes)
        live_buckets[base + b] = uint2(tile_id, b | (length << 16));
}

void beginTile(uint local_pixel_id)
{
    if (local_pixel_id == 0u)
        s_last = 0u;
}
#endif

void storePixel(uint color_pix_id, float3 total, float T)
{
#ifdef TRAIN
    const half3 color = half3(total * kHalfColorInvScale + T * background());
#else
    const float3 color = roundHalf(total * kHalfColorInvScale + T * background());
    Ptr<OutValue> out_color = bit_cast<Ptr<OutValue>>(uint2(it.cams[0].gt_lo, it.cams[0].gt_hi));
#endif
    [ForceUnroll]
    for (uint ch = 0u; ch < 3u; ++ch)
    {
        const uint at = ch * colorPlanePixels() + color_pix_id;
#if defined(TRAIN)
        image[at] = color[ch];
#elif defined(FP16)
        out_color[at] = half(color[ch]);
#else
        const float x = fmin(fmax(color[ch], 0.0f), 1.0f);
        out_color[at] = uint8_t(uint(fma(x, float(kImageByteMax), kImageRoundingOffset)));
#endif
    }
}

void storeTile(uint local_pixel_id, uint tile_id, TilePixel pixel, uint last, float3 color, half T)
{
    if (pixel.inside)
    {
#ifdef TRAIN
        const uint contributor = packContributor(last, T);
        n_contrib[pixel.state] = contributor;
        InterlockedMax(s_last, contributor & kContributorMask);
#endif
        storePixel(pixel.color, color, float(T) * kHalfColorInvScale);
    }
#ifdef TRAIN
    GroupMemoryBarrierWithGroupSync();
    writeBucketTiles(local_pixel_id, tile_id);
#endif
}

#ifdef RENDER_SPLIT
void addEarlierTileSplit(inout TileSplitSums sums, uint part_pixel)
{
    const BucketState exit = unpackBucketState(tile_split_exit[part_pixel]);
    addTileSplit(sums, tile_split_last[part_pixel], exit.T, float3(exit.color[0], exit.color[1], exit.color[2]));
}

float tileSplitStartTransmittance(uint first_tile_split, uint p, uint local_pixel_id)
{
    float T_start = 1.0f;
    for (uint q = 0u; q < p; ++q)
        T_start *= float(tile_split_local_T[(first_tile_split + q) * uint(BLOCK_SIZE) + local_pixel_id])
            * kHalfColorInvScale;
    return T_start;
}

[shader("compute")]
[numthreads(BLOCK_X, BLOCK_Y, 1)]
void main(uint3 tid : SV_GroupThreadID)
{
    setHalfModes();
    const uint local_pixel_id = tid.y * uint(BLOCK_X) + tid.x;
    // In the order in which the groups start, so that a group only waits for groups that run already.
    if (local_pixel_id == 0u)
        InterlockedAdd(status[TS_RENDER_WORK], 1u, s_work);
    GroupMemoryBarrierWithGroupSync();
    const uint part = s_work;
    const uint p = tile_split_list[part].y, first_tile_split = part - p;
    const uint tile_id = tile_split_list[first_tile_split].x.load() & kPartTile;

    const uint2 range = ranges[tile_id];
    const int depth = int(range.y - range.x), tile_split_len = int(status[TS_SPLIT_LEN]);
    const int num_tile_splits = int(tileSplitCount(uint(depth), uint(tile_split_len)));
    const bool last_tile_split = int(p) + 1 == num_tile_splits;
    const int tile_split_begin = tileSplitBegin(depth, tile_split_len, num_tile_splits, int(p));
    const uint begin = range.x + uint(tile_split_begin);
    const uint count = uint(tileSplitBegin(depth, tile_split_len, num_tile_splits, int(p) + 1) - tile_split_begin);
    const TilePixel pixel = tilePixel(tile_id, tid.xy);
    const uint part_pixel = part * uint(BLOCK_SIZE) + local_pixel_id;

    float T_start = 1.0f;
    bool done = !pixel.inside;
    if (p != 0u)
    {
        if (!last_tile_split)
        {
            tile_split_local_T[part_pixel] = localExitTransmittance(local_pixel_id, begin, count, pixel, done);
            publishTileSplit(local_pixel_id, part, kLocalReady);
        }
        waitTileSplits(local_pixel_id, first_tile_split, p, kLocalReady);
        T_start = tileSplitStartTransmittance(first_tile_split, p, local_pixel_id);
    }
    PixelBlend px = startBlend();
#ifdef TRAIN
    const uint slot_begin = bucket_offsets[tile_id] + (uint(tile_split_begin) >> status[TS_BUCKET_SHIFT]);
#else
    const uint slot_begin = 0u;
#endif
    uint bucket_slot = slot_begin;
    renderWalk<true>(local_pixel_id, begin, count, uint(tile_split_begin), pixel, done, px, bucket_slot, T_start);
    const half T_true = half(roundHalf(T_start * float(px.T())));
    const float3 own = blendedColor(px, T_start);
#ifdef TRAIN
    if (!last_tile_split && !done)
        storeBucketState(bucket_slot++, local_pixel_id, T_true, own);
#endif
    if (p == 0u)
        tile_split_local_T[part_pixel] = px.T();
    if (!last_tile_split)
    {
        tile_split_exit[part_pixel] = packBucketState(halfBits(T_true), own);
        tile_split_last[part_pixel] = px.last_contributor | (done ? kTileSplitStopped : 0u);
        publishTileSplit(local_pixel_id, part, p == 0u ? kLocalReady | kColorReady : kColorReady);
    }
    if (kTraining ? p == 0u : !last_tile_split)
        return;
    waitTileSplits(local_pixel_id, first_tile_split, p, kColorReady);
    TileSplitSums sums = {};
    sums.stopped = !pixel.inside;
    for (uint q = 0u; !sums.stopped && q < p; ++q)
        addEarlierTileSplit(sums, (first_tile_split + q) * uint(BLOCK_SIZE) + local_pixel_id);
#ifdef TRAIN
    if (!sums.stopped)
        addEarlierColorToBucketStates(sampled_T_ar, slot_begin, bucket_slot, local_pixel_id, sums.color);
#endif
    if (!last_tile_split)
        return;
    if (!sums.stopped)
        addTileSplit(sums, px.last_contributor, T_true, own);
#ifdef TRAIN
    beginTile(local_pixel_id);
    GroupMemoryBarrierWithGroupSync();
#endif
    storeTile(local_pixel_id, tile_id, pixel, sums.last, sums.color, sums.T);
}
#endif
#endif

#ifdef RENDER
[[vk::binding(4, 0)]] StructuredBuffer<uint> tile_order;

void renderTile(uint tile_id, uint2 tid)
{
    const uint2 range = ranges[tile_id];
    const uint count = range.y - range.x;
    if (status[TS_OVERFLOW] != 0u || tileIsSplit(count, status[TS_SPLIT_LEN]))
        return;
    const uint local_pixel_id = tid.y * uint(BLOCK_X) + tid.x;
    const TilePixel pixel = tilePixel(tile_id, tid);
    bool done = !pixel.inside;
    uint bucket_slot = 0u;
#ifdef TRAIN
    bucket_slot = bucket_offsets[tile_id];
    beginTile(local_pixel_id);
    // A walk of a tile with pairs passes a barrier of its own before storeTile adds to s_last.
    if (count == 0u)
        GroupMemoryBarrierWithGroupSync();
#endif
    PixelBlend px = startBlend();
    renderWalk<false>(local_pixel_id, range.x, count, 0u, pixel, done, px, bucket_slot, 1.0f);
    storeTile(local_pixel_id, tile_id, pixel, min(px.last_contributor, count), blendedColor(px, 1.0f), px.T());
}

[shader("compute")]
[numthreads(BLOCK_X, BLOCK_Y, 1)]
void main(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID)
{
    setHalfModes();
    const uint nth = groupIndex(gid);
    if (nth >= tileTotal())
        return;
    renderTile(tile_order[nth], tid.xy);
}
#endif
