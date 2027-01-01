#include "kernels.h"
#include "projection.slang"
#include "rasterizer/conic_powers.h"

#ifdef BACKWARD
#ifdef MATRIX
#define WAVE 32
#include "matrix.slang"
#endif

[[vk::binding(1, 0)]] StructuredBuffer<uint> status;
[[vk::binding(2, 0)]] StructuredBuffer<uint2> live_buckets;
[[vk::binding(3, 0)]] StructuredBuffer<uint> bucket_offsets;
[[vk::binding(4, 0)]] StructuredBuffer<uint4> sampled_T_ar;
[[vk::binding(5, 0)]] StructuredBuffer<uint> point_list;
// Whole words: the compiler reads the elements of a struct buffer member by member.
[[vk::binding(6, 0)]] StructuredBuffer<uint4> means2D_conic_opacity;
[[vk::binding(7, 0)]] StructuredBuffer<uint2> rgb_opacity;
[[vk::binding(8, 0)]] StructuredBuffer<uint2> n_contrib;
[[vk::binding(9, 0)]] StructuredBuffer<uint> image;
[[vk::binding(10, 0)]] StructuredBuffer<uint> dL_dpixels_px2;
[[vk::binding(12, 0)]] StructuredBuffer<uint2> ranges;
#ifdef NO_FLOAT_ATOMICS
[[vk::binding(11, 0)]] RWStructuredBuffer<uint> projected_grads;
void addFloat(RWStructuredBuffer<uint> buffer, uint at, float value)
{
    uint seen = 0u;
    for (;;)
    {
        uint was;
        InterlockedCompareExchange(buffer[at], seen, asuint(asfloat(seen) + value), was);
        if (was == seen)
            break;
        seen = was;
    }
}
#else
[[vk::binding(11, 0)]] RWStructuredBuffer<Atomic<float>> projected_grads;
void addFloat(RWStructuredBuffer<Atomic<float>> buffer, uint at, float value) { buffer[at].add(value); }
#endif

#ifdef FREQ
#define ABS
#endif
static const uint kMaxBucket = 1u << kMaxBucketShift;
static const uint kBucketThreads = 32u, kHalfWarp = 16u, kLaneSlots = 2u * kMaxBucket / kBucketThreads;
#if defined(FREQ) && !defined(WAVE)
static const uint kOutputs = 12u;
#elif defined(ABS)
static const uint kOutputs = 11u;
#else
static const uint kOutputs = 9u;
#endif

struct PreparedSlot
{
    float2 offset;
    ConicSquares conic;
    uint gid;
    RGBOpacity appearance;
};
groupshared PreparedSlot slots[2u * kMaxBucket];
#ifndef WAVE
groupshared float s_sum[kBucketThreads * kOutputs];
#endif

// Cards with matrix products and those without take the same steps by other instructions.
half2 h2rcp(half2 x)
{
#ifdef MATRIX
    const float2 r = rsqrt(float2(x));
    return half2(r * r);
#else
    return half2(1.0h) / x;
#endif
}
half2 minus(half2 x)
{
#ifdef MATRIX
    return negated(x);
#else
    return -x;
#endif
}
#ifndef MATRIX
// All bits of a half whose power is kMinAlphaLog2 or more, else none. Powers are negative, a lower one is the larger
// word: the sum keeps the sign bit of those that pass.
uint gateBits(half2 power)
{
    const int16_t2 sum = bit_cast<int16_t2>(power) + int16_t2(int16_t(0x7fffu - (f32tof16(kMinAlphaLog2) & 0x7fffu)));
    return bit_cast<uint>(sum >> int16_t2(int16_t(15)));
}
#endif

struct BucketReduction
{
    bool on;
    uint base, stride;
    float scale;
#ifdef MATRIX
    MatrixWeights weights;
#endif
};

static const uint kMinusZeros = 0x80008000u;
struct BucketSums
{
    uint grad_color[3] = { kMinusZeros, kMinusZeros, kMinusZeros }, s_ax = kMinusZeros, s_ay = kMinusZeros;
    uint d_power[4] = { 0u, 0u, 0u, 0u };
#ifdef FREQ
    bool maxT_hit = false;
#endif
};
// The gradient of a row's power is, but for its factor -2, (v_x v + u_x u, u_y u).
struct AbsRowTerms { half2 vv, u_x; };
struct BucketPixel2Gate { half2 alpha, u, T; bool2 valid; };
struct Splat2Gates { BucketPixel2Gate splats[2]; };

#ifndef WAVE
uint laneOutput(uint lane) { return lane % kHalfWarp; }
#elif defined(MATRIX)
uint laneOutput(uint lane) { return reductionOutput(lane % kHalfWarp); }
#else
uint laneOutput(uint lane)
{
    // Of the n sums that every lane still holds, the first `own` are not copies of a partner's.
    uint output = 0u, n = kOutputs, own = kOutputs;
    [unroll]
    for (uint bit = 8u; bit != 0u; bit >>= 1)
    {
        const bool upper = (lane & bit) != 0u;
        n = (n + 1u) / 2u;
        output += upper ? n : 0u;
        own = upper ? max(own, n) - n : min(own, n);
    }
    return own != 0u ? output : kOutputs;
}
#endif

BucketReduction bucketReductionLane(uint lane)
{
    const uint number = laneOutput(lane);
    BucketReduction reduction;
    reduction.on = number < kOutputs;
    reduction.base = gradWord(0u, number, it.splat_cap, it.flags);
    reduction.stride = gradWord(1u, number, it.splat_cap, it.flags) - reduction.base;
    reduction.scale = number == kRecordFloats + kMaxTHit ? 1.0f
        : reductionScale(number, it.pair_inv_scale, float(it.W), float(it.H));
#ifdef MATRIX
    reduction.weights = matrixWeights(lane);
#endif
    return reduction;
}

// AMD's own driver reads both halves in one instruction for an fma with a one it cannot know, a sum takes it four.
float both(uint word)
{
    const half2 x = bitsHalf2(word);
    return fma(float(x.y), asfloat(opaque(asuint(1.0f))), float(x.x));
}

struct SlotSplat
{
    float2 d;
    ConicSquares conic;
    uint gid;
    ColumnPowers powers;
    half3 color;
#ifdef ABS
    AbsRowTerms abs_terms;
#endif
};
SlotSplat slotSplat(PreparedSlot slot, float x_pix)
{
    const half2 bo = bitsHalf2(slot.appearance.bo);
    SlotSplat s;
    s.d = float2(slot.offset.x - x_pix, slot.offset.y);
    s.conic = slot.conic;
    s.gid = slot.gid;
    s.powers = columnPowers(s.conic, s.d, float(bo.y));
    s.color = half3(bitsHalf2(slot.appearance.rg), bo.x);
#ifdef ABS
    const half2 terms = half2(float2(s.conic.v_x * s.powers.v, s.conic.u_x));
    s.abs_terms = { half2(terms.x), half2(terms.y) };
#endif
    return s;
}

#ifdef MATRIX
float sumColumns(BucketReduction reduction, uint lane, SlotSplat s, BucketSums sums)
{
    const float4 mean = product16(sums.d_power[0], sums.d_power[2], sums.d_power[1], sums.d_power[3],
        reduction.weights.mean);
    const float4 conic = product16(sums.d_power[0], sums.d_power[2], sums.d_power[1], sums.d_power[3],
        reduction.weights.conic);
    const float4 color = product16(sums.grad_color[0], sums.grad_color[1], sums.grad_color[2], sums.s_ax,
        reduction.weights.color);
    // From the first of the lane's four columns and from between the two middle rows.
    const uint j = lane % 4u;
    const float dx = s.d.x + float(j), dy = s.d.y + 0.5f;
    const float2 moments = columnMoments(mean, conic, reduction.weights.mirror, j != 0u ? dy : dx, j == 1u ? dy : dx);
    const float s0 = moments.x, s1 = moments.y;
    float s2 = color.x;
    const float s3 = color.z;
#ifdef ABS
    s2 = fma(s.conic.u_y, product8(sums.s_ay, reduction.weights.abs_mean).x, s2);
#endif
    // Two exchanges, 4 and 8 lanes apart, leave each lane the sum that its bucketReductionLane adds to memory.
    const bool b2 = (lane & 4u) != 0u, b3 = (lane & 8u) != 0u;
    const float k0 = (b2 ? s2 : s0) + fromPartner(b2 ? s0 : s2, 4u);
    const float k1 = (b2 ? s3 : s1) + fromPartner(b2 ? s1 : s3, 4u);
    return (b3 ? k1 : k0) + fromPartner(b3 ? k0 : k1, 8u);
}
#else
void columnShare(SlotSplat s, BucketSums sums, out float x[kOutputs])
{
    half2 w0 = bitsHalf2(sums.d_power[0]), w1 = half2(0.0h, w0.y), w2 = w1;
    [unroll]
    for (int p = 1; p < 4; ++p)
    {
        const half2 d_power = bitsHalf2(sums.d_power[p]), rows = half2(half(rowOfPair(p, 0)), half(rowOfPair(p, 1)));
        w0 += d_power;
        w1 = fma(rows, d_power, w1);
        w2 = fma(rows * rows, d_power, w2);
    }
    const float W0 = both(half2Bits(w0)), W1 = both(half2Bits(w1)), W2 = both(half2Bits(w2));
    const float U = fma(s.d.y, W0, -W1), V = s.d.x * W0;
    x[0] = V;
    x[1] = U;
    x[2] = s.d.x * V;
    x[3] = s.d.x * U;
    x[4] = fma(s.d.y, U - W1, W2);
    x[5] = both(sums.grad_color[0]);
    x[6] = both(sums.grad_color[1]);
    x[7] = both(sums.grad_color[2]);
    x[8] = W0;
#ifdef ABS
    x[9] = both(sums.s_ax);
    x[10] = both(sums.s_ay) * s.conic.u_y;
#endif
#if defined(FREQ) && !defined(WAVE)
    x[11] = sums.maxT_hit ? 1.0f : 0.0f;
#endif
}
#ifdef WAVE
float sumColumns(BucketReduction reduction, uint lane, SlotSplat s, BucketSums sums)
{
    float x[kOutputs];
    columnShare(s, sums, x);
    uint n = kOutputs;
    [ForceUnroll]
    for (uint bit = 8u; bit != 0u; bit >>= 1)
    {
        const uint h = (n + 1u) / 2u;
        const bool upper = (lane & bit) != 0u;
        [ForceUnroll]
        for (uint k = 0u; k < h; ++k)
        {
            // The middle one of an odd number has no second to share the work with: both lanes sum it.
            const bool paired = h + k < n;
            const float low = x[k], high = paired ? x[h + k] : low;
            x[k] = (paired && upper ? high : low) + fromPartner(paired && !upper ? high : low, bit);
        }
        n = h;
    }
    return x[0];
}
#else
float sumColumns(BucketReduction reduction, uint lane, SlotSplat s, BucketSums sums)
{
    float x[kOutputs];
    columnShare(s, sums, x);
    [unroll]
    for (uint k = 0u; k < kOutputs; ++k)
        s_sum[lane * kOutputs + k] = x[k];
    GroupMemoryBarrierWithGroupSync();
    const uint column = lane % kHalfWarp;
    float sum = 0.0f;
    if (column < kOutputs)
        for (uint c = 0u; c < kHalfWarp; ++c)
            sum += s_sum[(lane - column + c) * kOutputs + column];
    GroupMemoryBarrierWithGroupSync();
    return sum;
}
#endif
#endif

void bucketReduceGaussian(BucketReduction reduction, uint lane, SlotSplat s, BucketSums sums)
{
    const float value = sumColumns(reduction, lane, s, sums) * reduction.scale;
    if (reduction.on && value != 0.0f)
        addFloat(projected_grads, reduction.base + s.gid * reduction.stride, value);
#if defined(WAVE) && defined(FREQ)
    const uint hit = WaveActiveBallot(sums.maxT_hit).x >> (lane & kHalfWarp);
    if (lane % kHalfWarp == 0u && (hit & 0xffffu) != 0u)
        addFloat(projected_grads, gradWord(s.gid, kRecordFloats + kMaxTHit, it.splat_cap, it.flags), 1.0f);
#endif
}

uint2 liveBucket(uint nth, uint live)
{
#ifdef WAVE
    static_assert(kBucketLists == kHalfWarp, "a lane asks for one list");
    const uint lane = WaveGetLaneIndex();
    const uint begun = WaveActiveBallot(nth >= status[TS_BUCKET_LISTS + lane % kHalfWarp]).x;
    const uint list = countbits((begun >> (lane & kHalfWarp)) & 0xffffu) - 1u;
#else
    uint list = 0u;
    for (uint k = 1u; k < kBucketLists; ++k)
        list += uint(nth >= status[TS_BUCKET_LISTS + k]);
#endif
    const uint begin = list < kMaxBatchViews ? bucket_offsets[list * it.grid_x * it.grid_y]
        : it.bucket_cap + (kBucketLists - 1u - list) * tileTotal();
    return nth < live ? live_buckets[begin + nth - status[TS_BUCKET_LISTS + list]] : uint2(0u);
}

// ahead: a signed half word a pixel, negative before its last contributor; odd, so that a borrow turns no sign.
struct Pixel2State { uint T, rec, ahead, dlp[3]; };

Pixel2State loadLanePixelStates(uint2 origin, uint view, uint column, uint p, uint bucket, uint begin, uint length)
{
    const uint W = it.W;
    const uint x = origin.x + column, y = origin.y + 2u * p;
    Pixel2State r = {};
    if (x >= W || y >= it.H)
        return r;
    const uint plane = W * pixel2Rows(it.H), at = view * plane + (y >> 1) * W + x;
    const uint2 words = n_contrib[at];
    const uint last0 = words.x & kContributorMask, last1 = y + 1u < it.H ? words.y & kContributorMask : 0u;
    if (max(last0, last1) <= begin)
        return r;
    const uint inside = (last0 > begin ? 0xffffu : 0u) | (last1 > begin ? 0xffff0000u : 0u);
    const uint behind = (last0 > begin + length ? 0xffffu : 0u) | (last1 > begin + length ? 0xffff0000u : 0u);
    const uint px = at + 2u * view * plane;
    uint T = (words.x >> kContributorBits) | ((words.y >> kContributorBits) << 16);
    uint below[3] = { packHalf2(it.background_x, it.background_x), packHalf2(it.background_y, it.background_y),
        packHalf2(it.background_z, it.background_z) };
    [unroll]
    for (uint ch = 0u; ch < 3u; ++ch)
        r.dlp[ch] = dL_dpixels_px2[px + ch * plane] & inside;
    if (behind != 0u)
    {
        const uint4 states = sampled_T_ar[
            (bucket * uint(BLOCK_SIZE) + 2u * p * uint(BLOCK_X) + bucketStateIndex(column)) / 2u];
        const BucketState upper = unpackBucketState(states.xy), lower = unpackBucketState(states.zw);
        T = (half2Bits(half2(upper.T, lower.T)) & behind) | (T & ~behind);
        const half2 inverse = h2rcp(bitsHalf2(T));
        [unroll]
        for (uint ch = 0u; ch < 3u; ++ch)
        {
            const half2 rest = fma(bitsHalf2(image[px + ch * plane]), half2(half(kHalfColorScale)),
                minus(half2(upper.color[ch], lower.color[ch])));
            below[ch] = (half2Bits(rest * inverse) & behind) | (below[ch] & ~behind);
        }
    }
    r.T = T & inside;
    const half2 dlp[3] = { bitsHalf2(r.dlp[0]), bitsHalf2(r.dlp[1]), bitsHalf2(r.dlp[2]) };
    const half2 colors[3] = { bitsHalf2(below[0]), bitsHalf2(below[1]), bitsHalf2(below[2]) };
    r.rec = half2Bits(pixelGradientDot(colors, dlp, half2(-0.0h)));
    r.ahead = (last0 > begin ? min(last0 - begin, length) : 0u)
        | (last1 > begin ? min(last1 - begin, length) : 0u) << 16;
    return r;
}

// Opaque: the compiler would swap in the loop.
uint swapped(uint pair) { return opaque((pair >> 16) | (pair << 16)); }
Pixel2State swapped(Pixel2State r)
{
    return { swapped(r.T), swapped(r.rec), swapped(r.ahead),
        { swapped(r.dlp[0]), swapped(r.dlp[1]), swapped(r.dlp[2]) } };
}

[ForceInline]
BucketPixel2Gate gatePixel2<let P : int>(SlotSplat s, uint ahead)
{
    BucketPixel2Gate gate;
    static const int kFirst = rowOfPair(P, 0), kSecond = rowOfPair(P, 1);
    const float u0 = kFirst == 0 ? s.powers.u : fma(s.conic.u_y, -float(kFirst), s.powers.u);
    const float u1 = fma(s.conic.u_y, -float(kSecond), s.powers.u);
#ifdef ABS
    gate.u = bitsHalf2(opaque(packHalf2(u0, u1)));
#endif
    // Before the last contributor the top bits push the power below the gate: one compare for both.
    const uint power2 = packHalf2(s.powers.peak - u0 * u0, s.powers.peak - u1 * u1);
    const half2 power = bitsHalf2(power2 | (ahead & 0xe000e000u));
#ifdef MATRIX
    gate.valid = power >= half2(half(kMinAlphaLog2));
    const half2 alpha = h2exp2Approx(power);
    gate.alpha = half2(gate.valid.x ? alpha.x : 0.0h, gate.valid.y ? alpha.y : 0.0h);
#else
    gate.alpha = bitsHalf2(half2Bits(h2exp2Approx(power)) & gateBits(power));
    gate.valid = gate.alpha != half2(0.0h);
#endif
    return gate;
}

[ForceInline]
void bucketBlendPixel2<let P : int>(BucketPixel2Gate gate, SlotSplat s, inout Pixel2State r, inout BucketSums sums)
{
    const half2 alpha = gate.alpha, T = gate.T;
    const half2 dchannel_dcolor = alpha * T, rec = bitsHalf2(r.rec);
    const half2 dlp[3] = { bitsHalf2(r.dlp[0]), bitsHalf2(r.dlp[1]), bitsHalf2(r.dlp[2]) };
    const half2 colors[3] = { half2(s.color.x), half2(s.color.y), half2(s.color.z) };
    [unroll]
    for (uint ch = 0u; ch < 3u; ++ch)
        sums.grad_color[ch] = half2Bits(fma(dchannel_dcolor, dlp[ch], bitsHalf2(sums.grad_color[ch])));
    const half2 delta = pixelGradientDot(colors, dlp, minus(rec));
    const half2 d_power = dchannel_dcolor * delta;
    r.rec = half2Bits(fma(alpha, delta, rec));
    sums.d_power[P] = half2Bits(d_power);
#ifdef ABS
    const half2 gradient_x = fma(s.abs_terms.u_x, gate.u, s.abs_terms.vv);
    sums.s_ax = half2Bits(fma(abs(d_power), abs(gradient_x), bitsHalf2(sums.s_ax)));
    sums.s_ay = half2Bits(fma(abs(d_power), abs(gate.u), bitsHalf2(sums.s_ay)));
#endif
#ifdef FREQ
    const half2 maxT_gate = bitsHalf2(it.freq_transmittance_gate);
    sums.maxT_hit = sums.maxT_hit || (gate.valid.x && T.x > maxT_gate.x) || (gate.valid.y && T.y > maxT_gate.y);
#endif
}

[ForceInline]
Splat2Gates gateSplat2Pixel2<let P : int>(SlotSplat splats[2], inout Pixel2State r)
{
    Splat2Gates g;
    g.splats[0] = gatePixel2<P>(splats[0], r.ahead + 0x20002u);
    r.ahead += 0x40004u;
    g.splats[1] = gatePixel2<P>(splats[1], r.ahead);
    const half2 through = half2(1.0h) - g.splats[1].alpha;
    // Vulkan lets exp2 return a step more than 255/256: with 2^-18 on top the reciprocal still is a half.
    const half2 product = fma(half2(1.0h) - g.splats[0].alpha, through, half2(half(0x1p-18f)));
    // Precise: AMD's own driver would divide by the product, one half at a time.
    precise const half2 T = bitsHalf2(r.T) * h2rcp(product);
    g.splats[1].T = T;
    g.splats[0].T = T * through;
    r.T = half2Bits(T);
    return g;
}

// All loads of a kind go out before the first is waited for.
void prepareSlots(uint side, uint column, uint gids[kLaneSlots], uint filled, uint steps, float y_pix_base)
{
    Mean2DConicOpacity geometry[kLaneSlots];
    RGBOpacity appearance[kLaneSlots];
    [ForceUnroll]
    for (uint k = 0u; k < kLaneSlots; ++k)
        if (column + k * kHalfWarp < filled)
        {
            geometry[k] = bit_cast<Mean2DConicOpacity>(means2D_conic_opacity[gids[k]]);
            appearance[k] = bit_cast<RGBOpacity>(rgb_opacity[gids[k]]);
        }
    [ForceUnroll]
    for (uint k = 0u; k < kLaneSlots; ++k)
    {
        const uint s = column + k * kHalfWarp, at = side * kMaxBucket + s;
        if (s >= steps)
            continue;
        if (s >= filled)
        {
            slots[at] = { float2(0.0f), { 0.0f, 0.0f, 0.0f }, 0u, { 0u, kUnseen } };
            continue;
        }
        slots[at] = { float2(geometry[k].xy.x, geometry[k].xy.y - y_pix_base),
            conicSquares(unpackCholesky(geometry[k])), gids[k], appearance[k] };
    }
    GroupMemoryBarrierWithGroupSync();
}

[shader("compute")]
[numthreads(kBucketThreads, 1, 1)]
void main(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID)
{
    static_assert(BLOCK_X == int(kHalfWarp) && BLOCK_Y == 8, "a half-warp holds the columns of one tile");
    setHalfModes();
#ifdef WAVE
    const uint lane = WaveGetLaneIndex();
#else
    const uint lane = tid.x;
#endif
    const uint side = lane / kHalfWarp, column = lane % kHalfWarp;
    const uint nth = groupIndex(gid) * kBucketsPerGroup;
    const uint live = status[TS_LIVE_BUCKETS], bucket_shift = status[TS_BUCKET_SHIFT];
    const uint2 entry = liveBucket(nth + side, live);
    const uint count = entry.y >> 16, number = entry.y & 0xffffu;
    const TileCamera tile = tileCamera(entry.x);
    const uint2 origin = uint2(tile.tile_x, tile.tile_y) * uint2(uint(BLOCK_X), uint(BLOCK_Y));
    const float x_pix = float(origin.x + column), y_pix_base = float(origin.y + uint(BLOCK_Y / 2));
    const uint bucket = bucket_offsets[entry.x] + number;
    const uint begin = number << bucket_shift, length = 1u << bucket_shift;
    const uint end = ranges[entry.x].x + begin + count;
    uint gids[kLaneSlots]; // Numbers of visible splats. Ahead of the pixel states: their loads hide the wait for these.
    [ForceUnroll]
    for (uint k = 0u; k < kLaneSlots; ++k)
    {
        const uint s = column + k * kHalfWarp;
        if (s < count)
            gids[k] = point_list[end - 1u - s];
    }
    Pixel2State states[4];
    [unroll]
    for (uint p = 0u; p < 4u; ++p)
    {
        if (count != 0u)
            states[p] = loadLanePixelStates(origin, tile.cam, column, placeOfPair(p), bucket, begin, length);
        else
            states[p] = {};
    }
    const BucketReduction reduction = bucketReductionLane(lane);
#ifdef WAVE
    const uint steps = (WaveActiveMax(count) + 1u) & ~1u;
#else
    const uint other = liveBucket(nth + (side ^ 1u), live).y >> 16;
    const uint steps = (max(count, other) + 1u) & ~1u;
#endif
    prepareSlots(side, column, gids, count, steps, y_pix_base);
    states[2] = swapped(states[2]);
    states[3] = swapped(states[3]);
    [unroll]
    for (uint p = 0u; p < 4u; ++p)
        states[p].ahead = states[p].ahead * 2u - (2u * count + 1u) * 0x10001u;
    uint slot_index = side * kMaxBucket;
    for (uint step = 0u; step < steps; step += 2u, slot_index += 2u)
    {
        const SlotSplat splats[2] = { slotSplat(slots[slot_index], x_pix), slotSplat(slots[slot_index + 1u], x_pix) };
        const Splat2Gates gates[4] = { gateSplat2Pixel2<0>(splats, states[0]), gateSplat2Pixel2<1>(splats, states[1]),
            gateSplat2Pixel2<2>(splats, states[2]), gateSplat2Pixel2<3>(splats, states[3]) };
        [unroll]
        for (uint k = 0u; k < 2u; ++k)
        {
            BucketSums sums = {};
            bucketBlendPixel2<0>(gates[0].splats[k], splats[k], states[0], sums);
            bucketBlendPixel2<1>(gates[1].splats[k], splats[k], states[1], sums);
            bucketBlendPixel2<2>(gates[2].splats[k], splats[k], states[2], sums);
            bucketBlendPixel2<3>(gates[3].splats[k], splats[k], states[3], sums);
            bucketReduceGaussian(reduction, lane, splats[k], sums);
        }
    }
}

#endif

#ifdef ZERO_VISIBLE_PROJECTED_GRADS
[[vk::binding(1, 0)]] RWStructuredBuffer<uint> status;
[[vk::binding(2, 0)]] RWStructuredBuffer<uint4> projected_grads;
[[vk::binding(3, 0)]] RWStructuredBuffer<float> entropy_reciprocals;

void startBackward()
{
    uint live = 0u;
    for (uint list = 0u; list < kBucketLists; ++list)
    {
        const uint count = status[TS_BUCKET_LISTS + list];
        status[TS_BUCKET_LISTS + list] = live;
        live += count;
    }
    status[TS_LIVE_BUCKETS] = live;
    dispatchArgs(status, TS_IND_BACKWARD, blocksFor(live, kBucketsPerGroup));
}

[shader("compute")]
[numthreads(2u * kRecordThreads, 1, 1)]
void main(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID)
{
    const uint i = groupIndex(gid) * 2u * kRecordThreads + tid.x;
    if (i < it.views)
        entropy_reciprocals[i] = rcpApprox(float(max(status[TS_VIEW_VISIBLE + i], 1u)));
    if (i == 0u)
        startBackward();
    const uint splats = status[TS_VISIBLE];
    if (i < 2u * splats)
        projected_grads[i] = uint4(0u);
    if (4u * i < opacityStride(it.flags) * splats)
        projected_grads[2u * it.splat_cap + i] = uint4(0u);
}
#endif
