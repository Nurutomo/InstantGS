#include "math.slang"
#include "structure_kernels.h"
#include "training/densification/structure_math.h"

[[vk::binding(0, 0)]] ConstantBuffer<StructureArgs> args;
[[vk::binding(1, 0)]] RWStructuredBuffer<float> scratch;
[[vk::binding(2, 0)]] StructuredBuffer<StructureImage> images;
[[vk::binding(3, 0)]] RWStructuredBuffer<uint> max_trace;

float sourceIndex(float scale, int dst)
{
    const float src = fma(scale, float(dst) + 0.5f, -0.5f);
    return src < 0.0f ? 0.0f : src;
}

BilinearTaps bilinearTaps(StructureLevelArgs level, int y, int x)
{
    return tapsAt(sourceIndex(level.scale_y, y), sourceIndex(level.scale_x, x), int(level.height), int(level.width));
}
float bilinearMix(BilinearTaps tap, float v00, float v01, float v10, float v11)
{
    const float v0 = fma(tap.lx0, v00, tap.lx1 * v01);
    const float v1 = fma(tap.lx0, v10, tap.lx1 * v11);
    return fma(tap.ly0, v0, tap.ly1 * v1);
}
float bilinearSample(int base, int w, BilinearTaps tap)
{
    return bilinearMix(tap, scratch[base + tap.y0 * w + tap.x0], scratch[base + tap.y0 * w + tap.x1],
        scratch[base + tap.y1 * w + tap.x0], scratch[base + tap.y1 * w + tap.x1]);
}

float bandResponseAt(IFunc<float, int> difference_at)
{
    float sum_sq = 0.0f;
    [ForceUnroll]
    for (int c = 0; c < 3; ++c)
    {
        const float d = difference_at(c);
        sum_sq = fma(d, d, sum_sq);
    }
    return sqrtApprox(sum_sq);
}

#ifndef MULTISCALE_ACCUMULATE

#ifdef PRODUCTS
static const int kComponents = 3, kTileH = BLUR_TILE_H(true, false, RADIUS);
#elif defined(DOWN) || defined(DOWN_NORMALIZED)
static const int kComponents = 1, kTileH = BLUR_TILE_H(false, true, RADIUS);
#else
static const int kComponents = 1, kTileH = BLUR_TILE_H(false, false, RADIUS);
#endif
static const int kThreads = 256;
static const int kSharedW = kBlurTileW + 2 * RADIUS, kSharedH = kTileH + 2 * RADIUS;
groupshared float values[kComponents][kSharedH * kSharedW];
groupshared float along_x[kComponents][kSharedH * kBlurTileW];

float weightAt(int k) { return args.weights[k >> 2][k & 3]; }

float3 sobelProductsAt(uint view, int y, int x)
{
    const int W = int(args.src.width), H = int(args.src.height), plane = W * H;
    const int base = int(args.src.offset) + int(view) * 3 * plane + y * W + x;
    const bool up = y > 0, down = y + 1 < H, left = x > 0, right = x + 1 < W;
    float3 products = float3(0.0f);
    [ForceUnroll]
    for (int c = 0; c < 3; ++c)
    {
        const int p = base + c * plane;
        const float v00 = up && left ? scratch[p - W - 1] : 0.0f, v01 = up ? scratch[p - W] : 0.0f;
        const float v02 = up && right ? scratch[p - W + 1] : 0.0f;
        const float v10 = left ? scratch[p - 1] : 0.0f, v12 = right ? scratch[p + 1] : 0.0f;
        const float v20 = down && left ? scratch[p + W - 1] : 0.0f, v21 = down ? scratch[p + W] : 0.0f;
        const float v22 = down && right ? scratch[p + W + 1] : 0.0f;
        const float2 d = sobel(v00, v01, v02, v10, v12, v20, v21, v22);
        products = float3(fma(d.x, d.x, products.x), fma(d.x, d.y, products.y), fma(d.y, d.y, products.z));
    }
    return products;
}

float bandSampleAt(uint view, int y, int x)
{
    const int w = int(args.src.width), plane = w * int(args.src.height);
    const int p = int(args.src.offset) + int(view) * 3 * plane + y * w + x;
#ifdef BAND_UPSAMPLED
    const BilinearTaps tap = bilinearTaps(args.next, y, x);
    const int next_w = int(args.next.width), next_plane = next_w * int(args.next.height);
    const int next = int(args.next.offset) + int(view) * 3 * next_plane;
    return bandResponseAt((int c) => scratch[p + c * plane] - bilinearSample(next + c * next_plane, next_w, tap));
#else
    const int offset = int(args.next.offset) - int(args.src.offset);
    return bandResponseAt((int c) => scratch[p + c * plane] - scratch[p + offset + c * plane]);
#endif
}

[shader("compute")]
[numthreads(kThreads, 1, 1)]
void main(uint3 gid : SV_GroupID, int tid : SV_GroupIndex)
{
    const int out_w = int(args.out_w), out_h = int(args.out_h), in_w = int(args.src.width), in_h = int(args.src.height);
    const uint plane = gid.z;
    const int tile_x = int(gid.x) * kBlurTileW, tile_y = int(gid.y) * kTileH;
#if defined(PRODUCTS) || defined(BAND) || defined(BAND_UPSAMPLED)
    const uint view = plane;
#else
    const uint view = plane / 3u;
#endif
#ifdef BYTES
    const Ptr<uint8_t> image = images[view].image;
#endif
#ifdef DOWN_NORMALIZED
    const float normalize = rcpApprox(asfloat(max_trace[view]) + 1e-6f);
#endif

    for (int pos = tid; pos < kSharedH * kSharedW; pos += kThreads)
    {
        const int sy = pos / kSharedW, sx = pos - sy * kSharedW;
        const int y = reflectIndex(tile_y + sy - RADIUS, out_h), x = reflectIndex(tile_x + sx - RADIUS, out_w);
#ifdef BYTES
        values[0][pos] = byteToNormalized(image[(int(plane - view * 3u) * in_h + y) * in_w + x]);
#elif defined(PLANE)
        values[0][pos] = scratch[int(args.src.offset) + (int(plane) * in_h + y) * in_w + x];
#elif defined(PRODUCTS)
        const float3 products = sobelProductsAt(view, y, x);
        values[0][pos] = products.x;
        values[1][pos] = products.y;
        values[2][pos] = products.z;
#else
        const BilinearTaps tap = bilinearTaps(args.src, y, x);
#ifdef DOWN
        values[0][pos] = bilinearSample(int(args.src.offset) + int(plane) * in_h * in_w, in_w, tap);
#elif defined(DOWN_NORMALIZED)
        values[0][pos] = bilinearSample(int(args.src.offset) + int(plane) * in_h * in_w, in_w, tap) * normalize;
#else
        values[0][pos] = bilinearMix(tap, bandSampleAt(view, tap.y0, tap.x0), bandSampleAt(view, tap.y0, tap.x1),
            bandSampleAt(view, tap.y1, tap.x0), bandSampleAt(view, tap.y1, tap.x1));
#endif
#endif
    }
    GroupMemoryBarrierWithGroupSync();

    for (int pos = tid; pos < kSharedH * kBlurTileW; pos += kThreads)
    {
        const int sy = pos / kBlurTileW, tx = pos - sy * kBlurTileW;
        if (tile_x + tx >= out_w)
            continue;
        [ForceUnroll]
        for (int i = 0; i < kComponents; ++i)
        {
            float sum = 0.0f;
            [ForceUnroll]
            for (int k = 0; k <= 2 * RADIUS; ++k)
                sum = fma(values[i][sy * kSharedW + tx + k], weightAt(k), sum);
            along_x[i][pos] = sum;
        }
    }
    GroupMemoryBarrierWithGroupSync();

    float largest = 0.0f;
    for (int pos = tid; pos < kTileH * kBlurTileW; pos += kThreads)
    {
        const int ty = pos / kBlurTileW, tx = pos - ty * kBlurTileW;
        const int x = tile_x + tx, y = tile_y + ty;
        if (x >= out_w || y >= out_h)
            continue;
        float blurred[kComponents];
        [ForceUnroll]
        for (int i = 0; i < kComponents; ++i)
        {
            float sum = 0.0f;
            [ForceUnroll]
            for (int k = 0; k <= 2 * RADIUS; ++k)
                sum = fma(along_x[i][(ty + k) * kBlurTileW + tx], weightAt(k), sum);
            blurred[i] = sum;
            scratch[int(args.dst) + ((int(plane) * kComponents + i) * out_h + y) * out_w + x] = sum;
        }
#ifdef PRODUCTS
        largest = max(largest, blurred[0] + blurred[2]);
#endif
    }
#ifdef PRODUCTS
    const uint bits = WaveActiveMax(asuint(largest));
    if (WaveIsFirstLane())
        InterlockedMax(max_trace[view], bits);
#endif
}

#else

void addLevel(inout WeightedTensor sum, StructureLevelArgs level, uint view, int y, int x, float band)
{
    const BilinearTaps tap = bilinearTaps(level, y, x);
    const int w = int(level.width), plane = w * int(level.height), base = int(level.offset) + int(view) * 3 * plane;
    const float xx = bilinearSample(base, w, tap);
    const float xy = bilinearSample(base + plane, w, tap);
    const float yy = bilinearSample(base + 2 * plane, w, tap);
    addTensor(sum, xx, xy, yy, band, level.wavelength_sq_inv);
}

[shader("compute")]
[numthreads(kStructureMapGroupW, kStructureMapGroupH, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    setHalfModes();
    if (id.x >= args.out_w || id.y >= args.out_h)
        return;
    const uint view = id.z;
    const int x = int(id.x), y = int(id.y), pixels = int(args.out_h * args.out_w), p = y * int(args.out_w) + x;
    const Ptr<uint8_t> image = images[view].image;
    const int smooth = int(args.src.offset) + int(view) * 3 * pixels;
    const float detail = bandResponseAt(
        (int c) => byteToNormalized(image[c * pixels + p]) - scratch[smooth + c * pixels + p]);
    WeightedTensor sum = {};
    addLevel(sum, args.tensor[0], view, y, x, detail);
    [ForceUnroll]
    for (int i = 0; i < kStructureBands; ++i)
    {
        const StructureLevelArgs level = args.band[i];
        const float response = bilinearSample(int(level.offset + view * level.width * level.height), int(level.width),
            bilinearTaps(level, y, x));
        addLevel(sum, args.tensor[i + 1], view, y, x, response);
    }
    images[view].map[p] = bit_cast<uint16_t>(toHalf(dominantFrequency(sum)));
}
#endif
