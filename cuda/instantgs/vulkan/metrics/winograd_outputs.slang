#include "winograd.slang"

[[vk::binding(1, 0)]] StructuredBuffer<float4> weights;

[shader("compute")]
[numthreads(kPixelThreads, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    const uint tile = args.first_tile + id.x / args.out_blocks, block = id.x % args.out_blocks;
    float4 products[kInputSide][kInputSide], partial[kInputSide][kTileSide], pixels[kTileSide][kTileSide];
    [ForceUnroll]
    for (uint i = 0u; i < kProducts; ++i)
        products[i / kInputSide][i % kInputSide] = args.source[i * kStripBlocks + id.x];
    transformRows(kOutputTransform, products, partial);
    transformRows(kOutputTransform, partial, pixels);
    const float4 bias = weights[args.first_weight + kProducts * args.out_blocks * args.in_blocks * 4u + block];
    [ForceUnroll]
    for (uint y = 0u; y < kTileSide; ++y)
        [ForceUnroll]
        for (uint x = 0u; x < kTileSide; ++x)
        {
            const uint2 pixel = tilePixel(tile, x, y);
            if (insideImage(pixel))
                args.destination[pixelIndex(pixel) * args.out_blocks + block] = max(pixels[y][x] + bias, 0.0f);
        }
}
