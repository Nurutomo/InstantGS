#include "winograd.slang"

[shader("compute")]
[numthreads(kPixelThreads, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    const uint tile = args.first_tile + id.x / args.in_blocks, block = id.x % args.in_blocks;
    float4 pixels[kInputSide][kInputSide], partial[kInputSide][kInputSide], inputs[kInputSide][kInputSide];
    [ForceUnroll]
    for (uint y = 0u; y < kInputSide; ++y)
        [ForceUnroll]
        for (uint x = 0u; x < kInputSide; ++x)
        {
            const uint2 pixel = tilePixel(tile, x - 1u, y - 1u);
            pixels[y][x] = insideImage(pixel) ? args.source[pixelIndex(pixel) * args.in_blocks + block] : 0.0f;
        }
    transformRows(kInputTransform, pixels, partial);
    transformRows(kInputTransform, partial, inputs);
    [ForceUnroll]
    for (uint i = 0u; i < kProducts; ++i)
        args.destination[i * kStripBlocks + id.x] = inputs[i / kInputSide][i % kInputSide];
}
