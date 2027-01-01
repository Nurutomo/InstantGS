#pragma once
#include "common/contract.h"

#ifdef __cplusplus
namespace igs {
#endif

// Features are blocks of four channels: [y][x][block].
struct MetricArgs
{
	Ptr<float4> source, other, destination;
	uint width, height;
	uint in_blocks, out_blocks, first_weight, first_part;
	uint first_tile, first_row, image_pixels, half_image;  // image_pixels: of all bands, at this size.
};

IGS_CONST uint kPartSide = 8u, kPixelThreads = 64u;

// The 3x3 convolutions are Winograd's F(4x4, 3x3) (Lavin and Gray 2016): a tile of 4x4 pixels is
// A^T [(G g G^T) o (B^T d B)] A of the weights g and the 6x6 pixels d around it; o multiplies element by element.
IGS_CONST uint kTileSide = 4u, kInputSide = 6u, kProducts = kInputSide * kInputSide;
IGS_CONST float kInputTransform[kInputSide][kInputSide] = {  // B^T
	{4, 0, -5, 0, 1, 0}, {0, -4, -4, 1, 1, 0}, {0, 4, -4, -1, 1, 0},
	{0, -2, -1, 2, 1, 0}, {0, 2, -1, -2, 1, 0}, {0, 4, 0, -5, 0, 1}};
IGS_CONST float kOutputTransform[kTileSide][kInputSide] = {  // A^T
	{1, 1, 1, 1, 1, 0}, {0, 1, -1, 2, -2, 0}, {0, 1, 1, 4, 4, 0}, {0, 1, -1, 8, -8, 1}};

// Tiles run in strips, whose transformed values fit the GPU's cache: [product][tile][block], kStripBlocks a product.
IGS_CONST uint kStripBlocks = 1u << 16, kGroupTiles = 64u, kGroupBlocks = 16u;

#ifdef __cplusplus
}
#else
[[vk::binding(0, 0)]] ConstantBuffer<MetricArgs> args;

bool insideImage(uint2 pixel) { return pixel.x < args.width && pixel.y < args.height; }
#endif
