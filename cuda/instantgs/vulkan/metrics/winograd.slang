#include "metric_args.h"

// The transpose of transform * tile. Twice, it is transform * tile * transpose(transform).
void transformRows<let ROWS : int, let COLUMNS : int>(float transform[ROWS][kInputSide],
    float4 tile[kInputSide][COLUMNS], out float4 result[COLUMNS][ROWS])
{
    result = {};
    [ForceUnroll]
    for (int y = 0; y < ROWS; ++y)
        [ForceUnroll]
        for (int x = 0; x < COLUMNS; ++x)
            [ForceUnroll]
            for (int k = 0; k < int(kInputSide); ++k)
                result[x][y] = fma(float4(transform[y][k]), tile[k][x], result[x][y]);
}

// The pixel x, y of a tile. A -1 wraps around at the image's edge, so insideImage refuses it.
uint2 tilePixel(uint tile, uint x, uint y)
{
    const uint columns = blocksFor(args.width, kTileSide);
    return uint2(tile % columns, tile / columns) * kTileSide + uint2(x, y);
}

uint pixelIndex(uint2 pixel) { return pixel.y * args.width + pixel.x; }
