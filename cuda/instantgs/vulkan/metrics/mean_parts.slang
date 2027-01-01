#include "metric_args.h"

[[vk::binding(1, 0)]] RWStructuredBuffer<float> parts;

groupshared float values[kPartSide * kPartSide];

[shader("compute")]
[numthreads(kPartSide, kPartSide, 1)]
void main(uint3 gid : SV_GroupID, uint3 pixel : SV_DispatchThreadID, uint tid : SV_GroupIndex)
{
    values[tid] = insideImage(pixel.xy) ? pixelValue(pixel) : 0.0f;
    GroupMemoryBarrierWithGroupSync();
    if (tid != 0u)
        return;
    float sum = 0.0f;
    for (uint i = 0u; i < kPartSide * kPartSide; ++i)
        sum += values[i];
    const uint columns = blocksFor(args.width, kPartSide), rows = blocksFor(args.height, kPartSide);
    const uint part = (gid.z * rows + gid.y) * columns + gid.x;
    parts[args.first_part + part] = sum / float(args.image_pixels);
}
