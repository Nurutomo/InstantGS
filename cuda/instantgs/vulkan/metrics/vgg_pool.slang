#include "metric_args.h"

[shader("compute")]
[numthreads(kPixelThreads, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    const uint blocks = args.in_blocks, stride = args.width * blocks, out_stride = args.width / 2u * blocks;
    if (id.x >= out_stride)
        return;
    const uint x = id.x / blocks, block = id.x % blocks;
    const Ptr<float4> corner = args.source + 2u * id.y * stride + 2u * x * blocks + block;
    args.destination[id.y * out_stride + id.x] =
        max(max(corner[0], corner[blocks]), max(corner[stride], corner[stride + blocks]));
}
