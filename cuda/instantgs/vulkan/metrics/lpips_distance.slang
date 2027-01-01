#include "mean_parts.slang"

[[vk::binding(2, 0)]] StructuredBuffer<float4> weights;

static const float kNormFloor = 1e-10f;

float pixelValue(uint3 pixel)
{
    const uint at = (pixel.y * args.width + pixel.x) * args.in_blocks;
    const Ptr<float4> x = args.source + at, y = args.other + at;
    float2 squares = 0.0f;
    for (uint i = 0u; i < args.in_blocks; ++i)
        squares += float2(dot(x[i], x[i]), dot(y[i], y[i]));
    const float2 norms = sqrt(squares) + kNormFloor;
    float sum = 0.0f;
    for (uint i = 0u; i < args.in_blocks; ++i)
    {
        const float4 difference = x[i] / norms.x - y[i] / norms.y;
        sum += dot(weights[args.first_weight + i], difference * difference);
    }
    return sum;
}
