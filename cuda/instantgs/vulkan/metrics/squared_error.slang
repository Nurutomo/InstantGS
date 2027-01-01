#include "mean_parts.slang"
#include "metric_images.slang"

float pixelValue(uint3 pixel)
{
    const float2 v = imageValues((pixel.z * args.height + pixel.y) * args.width + pixel.x);
    return (v.x - v.y) * (v.x - v.y);
}
