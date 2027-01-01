#include "metric_images.slang"

static const float3 kShift = float3(-0.030f, -0.088f, -0.188f), kScale = float3(0.458f, 0.448f, 0.450f);

float4 normalized(float3 color) { return float4((color - kShift) / kScale, 0.0f); }

[shader("compute")]
[numthreads(kPixelThreads, 1, 1)]
void main(uint3 pixel : SV_DispatchThreadID)
{
    if (pixel.x >= args.width)
        return;
    const uint at = pixel.y * args.width + pixel.x, image_at = args.first_row * args.width + at;
    const float2 red = imageValues(image_at), green = imageValues(image_at + args.image_pixels);
    const float2 blue = imageValues(image_at + 2u * args.image_pixels);
    args.destination[at] = normalized(float3(red.x, green.x, blue.x));
    args.other[at] = normalized(float3(red.y, green.y, blue.y));
}
