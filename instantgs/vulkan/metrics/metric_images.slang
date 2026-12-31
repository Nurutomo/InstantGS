#include "metric_args.h"

[[vk::binding(2, 0)]] StructuredBuffer<uint> image;
[[vk::binding(3, 0)]] StructuredBuffer<uint> target;

// byte / 255 rounded as on the CPU, which a division on the GPU need not be. 0x010101 is 2^24 / 255 rounded down.
float byteValue(uint word, uint at)
{
    const uint byte = word >> 8u * (at % 4u) & 0xffu;
    return (float(byte * 0x010101u) + float(byte) / float(kImageByteMax)) * 0x1p-24f;
}

float2 imageValues(uint at)
{
    const float color = args.half_image != 0u ? saturate(f16tof32(image[at / 2u] >> 16u * (at % 2u) & 0xffffu))
        : byteValue(image[at / 4u], at);
    return float2(color, byteValue(target[at / 4u], at));
}
