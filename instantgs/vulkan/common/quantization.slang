#pragma once
#include "math.slang"

uint magnitudeBits(float x) { return asuint(x) & 0x7fffffffu; }

int signedByte(uint word, uint byte) { return int(word << (24u - 8u * byte)) >> 24; }

// A code shifted by 7 bits is a half 2^kCodeShift too small, also below the normal range, so every step is exact.
static const int kCodeShift = 8;
float4 dequantizeWord(uint word)
{
    uint even = (word & 0x00ff00ffu) << 7, odd = (word & 0xff00ff00u) >> 1;
    even += even & 0x40004000u;
    odd += odd & 0x40004000u;
    const float2 x = float2(bitsHalf2(even)), y = float2(bitsHalf2(odd));
    return float4(x.x, y.x, x.y, y.y);
}

// The way back: rounded to halves, then at bit 7, ties to even, where 1 of 256 values gets the code beside its nearest.
// The codes move up to their signs, into the high bytes of the pair.
uint highCodesRne(float x, float y)
{
    const uint pair = packHalf2(x, y), rounded = pair + 0x003f003fu + ((pair >> 7) & 0x00010001u);
    return rounded + (rounded & 0x3f803f80u);
}
uint quantizePairRne(float x, float y)
{
    const uint codes = highCodesRne(x, y);
    return ((codes >> 8) & 0xffu) | ((codes >> 16) & 0xff00u);
}
uint quantizeRgbRne(float3 v)
{
    return ((highCodesRne(v.x, v.z) >> 8) & 0x00ff00ffu) | (highCodesRne(v.y, 0.0f) & 0xff00u);
}

#include "common/quantization.h"

uint4 magnitudeBits(RgbMoments s) { return uint4(asuint(s.m1) & 0x7fffffffu, asuint(s.root)); }
