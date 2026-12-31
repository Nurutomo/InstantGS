#pragma once

#include "common/contract.h"

// The names of math.cuh, for the texts that both backends read.
#define IGS_DEVICE
#define IGS_UNROLL [unroll]
#define IGS_FORCE_UNROLL [ForceUnroll]
#define IGS_IN(T) T
#define IGS_INOUT(T) inout T
#define IGS_GROUP_BARRIER() GroupMemoryBarrierWithGroupSync()
typealias vec3 = float3;
typealias vec4 = float4;
typealias mat3 = float3x3;

uint3 groupCount() { return spirv_asm { result:$$uint3 = OpLoad builtin(NumWorkgroups:uint3); }; }
uint groupIndex(uint3 gid) { return gid.y * groupCount().x + gid.x; }
void dispatchArgs(RWStructuredBuffer<uint> args, uint word, uint groups)
{
    const uint rows = groups / kDispatchRow + 1u;
    args[word] = blocksFor(groups, rows);
    args[word + 1u] = rows;
    args[word + 2u] = 1u;
}

// What is read or written through these leaves the cache first: nothing needs it again soon.
struct EvictFirst<T> : IArray<T>
{
    StructuredBuffer<T> buffer;
    int getCount() { return buffer.getCount(); }
    __subscript(int i) -> T
    {
        get
        {
            let at = __getStructuredBufferElementPtr(buffer, i);
            return spirv_asm { result:$$T = OpLoad $at Nontemporal; };
        }
    }
}
EvictFirst<T> evictFirst<T>(StructuredBuffer<T> buffer) { return { buffer }; }
T loadEvictFirst<T>(__ref T at) { return spirv_asm { result:$$T = OpLoad &at Nontemporal; }; }
void storeEvictFirst<T>(__ref T at, T value) { spirv_asm { OpStore &at $value Nontemporal; }; }

void subgroupBarrier() { spirv_asm { OpControlBarrier Subgroup Subgroup AcquireRelease|WorkgroupMemory }; }

// Without it the driver may assume that no operand is infinite or NaN.
void setFloatModes()
{
    spirv_asm
    {
        OpCapability SignedZeroInfNanPreserve;
        OpExtension "SPV_KHR_float_controls";
        OpExecutionMode $main SignedZeroInfNanPreserve 32;
    };
}

void setHalfModes()
{
    spirv_asm
    {
        OpCapability RoundingModeRTE;
        OpCapability SignedZeroInfNanPreserve;
        OpExtension "SPV_KHR_float_controls";
        OpExecutionMode $main RoundingModeRTE 16;
        OpExecutionMode $main SignedZeroInfNanPreserve 16;
        OpExecutionMode $main SignedZeroInfNanPreserve 32;
    };
}

// The builtin is slower and leaves the order of the additions to the driver.
float dot(float3 a, float3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
float dot(float4 a, float4 b) { return (a.x * b.x + a.y * b.y) + (a.z * b.z + a.w * b.w); }
half2 bitsHalf2(uint word) { return bit_cast<half2>(word); }
uint half2Bits(half2 pair) { return bit_cast<uint>(pair); }
uint packHalf2(float lo, float hi) { return half2Bits(half2(float2(lo, hi))); }
float2 unpackHalf2(uint w) { return float2(bitsHalf2(w)); }
// NVIDIA's driver gives the minus of a half pair an instruction of the slower half unit.
half2 negated(half2 pair) { return bitsHalf2(half2Bits(pair) ^ 0x80008000u); }

half toHalf(float x) { return half(x); }
half toHalf(int x) { return half(x); }
half2 toHalf2(float x) { return half2(half(x)); }
float toFloat(half x) { return float(x); }
half highHalf(uint bits) { return bitsHalf2(bits).y; }
uint halfBits(half x) { return half2Bits(half2(x, 0.0h)); }

struct ProductHalves { uint low, high; };
uint mulHigh(uint a, uint b)
{
    const ProductHalves product = spirv_asm { result:$$ProductHalves = OpUMulExtended $a $b; };
    return product.high;
}

typealias ViewMatrix = float4[4];
float at(ViewMatrix m, uint i) { return m[i >> 2][i & 3u]; }

uint bitWidth(uint x) { return firstbithigh(x) + 1u; }

float rcpApprox(float x) { return divApprox(1.0f, x); }
// NVIDIA's driver puts a guard for subnormal numbers around a division, none around a root.
float rcpPositive(float x)
{
    const float root = rsqrtApprox(x);
    return root * root;
}

float sqrtApprox(float x) { return sqrt(x); }
float rsqrtApprox(float x) { return rsqrt(x); }
float divApprox(float a, float b) { return a / b; }
float exp2Approx(float x) { return exp2(x); }
float log2Approx(float x) { return log2(x); }

#include "common/math.h"

float3 loadScale<Values : IArray<float>>(Values scaling, uint i)
{
    return float3(scaling[3u * i], scaling[3u * i + 1u], scaling[3u * i + 2u]);
}

groupshared uint s_bounds[6];
struct Bounds
{
    uint3 lo, hi;
    __init() { lo = uint3(0xffffffffu); hi = uint3(0u); }
    [mutating] void add(float3 p)
    {
        [ForceUnroll]
        for (uint c = 0u; c < 3u; ++c)
        {
            const bool nan = isnan(p[c]);
            lo[c] = min(lo[c], nan ? 0u : orderedBits(p[c]));
            hi[c] = max(hi[c], nan ? 0xffffffffu : orderedBits(p[c]));
        }
    }
    [mutating] void reduceWarp()
    {
        lo = WaveActiveMin(lo);
        hi = WaveActiveMax(hi);
    }
    void flush()
    {
        [ForceUnroll]
        for (uint c = 0u; c < 3u; ++c)
        {
            InterlockedMin(s_bounds[c], lo[c]);
            InterlockedMax(s_bounds[3u + c], hi[c]);
        }
    }
};
void clearGroupBounds(uint k) { if (k < 6u) s_bounds[k] = k < 3u ? 0xffffffffu : 0u; }
void flushGroupBounds(uint k, RWStructuredBuffer<uint> bounds, uint first = 0u)
{
    if (k < 3u)
        InterlockedMin(bounds[first + k], s_bounds[k]);
    else if (k < 6u)
        InterlockedMax(bounds[first + k], s_bounds[k]);
}

uint addSat(uint a, uint b) { const uint s = a + b; return s < a ? 0xffffffffu : s; }

groupshared uint s_prefix[256];
groupshared uint s_prefix16[16];
uint groupPrefix(uint k, uint value, out uint total)
{
    s_prefix[k] = value;
    GroupMemoryBarrierWithGroupSync();
    if ((k & 15u) == 0u)
    {
        uint sum = 0u;
        for (uint q = 0u; q < 16u; ++q)
            sum = addSat(sum, s_prefix[k + q]);
        s_prefix16[k >> 4] = sum;
    }
    GroupMemoryBarrierWithGroupSync();
    uint before = 0u;
    total = 0u;
    for (uint q = 0u; q < 16u; ++q)
    {
        if (q == (k >> 4))
            before = total;
        total = addSat(total, s_prefix16[q]);
    }
    for (uint q = k & ~15u; q < k; ++q)
        before = addSat(before, s_prefix[q]);
    GroupMemoryBarrierWithGroupSync();
    return before;
}
uint groupPrefix(uint k, uint value) { uint total; return groupPrefix(k, value, total); }

half2 h2exp2Approx(half2 power) { return exp2(power); }
