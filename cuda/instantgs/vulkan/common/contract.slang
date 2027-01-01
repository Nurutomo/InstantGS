#pragma once
#include "common/contract.h"
#include "math.slang"

[[vk::binding(0, 0)]] ConstantBuffer<Iteration> it;
static uint g_view = 0u;
uint tileTotal() { return it.views * it.grid_x * it.grid_y; }
float3 cameraCentre() { return float3(it.cams[g_view].campos_x, it.cams[g_view].campos_y, it.cams[g_view].campos_z); }
float2 imageCentre() { return 0.5f * float2(it.last_x, it.last_y); }
float2 gridMax() { return float2(it.off_grid.grid_max_x, it.off_grid.grid_max_y); }
float3 background() { return float3(it.background_x, it.background_y, it.background_z); }

// The driver would fold float -> half -> float away; an xor with a 0 it cannot know stops it. It learns a uniform 0:
// NVIDIA's compiles kernels anew for the values of their uniforms while a window is drawn.
uint opaque(uint bits)
{
    const uint3 group = spirv_asm { result:$$uint3 = OpLoad builtin(WorkgroupId:uint3); };
    return bits ^ group.z;
}
float roundHalf(float x) { return unpackHalf2(opaque(packHalf2(x, 0.0f))).x; }
float3 roundHalf(float3 x) { return float3(unpackHalf2(opaque(packHalf2(x.x, x.y))), roundHalf(x.z)); }

uint pixel2Rows(uint H) { return (H + 1u) >> 1; }
uint splatBits() { return bitWidth(it.splat_cap); }
uint splatOf(uint pair_low) { return pair_low & ((1u << splatBits()) - 1u); }
