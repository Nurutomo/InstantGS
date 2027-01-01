// std140 and C++ lay a block alike while a record in it, and the member behind, start a row of 16 bytes: IGS_ROW.
#pragma once

#include "common/constants.h"

#ifdef __cplusplus
#include <cstdint>
namespace igs {
typedef uint32_t uint;
template <class T>
using Ptr = uint64_t;
struct alignas(16) float4 { float x, y, z, w; };
#define IGS_ROW alignas(16)
#else
#define IGS_ROW
#endif

IGS_CONST uint kDispatchRow = 65535u;
IGS_CONST uint kRing = 17u;

IGS_CONST uint kRecordThreads = 128u;

IGS_CONST uint kShRestBlockWords = kExponentBlockGaussians / 4 * kShRestRows;
IGS_CONST uint kShMomentExponentWords = kShRestCoefficients + 1;

IGS_CONST uint FLAG_ABS_GRAD = 1u;
IGS_CONST uint FLAG_FREQ_STATS = 2u;
IGS_CONST uint FLAG_SPARSE = 4u;

struct View
{
	float4 view[4];
	float campos_x, campos_y, campos_z;
	IGS_ROW ViewIntrinsics intrinsics;
	float inv_focal_x, inv_focal_y;
	uint freq_seed0, freq_seed1;
	IGS_ROW AxisLimits limits_x;
	IGS_ROW AxisLimits limits_y;
	// gt: address of the ground truth, or of the output image of a render.
	IGS_ROW uint gt_lo; uint gt_hi, map_lo, map_hi;
};

struct Iteration
{
	uint W, H, grid_x, grid_y;
	uint P, sh_degree, views, flags;
	uint depth_bits, tile_cap, splat_cap, bucket_cap;
	uint light_pairs, heavy_pairs, pair_slot, pairs_per_tile_split;
	IGS_ROW OffGridBounds off_grid;
	IGS_ROW float last_x; float last_y, depth_scale, compact_box_mult;
	float background_x, background_y, background_z, pair_inv_scale;
	IGS_ROW LossWeights loss;
	IGS_ROW AdamValues adam;
	IGS_ROW FreqSettings freq;
	IGS_ROW float probe_grad_scale; uint freq_transmittance_gate, strip_rows;
	uint pair_cap, large_cap, views_reciprocal, strips_x_reciprocal;
	uint tiles_per_image_reciprocal, horizontal_blocks_reciprocal;
	View cams[kMaxBatchViews];
};

inline uint blocksFor(uint items, uint per) { return items / per + (items % per != 0u ? 1u : 0u); }

#ifdef __cplusplus
inline void setAddress(uint& lo, uint& hi, uint64_t address) { lo = (uint)address; hi = (uint)(address >> 32); }
}
#endif
