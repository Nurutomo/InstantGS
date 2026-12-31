#pragma once

IGS_DEVICE bool inFrontOfNearPlane(IGS_IN(float3) p_orig, const ViewMatrix view, IGS_INOUT(float3) p_view)
{
	p_view.z = transformPoint4x3Z(p_orig, view);
	if (!(p_view.z > kNearPlane))
		return false;
	const float2 xy = transformPoint4x3XY(p_orig, view);
	p_view.x = xy.x;
	p_view.y = xy.y;
	return true;
}

struct ProjectedCov
{
	vec3 T0, T1, u0, u1;
};

IGS_DEVICE float3 covarianceEntries(const ProjectedCov c)
{
	return {dot(c.u0, c.u0), dot(c.u0, c.u1), dot(c.u1, c.u1)};
}

// Explicit fma: left to the compiler, projection and step may fuse it differently and round to different halves.
IGS_DEVICE float determinant(const float4 cov) { return fma(cov.x, cov.z, -(cov.y * cov.y)); }

IGS_DEVICE float unfilteredDeterminant(const float3 cov) { return fmax(1e-6f, cov.x * cov.z - cov.y * cov.y); }

IGS_DEVICE float2 perspectiveRatios(const float3 t, const float inv_tz) { return {t.x * inv_tz, t.y * inv_tz}; }

IGS_DEVICE float2 clampCovarianceRatios(const float2 ratios, IGS_IN(ViewIntrinsics) intrinsics)
{
	return {fmin(intrinsics.limx, fmax(-intrinsics.limx, ratios.x)),
		fmin(intrinsics.limy, fmax(-intrinsics.limy, ratios.y))};
}

IGS_DEVICE float3 clampCovarianceMean(const float2 ratios, const float z, IGS_IN(ViewIntrinsics) intrinsics)
{
	const float2 clamped = clampCovarianceRatios(ratios, intrinsics);
	return {clamped.x * z, clamped.y * z, z};
}

IGS_DEVICE vec3 projectAxis(const vec3 scale, IGS_IN(mat3) R, const vec3 axis)
{
	return scale * (R[0] * axis.x + R[1] * axis.y + R[2] * axis.z);
}

IGS_DEVICE ProjectedCov projectCov(const float3 t, const float inv_tz, IGS_IN(ViewIntrinsics) intrinsics,
	const vec3 scale, IGS_IN(mat3) R, const ViewMatrix view)
{
	const float focal_x = intrinsics.focal_x, focal_y = intrinsics.focal_y;
	const float J00 = focal_x * inv_tz;
	const float J02 = -(focal_x * t.x) * (inv_tz * inv_tz);
	const float J11 = focal_y * inv_tz;
	const float J12 = -(focal_y * t.y) * (inv_tz * inv_tz);
	const vec3 T0 = vec3(at(view, 0) * J00 + at(view, 2) * J02, at(view, 4) * J00 + at(view, 6) * J02,
		at(view, 8) * J00 + at(view, 10) * J02);
	const vec3 T1 = vec3(at(view, 1) * J11 + at(view, 2) * J12, at(view, 5) * J11 + at(view, 6) * J12,
		at(view, 9) * J11 + at(view, 10) * J12);
	return {T0, T1, projectAxis(scale, R, T0), projectAxis(scale, R, T1)};
}

IGS_DEVICE float4 computeCov2D(const float3 t, const float inv_tz, IGS_IN(ViewIntrinsics) intrinsics,
	const vec3 scale, const vec4 rotation, const ViewMatrix view)
{
	const float3 clamped = clampCovarianceMean(perspectiveRatios(t, inv_tz), t.z, intrinsics);
	const mat3 R = quatToRotation(rotation);
	const float3 cov = covarianceEntries(projectCov(clamped, inv_tz, intrinsics, scale, R, view));

	return {cov.x + kFilterVariance, cov.y, cov.z + kFilterVariance, unfilteredDeterminant(cov)};
}

IGS_DEVICE float2 projectToPixel(const float3 p_view, const float inv_z, IGS_IN(ViewIntrinsics) intrinsics,
	const float2 image_centre)
{
	return {fma(intrinsics.focal_x * p_view.x, inv_z, image_centre.x),
		fma(intrinsics.focal_y * p_view.y, inv_z, image_centre.y)};
}

IGS_CONST float kTransformRounding = 4.0e-6f;
struct BoundingSphere { vec3 centre; float radius; };
IGS_DEVICE BoundingSphere boundingSphere(const vec3 lo, const vec3 hi)
{
	const vec3 size = hi - lo;
	const vec3 furthest = vec3(fmax(abs(lo.x), abs(hi.x)), fmax(abs(lo.y), abs(hi.y)), fmax(abs(lo.z), abs(hi.z)));
	return {0.5f * (lo + hi), kBoundsMargin * 0.5f * sqrtApprox(dot(size, size))
		+ kTransformRounding * sqrtApprox(dot(furthest, furthest))};
}

IGS_CONST float kOffGridMaxCentre = 16777216.0f, kOffGridConditionBound = 256.0f;
// Of the product of the variances: what rounding can take from the determinant of a covariance.
IGS_CONST float kOffGridDeterminantMargin = 1.0f / 500.0f;

IGS_DEVICE bool offTileGridForAnyRotation(const float3 p_view, const float inv_z, const float2 p, const vec3 s,
	const ViewMatrix view, IGS_IN(ViewIntrinsics) intrinsics, IGS_IN(OffGridBounds) bounds, IGS_INOUT(bool) centre_off)
{
	const float gx = bounds.grid_max_x;
	const float gy = bounds.grid_max_y;
	if (p.x >= -kOffGridSlack && p.x < bounds.slack_max_x && p.y >= -kOffGridSlack && p.y < bounds.slack_max_y)
		return false;
	if (!(abs(p.x) < kOffGridMaxCentre && abs(p.y) < kOffGridMaxCentre))
		return false;
	centre_off = true;
	const float smax = fmax(s.x, fmax(s.y, s.z));
	const float2 clamped = clampCovarianceRatios(perspectiveRatios(p_view, inv_z), intrinsics);
	const float ux0 = at(view, 0) - clamped.x * at(view, 2), ux1 = at(view, 4) - clamped.x * at(view, 6),
		ux2 = at(view, 8) - clamped.x * at(view, 10);
	const float uy0 = at(view, 1) - clamped.y * at(view, 2), uy1 = at(view, 5) - clamped.y * at(view, 6),
		uy2 = at(view, 9) - clamped.y * at(view, 10);
	const float jx = intrinsics.focal_x * inv_z;
	const float jy = intrinsics.focal_y * inv_z;
	const float smax_sq = smax * smax * kOffGridVarianceMargin;
	const float bx = jx * jx * (ux0 * ux0 + ux1 * ux1 + ux2 * ux2) * smax_sq + kFilterVariance;
	const float by = jy * jy * (uy0 * uy0 + uy1 * uy1 + uy2 * uy2) * smax_sq + kFilterVariance;
	if (!(bx <= kOffGridMaxVariance && by <= kOffGridMaxVariance))
		return false;
	const float ex = 2.0f * sqrtApprox(bounds.tmax_rotation * bx) + kOffGridSlack;
	const float ey = 2.0f * sqrtApprox(bounds.tmax_rotation * by) + kOffGridSlack;
	return p.x + ex < 0.0f || p.x - ex >= gx || p.y + ey < 0.0f || p.y - ey >= gy;
}

IGS_DEVICE bool offTileGridForCovariance(const float2 p, const float4 cov, const float det,
	IGS_IN(OffGridBounds) bounds)
{
	const float diagonal = cov.x * cov.z;
	if (!(cov.x <= kOffGridMaxVariance && cov.z <= kOffGridMaxVariance && diagonal <= kOffGridConditionBound * det))
		return false;
	const float t = bounds.tmax_covariance * divApprox(det, det - diagonal * kOffGridDeterminantMargin);
	const float ex = sqrtApprox(t * cov.x) + kOffGridSlack;
	const float ey = sqrtApprox(t * cov.z) + kOffGridSlack;
	return p.x + ex < 0.0f || p.x - ex >= bounds.grid_max_x || p.y + ey < 0.0f || p.y - ey >= bounds.grid_max_y;
}

IGS_DEVICE float axisStretch(const vec3 row, const vec3 row_z, const float square_z, const float max_slope)
{
	return sqrtApprox(dot(row, row) + max_slope * (max_slope * square_z + 2.0f * abs(dot(row, row_z))));
}

// True only if every Gaussian of the block would be dropped. Cleared bounds are NaN: every test must fail on them.
IGS_DEVICE bool blockOffTileGrid(const float3 centre, const float radius, const float scale, const ViewMatrix view,
	const AxisLimits x, const AxisLimits y, const float tmax_rotation)
{
	const vec3 row_z = vec3(at(view, 2), at(view, 6), at(view, 10));
	const float square_z = dot(row_z, row_z);
	const float z = transformPoint4x3Z(centre, view), z_reach = radius * sqrtApprox(square_z);
	const float nearest = fmax(z - z_reach, kNearPlane), reach = radius + 2.0f * sqrtApprox(tmax_rotation) * scale;
	const float2 offset = transformPoint4x3XY(centre, view);
	const float stretch_x = axisStretch(vec3(at(view, 0), at(view, 4), at(view, 8)), row_z, square_z, x.max_slope);
	const float stretch_y = axisStretch(vec3(at(view, 1), at(view, 5), at(view, 9)), row_z, square_z, y.max_slope);
	const bool off = abs(offset.x) - x.edge_slope * z > stretch_x * reach
		|| abs(offset.y) - y.edge_slope * z > stretch_y * reach;
	const bool variance_in_range = x.deviation_scale * stretch_x * scale <= nearest
		&& y.deviation_scale * stretch_y * scale <= nearest;
	return z + z_reach < kNearPlane || (off && variance_in_range);
}

// The conic in log2 units is s^2, s w, w^2 + t^2: definite whatever the three round to.
struct ConicCholesky
{
	float s, w, t;
};

IGS_DEVICE float3 conicEntries(const ConicCholesky f) { return {f.s * f.s, f.s * f.w, f.w * f.w + f.t * f.t}; }

IGS_CONST float kCholeskyScale = 0.8493218002880191f;
IGS_DEVICE ConicCholesky conicCholesky(const float4 cov, const float det_inv)
{
	const float a = cov.z * det_inv;
	const float scale = kCholeskyScale * rsqrtApprox(a);
	return {a * scale, -cov.y * det_inv * scale, kCholeskyScale * rsqrtApprox(cov.z)};
}

IGS_DEVICE Mean2DConicOpacity packConicOpacity(const float2 xy, const ConicCholesky f, const float opacity)
{
	return {xy, opaque(packHalf2(f.s, f.w)), opaque(packHalf2(f.t, opacity))};
}

IGS_DEVICE ConicCholesky unpackCholesky(const Mean2DConicOpacity splat)
{
	const float2 sw = unpackHalf2(splat.cholesky_sw);
	return {sw.x, sw.y, unpackHalf2(splat.cholesky_t_opacity).x};
}

IGS_DEVICE float splatOpacity(const Mean2DConicOpacity splat) { return unpackHalf2(splat.cholesky_t_opacity).y; }

struct TileCholeskyTerms
{
	ConicCholesky factor;
	float u, v, opacity_exponent;
};

IGS_DEVICE TileCholeskyTerms tileCholeskyTerms(const float2 xy, const ConicCholesky f, const float2 tile_centre,
	const float opacity_exponent)
{
	const float2 e = {tile_centre.x - xy.x, tile_centre.y - xy.y};
	return {f, fma(f.s, e.x, f.w * e.y), f.t * e.y, opacity_exponent};
}

struct TileCamera
{
	uint32_t cam, tile_x, tile_y;
};

struct TileGrid
{
	Divisor horizontal_blocks, tiles_per_image;
};

IGS_DEVICE TileCamera tileCamera(const uint32_t tile_id, const TileGrid tiles, const bool camera_batch)
{
	TileCamera tile = {0u, 0u, 0u};
	uint32_t local_tile = tile_id;
	if (camera_batch)
		tile.cam = divide(tile_id, tiles.tiles_per_image, local_tile);
	tile.tile_y = divide(local_tile, tiles.horizontal_blocks, tile.tile_x);
	return tile;
}

struct TilePixel
{
	float2 tile_centre;
	bool inside;
	uint32_t state, color, row;
	half lx;
};

IGS_DEVICE TilePixel tilePixel(const TileCamera tile, const uint2 at, const uint32_t W, const uint32_t H,
	const uint32_t plane, const bool training)
{
	const uint2 first = {tile.tile_x * BLOCK_X, tile.tile_y * BLOCK_Y}, pix = {first.x + at.x, first.y + at.y};
	// In front of color_id: Vulkan's driver keeps the order, and the other one is slower.
	const bool inside = pix.x < W && pix.y < H;
	const uint32_t view = training ? tile.cam : 0u;
	const uint32_t color_id = training ? 2u * (W * (pix.y >> 1) + pix.x) + (pix.y & 1u) : W * pix.y + pix.x;
	return {{float(first.x + BLOCK_X / 2), float(first.y + BLOCK_Y / 2)}, inside,
		view * plane + color_id, view * 3u * plane + color_id, at.y * (BLOCK_SIZE / 2),
		toHalf(int(at.x) - BLOCK_X / 2)};
}

IGS_DEVICE uint2 rowCoefficients(IGS_IN(TileCholeskyTerms) a, IGS_IN(TileCholeskyTerms) b, const float ly)
{
	const float v0 = fma(a.factor.t, ly, a.v), v1 = fma(b.factor.t, ly, b.v);
	return {packHalf2(fma(-v0, v0, a.opacity_exponent), fma(-v1, v1, b.opacity_exponent)),
		packHalf2(fma(a.factor.w, ly, a.u), fma(b.factor.w, ly, b.u))};
}

struct Splat2Alpha
{
	half2 power, alpha;
};

IGS_DEVICE Splat2Alpha splat2Alpha(const uint2 coefficients, const uint32_t slope, const half lx)
{
	const half2 dx = {lx, lx}, u = fma(bitsHalf2(slope), dx, bitsHalf2(coefficients.y));
	const half2 power = fma(negated(u), u, bitsHalf2(coefficients.x));
	return {power, h2exp2Approx(power)};
}

// Half pairs stay words: Vulkan's driver would split a half2 behind a branch into two scalars.
struct PixelBlend
{
	uint32_t C_rg, C_bT;
	vec3 total;
	uint32_t last_contributor;
	IGS_DEVICE half T() { return highHalf(C_bT); }
};

IGS_DEVICE PixelBlend startBlend() { return {0u, packHalf2(0.0f, kHalfColorScale), vec3(0.0f), 0u}; }

IGS_DEVICE vec3 blendedColor(IGS_IN(PixelBlend) px, const float T_start)
{
	const float2 rg = unpackHalf2(px.C_rg);
	return px.total + T_start * vec3(rg.x, rg.y, unpackHalf2(px.C_bT).x);
}

IGS_DEVICE void flushColor(IGS_INOUT(PixelBlend) px, const vec3 color)
{
	px.total = color;
	px.C_rg = 0u;
	px.C_bT &= 0xffff0000u;
}

IGS_DEVICE uint2 packBucketState(const uint32_t transmittance, const vec3 color)
{
	return {transmittance | (halfBits(toHalf(color.x)) << 16), packHalf2(color.y, color.z)};
}

struct BucketState { half T, color[3]; };
IGS_DEVICE BucketState unpackBucketState(const uint2 state)
{
	const half2 first = bitsHalf2(state.x), second = bitsHalf2(state.y);
	return {first.x, {first.y, second.x, second.y}};
}

IGS_DEVICE void addEarlierColorToBucketStates(const RWStructuredBuffer<uint2> sampled_T_ar,
	const uint32_t slot_begin, const uint32_t slot_end, const uint32_t local_pixel_id, const vec3 before)
{
	IGS_CONST uint32_t kStatesAtOnce = 4u;
	for (uint32_t first = slot_begin; first < slot_end; first += kStatesAtOnce)
	{
		uint2 packed[kStatesAtOnce];
		IGS_FORCE_UNROLL
		for (uint32_t i = 0u; i < kStatesAtOnce; ++i)
			if (first + i < slot_end)
				packed[i] = sampled_T_ar[(first + i) * BLOCK_SIZE + bucketStateIndex(local_pixel_id)];
		IGS_FORCE_UNROLL
		for (uint32_t i = 0u; i < kStatesAtOnce; ++i)
			if (first + i < slot_end)
			{
				const BucketState state = unpackBucketState(packed[i]);
				sampled_T_ar[(first + i) * BLOCK_SIZE + bucketStateIndex(local_pixel_id)] = packBucketState(
					halfBits(state.T), vec3(toFloat(state.color[0]), toFloat(state.color[1]), toFloat(state.color[2]))
						+ before);
			}
	}
}

IGS_CONST float kMaxAlpha = (kInverseMinAlpha - 1.0f) / kInverseMinAlpha;
IGS_DEVICE float opacityExponent(const float opacity) { return log2Approx(fmin(opacity, kMaxAlpha)); }

IGS_DEVICE uint32_t packContributor(const uint32_t last, const half transmittance)
{
	return min(last, kContributorMask) | (halfBits(transmittance) << kContributorBits);
}

IGS_CONST uint32_t kPartTile = 0x3fffffffu, kLocalReady = 0x40000000u, kColorReady = 0x80000000u;
IGS_CONST uint32_t kTileSplitStopped = 0x80000000u;
struct TileSplitSums
{
	vec3 color;
	uint32_t last;
	half T;
	bool stopped;
};
IGS_DEVICE void addTileSplit(IGS_INOUT(TileSplitSums) sums, const uint32_t last_word, const half T_part, const vec3 own)
{
	sums.last = max(sums.last, last_word & ~kTileSplitStopped);
	sums.color += own;
	sums.stopped = (last_word & kTileSplitStopped) != 0u;
	sums.T = T_part;
}

IGS_CONST float kStopTransmittance = kHalfColorScale / 8192.0f;
IGS_DEVICE half stopThreshold(const float T_start)
{
	return toHalf(T_start > 0.0f ? fmin(divApprox(kStopTransmittance, T_start), kHalfMaxFinite) : kHalfMaxFinite);
}
