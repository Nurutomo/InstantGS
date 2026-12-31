#pragma once

IGS_DEVICE uint32_t encodePackedSortDepth(const float depth, const int depth_bits, const float depth_scale)
{
	const uint32_t max_depth_key = (1u << depth_bits) - 1u;
	const float q = divApprox(depth, depth + depth_scale);
	return min(uint32_t(q * float(1u << depth_bits)), max_depth_key);
}

struct TileWalkGeometry
{
	bool valid;
	bool along_y;
	float slope, curvature, square;
	float2 lo, hi;
	float u_at_v_lo, u_at_v_hi;
	int2 rect_lo, rect_hi;
	int2 cut_lo, cut_hi;
};

IGS_DEVICE float2 computeEllipseIntersection(IGS_IN(TileWalkGeometry) g, const float2 p, const float u_line)
{
	const float h = u_line - (g.along_y ? p.y : p.x);
	// A tile edge at a rounded projection limit can lie just beyond tangency.
	const float root = sqrtApprox(fmax(0.0f, g.curvature * h * h + g.square));
	const float centre = (g.along_y ? p.x : p.y) - g.slope * h;
	return { centre - root, centre + root };
}

IGS_DEVICE int2 sliceTiles(IGS_IN(TileWalkGeometry) g, const float u0, const float u1, const float2 lower,
	const float2 upper, const float inv_tile_v, const int2 rect_lo, const int2 rect_hi)
{
	const bool holds_v_lo = u0 <= g.u_at_v_lo && g.u_at_v_lo < u1;
	const float v_lo = holds_v_lo ? g.lo.y : fmin(lower.x, upper.x);
	const bool holds_v_hi = u0 <= g.u_at_v_hi && g.u_at_v_hi < u1;
	const float v_hi = holds_v_hi ? g.hi.y : fmax(lower.y, upper.y);
	return { max(rect_lo.y, min(rect_hi.y, int(v_lo * inv_tile_v))),
		min(rect_hi.y, max(rect_lo.y, int(v_hi * inv_tile_v + 1.0f))) };
}

IGS_DEVICE uint32_t walkTileId(const bool along_y, const uint32_t u, const uint32_t v, const uint32_t grid_x)
{
	return along_y ? u * grid_x + v : v * grid_x + u;
}

IGS_DEVICE uint32_t tileOfBit(const uint32_t bit, const uint32_t walk_extent, const uint32_t grid_x)
{
	const uint32_t extent = walk_extent >> 1;
	const uint32_t row = uint32_t((float(bit) + 0.5f) * rcpPositive(float(extent)));
	return walkTileId((walk_extent & 1u) != 0u, row, bit - row * extent, grid_x);
}

IGS_DEVICE float2 firstSpan(IGS_IN(TileWalkGeometry) g, const float2 p, const float u)
{
	float2 span = {g.hi.y, g.lo.y};
	if (g.lo.x <= u)
		span = computeEllipseIntersection(g, p, u);
	return span;
}

IGS_DEVICE float2 upperSpan(IGS_IN(TileWalkGeometry) g, const float2 p, const int first, const int u)
{
	const float tile_u = g.along_y ? float(BLOCK_Y) : float(BLOCK_X);
	const float inv_tile_u = g.along_y ? 1.0f / float(BLOCK_Y) : 1.0f / float(BLOCK_X);
	const int line = min(u + 1, int(g.hi.x * inv_tile_u));
	float2 span = {g.hi.y, g.lo.y};
	if (line > first)
		span = computeEllipseIntersection(g, p, float(line) * tile_u);
	return span;
}

IGS_DEVICE int2 sliceSpan(IGS_IN(TileWalkGeometry) g, const float2 p, const int2 rect_lo, const int2 rect_hi,
	const int u)
{
	const float tile_u = g.along_y ? float(BLOCK_Y) : float(BLOCK_X);
	const float inv_tile_v = g.along_y ? 1.0f / float(BLOCK_X) : 1.0f / float(BLOCK_Y);
	const float u0 = float(u) * tile_u;
	const float2 lower = u == rect_lo.x ? firstSpan(g, p, u0) : upperSpan(g, p, rect_lo.x, u - 1);
	return sliceTiles(g, u0, u0 + tile_u, lower, upperSpan(g, p, rect_lo.x, u), inv_tile_v, rect_lo, rect_hi);
}

IGS_DEVICE int2 swapIf(const bool swap, const int2 v) { return {swap ? v.y : v.x, swap ? v.x : v.y}; }
IGS_DEVICE float2 swapIf(const bool swap, const float2 v) { return {swap ? v.y : v.x, swap ? v.x : v.y}; }

IGS_CONST float kCutoffMarginBase = 0.0625f, kCutoffMarginTerms = 1.0f / 262144.0f;
IGS_DEVICE TileWalkGeometry prepareTileWalk(IGS_IN(Mean2DConicOpacity) mean2D_conic_opacity, const float2 grid_max,
	const float compact_box_mult, const float2 last_pixel)
{
	TileWalkGeometry g;
	g.valid = false;
	const float2 p = mean2D_conic_opacity.xy;
	const ConicCholesky f = unpackCholesky(mean2D_conic_opacity);
	const float3 conic = conicEntries(f);
	const float det = (f.s * f.t) * (f.s * f.t);
	const float t_full = log2Approx(splatOpacity(mean2D_conic_opacity) * kInverseMinAlpha);
	const float t = compact_box_mult * t_full;
	if (!(t >= 0.0f))
		return g;

	const float inv_det = rcpApprox(det);
	const float scale = t * inv_det;
	const float2 radius = { sqrtApprox(scale * conic.z), sqrtApprox(scale * conic.x) };
	const float2 lo = { p.x - radius.x, p.y - radius.y };
	const float2 hi = { p.x + radius.x, p.y + radius.y };
	const float2 end = { fmin(hi.x, last_pixel.x) / BLOCK_X + 1.0f, fmin(hi.y, last_pixel.y) / BLOCK_Y + 1.0f };

	// Behind this test every coordinate below fits an integer.
	if (!(lo.x < grid_max.x && lo.y < grid_max.y && end.x >= 1.0f && end.y >= 1.0f))
		return g;
	const int2 rect_lo = { int(fmax(lo.x, 0.0f) / BLOCK_X), int(fmax(lo.y, 0.0f) / BLOCK_Y) };
	const int2 rect_hi = { int(end.x), int(end.y) };

	const float cut_t = t_full + kCutoffMarginBase + kCutoffMarginTerms * (256.0f * conic.x + 64.0f * conic.z);
	const float half_x = sqrtApprox(cut_t * conic.z * inv_det);
	const float half_y = sqrtApprox(cut_t * conic.x * inv_det);
	const int2 pix_min = { int(ceil(fmax(p.x - half_x, 0.0f))), int(ceil(fmax(p.y - half_y, 0.0f))) };
	const int2 pix_max = { int(floor(fmin(p.x + half_x, last_pixel.x))), int(floor(fmin(p.y + half_y, last_pixel.y))) };
	static_assert(BLOCK_X == 1 << 4 && BLOCK_Y == 1 << 3, "tile shifts are log2 of the tile size");
	const int2 cut_lo = { max(rect_lo.x, pix_min.x >> 4), max(rect_lo.y, pix_min.y >> 3) };
	int2 cut_hi = { min(rect_hi.x, (pix_max.x >> 4) + 1), min(rect_hi.y, (pix_max.y >> 3) + 1) };
	if (pix_min.x > pix_max.x || pix_min.y > pix_max.y)
		cut_hi.x = cut_lo.x;

	const bool along_y = rect_hi.y - rect_lo.y < rect_hi.x - rect_lo.x;
	// At each v extremum the u derivative vanishes, so a_u * du + b * dv = 0.
	const float u = along_y ? p.y : p.x;
	const float radius_v = along_y ? radius.x : radius.y;
	const float inv_a_u = rcpApprox(along_y ? conic.z : conic.x);
	const float inv_a_v = rcpApprox(along_y ? conic.x : conic.z);
	const float shift = conic.y * radius_v * inv_a_u;
	g.along_y = along_y;
	g.slope = conic.y * inv_a_v;
	g.curvature = -det * inv_a_v * inv_a_v;
	g.square = t * inv_a_v;
	g.lo = swapIf(along_y, lo);
	g.hi = swapIf(along_y, hi);
	g.u_at_v_lo = u + shift;
	g.u_at_v_hi = u - shift;
	g.rect_lo = swapIf(along_y, rect_lo);
	g.rect_hi = swapIf(along_y, rect_hi);
	g.cut_lo = swapIf(along_y, cut_lo);
	g.cut_hi = swapIf(along_y, cut_hi);
	g.valid = true;
	return g;
}

// The tiles of the cut rectangle that the splat touches, slice by slice. Holds for at most kLargeSplatTiles tiles.
IGS_DEVICE TileMask walkMask(IGS_IN(TileWalkGeometry) g, const float2 p)
{
	const int2 rect_lo = g.cut_lo, rect_hi = g.cut_hi;
	const float tile_u = g.along_y ? float(BLOCK_Y) : float(BLOCK_X);
	const float inv_tile_v = g.along_y ? 1.0f / float(BLOCK_X) : 1.0f / float(BLOCK_Y);
	const int extent = rect_hi.y - rect_lo.y;
	float u0 = float(rect_lo.x) * tile_u;
	float2 lower = firstSpan(g, p, u0);
	float2 upper = {g.hi.y, g.lo.y};
	TileMask mask = TileMask(0u);
	int bit_base = -rect_lo.y;
	for (int u = rect_lo.x; u < rect_hi.x; ++u)
	{
		const float u1 = u0 + tile_u;
		if (u1 <= g.hi.x)
			upper = computeEllipseIntersection(g, p, u1);
		const int2 tiles = sliceTiles(g, u0, u1, lower, upper, inv_tile_v, rect_lo, rect_hi);
		if (tiles.y > tiles.x)
			addTiles(mask, tiles, bit_base);
		bit_base += extent;
		lower = upper;
		u0 = u1;
	}
	return mask;
}

IGS_DEVICE bool rectangleTouched(IGS_IN(TileWalkGeometry) g, const float2 p)
{
	for (int u = g.rect_lo.x; u < g.rect_hi.x; ++u)
	{
		const int2 tiles = sliceSpan(g, p, g.rect_lo, g.rect_hi, u);
		if (tiles.y > tiles.x)
			return true;
	}
	return false;
}

// The tiles that a splat touches: bits of `mask`, slice by slice, from tile `first` on.
// `extent`: twice the tiles of a slice, plus 1 if the walk goes along y.
struct TileWalk
{
	TileMask mask = TileMask(0u);
	uint32_t first, extent, depth_key, large_parts = 0u;
};

IGS_CONST int kLargePartTiles = 256;
IGS_DEVICE bool walkTiles(IGS_IN(TileWalkGeometry) g, const float2 p, const float depth,
	const int depth_bits, const float depth_scale, const uint32_t first_tile, const uint32_t grid_x,
	const bool whole_rectangle, IGS_INOUT(TileWalk) walk)
{
	const int2 extent = {g.cut_hi.x - g.cut_lo.x, g.cut_hi.y - g.cut_lo.y};
	const int cut_tiles = extent.x > 0 && extent.y > 0 ? extent.x * extent.y : 0;
	const bool large = cut_tiles > kLargeSplatTiles;
	const TileMask mask = large ? TileMask(0u) : walkMask(g, p);
	if (isEmpty(mask) && (whole_rectangle ? !rectangleTouched(g, p) : !large))
		return false;
	walk.depth_key = encodePackedSortDepth(depth, depth_bits, depth_scale);
	walk.mask = mask;
	walk.first = walkTileId(g.along_y, g.cut_lo.x, g.cut_lo.y, grid_x) + first_tile;
	walk.extent = uint32_t(extent.y) << 1 | uint32_t(g.along_y);
	if (large)
		walk.large_parts = uint32_t(blocksFor(cut_tiles, kLargePartTiles));
	return true;
}

IGS_DEVICE uint32_t nthBit(const uint2 mask, uint32_t k)
{
	const uint32_t low_bits = countbits(mask.x);
	const bool upper = k >= low_bits;
	uint32_t bits = upper ? mask.y : mask.x, place = upper ? 32u : 0u;
	k -= upper ? low_bits : 0u;
	IGS_UNROLL
	for (uint32_t half_width = 16u; half_width != 0u; half_width >>= 1)
	{
		const uint32_t low = countbits(bits & ((1u << half_width) - 1u));
		const bool above = k >= low;
		k -= above ? low : 0u;
		bits >>= above ? half_width : 0u;
		place += above ? half_width : 0u;
	}
	return place;
}
