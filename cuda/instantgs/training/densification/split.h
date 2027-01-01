#pragma once

struct AxisCells { uint32_t cells[kProbeAxisCells]; };
IGS_DEVICE AxisCells axisCells(const uint32_t children) { return {{children >> 1, children & 1u, children >> 1}}; }
IGS_DEVICE bool probeKept(const uint32_t keep_bits, const int cell) { return ((keep_bits >> cell) & 1u) != 0u; }

IGS_DEVICE uint32_t keptChildCount(const uint32_t keep_bits, const uint3 k)
{
	const AxisCells x = axisCells(k.x), y = axisCells(k.y), z = axisCells(k.z);
	uint32_t kept = 0u;
	IGS_UNROLL
	for (int id = 0; id < kProbeCells; ++id)
		if (probeKept(keep_bits, id))
			kept += x.cells[probeCellX(id)] * y.cells[probeCellY(id)] * z.cells[probeCellZ(id)];
	return kept;
}

IGS_DEVICE bool gridFits(const uint3 k)
{
	const uint32_t most = uint32_t(kSplitKMax);
	return k.x < most && k.y < most && k.z < most && k.x * k.y <= 0x7fffffffu / k.z;
}

IGS_DEVICE uint32_t childCount(const uint32_t keep_bits, const uint3 k, const bool probes)
{
	if (!gridFits(k))
		return 0u;
	return probes ? keptChildCount(keep_bits, k) : k.x * k.y * k.z;
}

IGS_DEVICE uint3 gridCell(const uint3 k, const uint32_t child)
{
	return {child / (k.y * k.z), (child / k.z) % k.y, child % k.z};
}

IGS_DEVICE uint3 keptCell(const uint32_t keep_bits, const uint3 k, const uint32_t child)
{
	const AxisCells x = axisCells(k.x), y = axisCells(k.y), z = axisCells(k.z);
	uint32_t line[kProbePlaneCells], slab[kProbeAxisCells];
	IGS_UNROLL
	for (int cx = 0; cx < kProbeAxisCells; ++cx)
	{
		slab[cx] = 0u;
		IGS_UNROLL
		for (int cy = 0; cy < kProbeAxisCells; ++cy)
		{
			uint32_t kept = 0u;
			IGS_UNROLL
			for (int cz = 0; cz < kProbeAxisCells; ++cz)
				if (probeKept(keep_bits, kProbePlaneCells * cx + kProbeAxisCells * cy + cz))
					kept += z.cells[cz];
			line[kProbeAxisCells * cx + cy] = kept;
			slab[cx] += kept * y.cells[cy];
		}
	}
	uint32_t r = child, ix = 0u, iy = 0u, iz = 0u;
	int cx = 0, cy = 0, cz = 0;
	while (r >= x.cells[cx] * slab[cx])
	{
		r -= x.cells[cx] * slab[cx];
		ix += x.cells[cx];
		++cx;
	}
	ix += r / slab[cx];
	r %= slab[cx];
	while (r >= y.cells[cy] * line[kProbeAxisCells * cx + cy])
	{
		r -= y.cells[cy] * line[kProbeAxisCells * cx + cy];
		iy += y.cells[cy];
		++cy;
	}
	iy += r / line[kProbeAxisCells * cx + cy];
	r %= line[kProbeAxisCells * cx + cy];
	for (;;)
	{
		const bool kept = probeKept(keep_bits, kProbePlaneCells * cx + kProbeAxisCells * cy + cz);
		const uint32_t width = kept ? z.cells[cz] : 0u;
		if (r < width)
			break;
		r -= width;
		iz += z.cells[cz];
		++cz;
	}
	return {ix, iy, iz + r};
}

IGS_DEVICE float3 offsetSplitCentre(const float3 parent, IGS_IN(mat3) R, const float lx, const float ly, const float lz)
{
	return {parent.x + (R[0].x * lx + R[0].y * ly + R[0].z * lz), parent.y + (R[1].x * lx + R[1].y * ly + R[1].z * lz),
		parent.z + (R[2].x * lx + R[2].y * ly + R[2].z * lz)};
}

IGS_CONST float kSqrt12 = 3.4641016151377544f;
IGS_DEVICE float splitOffset(const uint32_t cell, const uint32_t k, const float raw_scale)
{
	const float g = float(cell) - float(k - 1u) * 0.5f;
	return kSqrt12 * g * divApprox(expApprox(raw_scale), float(k));
}

IGS_DEVICE vec3 splitChildScale(const vec3 raw, const uint3 k, const float power)
{
	return raw - power * vec3(logApprox(float(k.x)), logApprox(float(k.y)), logApprox(float(k.z)));
}

IGS_DEVICE int longAxis(const vec3 raw_scale)
{
	const int axis = raw_scale.y > raw_scale.x ? 1 : 0;
	return raw_scale.z > (axis == 1 ? raw_scale.y : raw_scale.x) ? 2 : axis;
}

IGS_DEVICE vec3 longAxisChildScale(const vec3 raw, const int axis, const float log_long, const float log_other)
{
	return raw + vec3(axis == 0 ? log_long : log_other, axis == 1 ? log_long : log_other,
		axis == 2 ? log_long : log_other);
}

IGS_DEVICE float contracted(const float position, const float centre, const float inv_extent)
{
	const float offset = (position - centre) * inv_extent;
	return fma(0.5f * offset, rcpApprox(1.0f + abs(offset)), 0.5f);
}
