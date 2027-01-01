#pragma once

IGS_DEVICE float2 hashNormal2(const uint32_t seed_hash0, const uint32_t seed_hash1, const uint32_t idx)
{
	const float u1 = 1.0f - hashUniform(pcgHash(idx ^ seed_hash0));
	const float r = sqrtApprox(-2.0f * logApprox(u1));
	// From -pi to pi: Vulkan promises sin and cos to be precise only there.
	float sin_a, cos_a;
	sincos(6.2831853071795864f * (hashUniform(pcgHash(idx ^ seed_hash1)) - 0.5f), sin_a, cos_a);
	return {-r * cos_a, -r * sin_a};
}

// A tap outside of the image is its first pixel with weight 0: no branch holds the loads of the other taps up.
IGS_DEVICE void zeroPaddedBilinearTap(const float x, const float y, const int W, const int H, const int n,
	IGS_INOUT(int) xx, IGS_INOUT(int) yy, IGS_INOUT(float) weight)
{
	const int dx = n & 1, dy = n >> 1;
	const float fx0 = floor(x), fy0 = floor(y);
	const float wx1 = x - fx0, wy1 = y - fy0;
	const int x0 = int(fx0), y0 = int(fy0);
	const bool inside = x0 >= -dx && x0 < W - dx && y0 >= -dy && y0 < H - dy;
	xx = inside ? x0 + dx : 0;
	yy = inside ? y0 + dy : 0;
	weight = inside ? (dy != 0 ? wy1 : 1.0f - wy1) * (dx != 0 ? wx1 : 1.0f - wx1) : 0.0f;
}

IGS_DEVICE float sampleFrequency(const Ptr<half> map, const float px, const float py, const int W, const int H)
{
	float frequency = 0.0f;
	IGS_FORCE_UNROLL
	for (int n = 0; n < 4; ++n)
	{
		int xx = 0, yy = 0;
		float w = 0.0f;
		zeroPaddedBilinearTap(px, py, W, H, n, xx, yy, w);
		frequency += w * toFloat(map[yy * W + xx]);
	}
	return frequency + 1e-5f;
}

struct ProjectionJacobian
{
	float J00, J02, J11, J12;
};

IGS_DEVICE ProjectionJacobian projectionJacobian(IGS_IN(ViewIntrinsics) cam, const float x_z, const float y_z,
	const float inv_z)
{
	const float J00 = cam.focal_x * inv_z, J11 = cam.focal_y * inv_z;
	return {J00, -J00 * fmin(cam.limx, fmax(-cam.limx, x_z)), J11, -J11 * fmin(cam.limy, fmax(-cam.limy, y_z))};
}

IGS_DEVICE float projectedAxisLengthSq(const float axx, const float axy, const float axz, IGS_IN(ProjectionJacobian) J)
{
	const float u = J.J00 * axx + J.J02 * axz;
	const float v = J.J11 * axy + J.J12 * axz;
	return u * u + v * v + 1e-8f;
}

IGS_DEVICE vec3 projectedAxesLengthSq(IGS_IN(mat3) Rt, const vec3 scale, IGS_IN(ProjectionJacobian) J)
{
	return vec3(projectedAxisLengthSq(Rt[0].x * scale.x, Rt[1].x * scale.x, Rt[2].x * scale.x, J),
		projectedAxisLengthSq(Rt[0].y * scale.y, Rt[1].y * scale.y, Rt[2].y * scale.y, J),
		projectedAxisLengthSq(Rt[0].z * scale.z, Rt[1].z * scale.z, Rt[2].z * scale.z, J));
}

IGS_DEVICE float largestEta(const vec3 axes_length_sq, const float inv_wavelength_min)
{
	return sqrtApprox(fmax(axes_length_sq.x, fmax(axes_length_sq.y, axes_length_sq.z))) * inv_wavelength_min;
}

IGS_DEVICE int axisSplits(const float axis_length_sq, const float inv_wavelength_min)
{
	const float eta = sqrtApprox(axis_length_sq) * inv_wavelength_min;
	return min(int(ceil(sqrtApprox(fmax(eta, 1.0f)))), kSplitKMax);
}

IGS_DEVICE void countView(IGS_INOUT(FreqStats) stats, const vec3 axes_length_sq, const float inv_wavelength_min,
	IGS_IN(FreqSettings) freq)
{
	++stats.accum_view_count;
	IGS_FORCE_UNROLL
	for (int j = 0; j < 3; ++j)
		stats.split_k[j] = max(int(stats.split_k[j]), axisSplits(axes_length_sq[j], inv_wavelength_min));
	const float eta_max = largestEta(axes_length_sq, inv_wavelength_min);
	if (eta_max > freq.eta_high_threshold)
		++stats.eta_high_count;
	else if (eta_max <= freq.eta_low_threshold)
		++stats.eta_low_count;
}

IGS_DEVICE mat3 viewRotation(const ViewMatrix m, IGS_IN(mat3) R)
{
	mat3 Rt;
	IGS_UNROLL
	for (int i = 0; i < 3; ++i)
		IGS_UNROLL
		for (int j = 0; j < 3; ++j)
			Rt[i][j] = at(m, i) * R[0][j] + at(m, 4 + i) * R[1][j] + at(m, 8 + i) * R[2][j];
	return Rt;
}

IGS_CONST float kMinimumPivot = 1e-6f;

IGS_DEVICE float2 splatSample(const float2 mean2D, const float cov_xx, const float cov_xy, const float cov_yy,
	const float2 eps)
{
	const float L11 = sqrtApprox(fmax(cov_xx, kMinimumPivot));
	const float L21 = divApprox(cov_xy, L11);
	const float L22 = sqrtApprox(fmax(cov_yy - L21 * L21, kMinimumPivot));
	return {L11 * eps.x + mean2D.x, mean2D.y + (L21 * eps.x + L22 * eps.y)};
}

struct ProbePoint { float px, py, x_z, y_z, inv_z; bool visible; };
IGS_DEVICE ProbePoint probePoint(IGS_IN(ViewIntrinsics) cam, const vec3 centre, IGS_IN(mat3) Rt, const vec3 scale,
	const int cell, const float probe_radius, const float cx, const float cy, const int W, const int H)
{
	const float lx = float(probeCellX(cell) - 1) * probe_radius * scale.x;
	const float ly = float(probeCellY(cell) - 1) * probe_radius * scale.y;
	const float lz = float(probeCellZ(cell) - 1) * probe_radius * scale.z;
	const float x = centre.x + (Rt[0].x * lx + Rt[0].y * ly + Rt[0].z * lz);
	const float y = centre.y + (Rt[1].x * lx + Rt[1].y * ly + Rt[1].z * lz);
	const float z = centre.z + (Rt[2].x * lx + Rt[2].y * ly + Rt[2].z * lz);
	const float inv_z = rcpApprox(z), x_z = x * inv_z, y_z = y * inv_z;
	const float px = cam.focal_x * x_z + cx, py = cam.focal_y * y_z + cy;
	return {px, py, x_z, y_z, inv_z, z > kNearPlane && !(px < 0.0f || px >= float(W) || py < 0.0f || py >= float(H))};
}

IGS_DEVICE float imageGradMagnitude(const StructuredBuffer<uint32_t> dL_dpixels_px2, const uint32_t view,
	const float px, const float py, const int W, const int H)
{
	const uint32_t rows = pixel2Rows(uint32_t(H));
	float grad_mag = 0.0f;
	IGS_FORCE_UNROLL
	for (int n = 0; n < 4; ++n)
	{
		int xx = 0, yy = 0;
		float w = 0.0f;
		zeroPaddedBilinearTap(px, py, W, H, n, xx, yy, w);
		IGS_FORCE_UNROLL
		for (uint32_t ch = 0u; ch < 3u; ++ch)
		{
			const uint32_t pair = dL_dpixels_px2[((view * 3u + ch) * rows + uint32_t(yy >> 1)) * W + xx];
			grad_mag += w * abs(unpackHalf2(pair >> (16 * (yy & 1))).x);
		}
	}
	return grad_mag;
}
