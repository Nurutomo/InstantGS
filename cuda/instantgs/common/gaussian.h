#pragma once

IGS_DEVICE vec3 activateScale(const vec3 raw)
{
	return vec3(expApprox(raw.x), expApprox(raw.y), expApprox(raw.z));
}

IGS_DEVICE float rotationNormSquared(const vec4 raw)
{
	return raw.x * raw.x + raw.y * raw.y + raw.z * raw.z + raw.w * raw.w;
}

IGS_DEVICE float rotationInverseNorm(const float norm_squared)
{
	return rsqrtApprox(fmax(norm_squared, kRotationNormSquaredFloor));
}

IGS_DEVICE vec4 activateRotation(const vec4 raw)
{
	return raw * rotationInverseNorm(rotationNormSquared(raw));
}

IGS_DEVICE float2 quaternionPlaneEntries(const float a, const float b, const float r, const float normal)
{
	return {2.0f * (a * b - r * normal), 2.0f * (a * b + r * normal)};
}

IGS_DEVICE mat3 quatToRotation(const vec4 q)
{
	const float r = q.x, x = q.y, y = q.z, z = q.w;
	const float2 xy = quaternionPlaneEntries(x, y, r, z);
	const float2 xz = quaternionPlaneEntries(x, z, r, y);
	const float2 yz = quaternionPlaneEntries(y, z, r, x);
	const vec3 diagonal = vec3(1.0f - 2.0f * (y * y + z * z), 1.0f - 2.0f * (x * x + z * z),
		1.0f - 2.0f * (x * x + y * y));
	return mat3(diagonal.x, xy.x, xz.y, xy.y, diagonal.y, yz.x, xz.x, yz.y, diagonal.z);
}

IGS_DEVICE vec4 quatToRotationBackward(const vec4 q, const mat3 grad_transposed)
{
	const float twice_r = 2.0f * q.x;
	const vec3 twice_axis = vec3(2.0f * q.y, 2.0f * q.z, 2.0f * q.w);

	const float symmetric_xy = grad_transposed[1][0] + grad_transposed[0][1];
	const float symmetric_xz = grad_transposed[2][0] + grad_transposed[0][2];
	const float symmetric_yz = grad_transposed[1][2] + grad_transposed[2][1];
	const float skew_xy = grad_transposed[0][1] - grad_transposed[1][0];
	const float skew_xz = grad_transposed[2][0] - grad_transposed[0][2];
	const float skew_yz = grad_transposed[1][2] - grad_transposed[2][1];

	return vec4(
		twice_axis.z * skew_xy + twice_axis.y * skew_xz + twice_axis.x * skew_yz,
		twice_axis.y * symmetric_xy + twice_axis.z * symmetric_xz + twice_r * skew_yz
			- 4.0f * q.y * (grad_transposed[2][2] + grad_transposed[1][1]),
		twice_axis.x * symmetric_xy + twice_r * skew_xz + twice_axis.z * symmetric_yz
			- 4.0f * q.z * (grad_transposed[2][2] + grad_transposed[0][0]),
		twice_r * skew_xy + twice_axis.x * symmetric_xz + twice_axis.y * symmetric_yz
			- 4.0f * q.w * (grad_transposed[1][1] + grad_transposed[0][0]));
}

struct ViewDirection { vec3 direction; float inverse_length; };
IGS_DEVICE ViewDirection viewDirection(const vec3 delta)
{
	const float inverse_length = rsqrtApprox(fma(delta.z, delta.z, fma(delta.y, delta.y, delta.x * delta.x)));
	return {delta * inverse_length, inverse_length};
}

struct ShDirection { float x, y, z, xx, yy, zz, xy, yz, xz; };
IGS_DEVICE ShDirection shDirection(const vec3 d)
{
	return {d.x, d.y, d.z, d.x * d.x, d.y * d.y, d.z * d.z, d.x * d.y, d.y * d.z, d.x * d.z};
}

IGS_CONST float SH_C1 = 0.4886025119029199f;
IGS_CONST float SH_C2_0 = 1.0925484305920792f, SH_C2_1 = -1.0925484305920792f, SH_C2_2 = 0.31539156525252005f;
IGS_CONST float SH_C2_3 = -1.0925484305920792f, SH_C2_4 = 0.5462742152960396f;
IGS_CONST float SH_C3_0 = -0.5900435899266435f, SH_C3_1 = 2.890611442640554f, SH_C3_2 = -0.4570457994644658f;
IGS_CONST float SH_C3_3 = 0.3731763325901154f, SH_C3_4 = -0.4570457994644658f, SH_C3_5 = 1.445305721320277f;
IGS_CONST float SH_C3_6 = -0.5900435899266435f;
struct ShRestTerm { float coefficient, value; vec3 derivative; };
IGS_DEVICE ShRestTerm shRestTerm(const int k, const ShDirection d)
{
	switch (k)
	{
	case 0: return {SH_C1, -d.y, vec3(0.0f, -1.0f, 0.0f)};
	case 1: return {SH_C1, d.z, vec3(0.0f, 0.0f, 1.0f)};
	case 2: return {SH_C1, -d.x, vec3(-1.0f, 0.0f, 0.0f)};
	case 3: return {SH_C2_0, d.xy, vec3(d.y, d.x, 0.0f)};
	case 4: return {SH_C2_1, d.yz, vec3(0.0f, d.z, d.y)};
	case 5: return {SH_C2_2, 2.0f * d.zz - d.xx - d.yy, vec3(-2.0f * d.x, -2.0f * d.y, 4.0f * d.z)};
	case 6: return {SH_C2_3, d.xz, vec3(d.z, 0.0f, d.x)};
	case 7: return {SH_C2_4, d.xx - d.yy, vec3(2.0f * d.x, -2.0f * d.y, 0.0f)};
	case 8: return {SH_C3_0, d.y * (3.0f * d.xx - d.yy), vec3(6.0f * d.xy, 3.0f * (d.xx - d.yy), 0.0f)};
	case 9: return {SH_C3_1, d.xy * d.z, vec3(d.yz, d.xz, d.xy)};
	case 10: return {SH_C3_2, d.y * (4.0f * d.zz - d.xx - d.yy),
		vec3(-2.0f * d.xy, 4.0f * d.zz - d.xx - 3.0f * d.yy, 8.0f * d.yz)};
	case 11: return {SH_C3_3, d.z * (2.0f * d.zz - 3.0f * d.xx - 3.0f * d.yy),
		vec3(-6.0f * d.xz, -6.0f * d.yz, 3.0f * (2.0f * d.zz - d.xx - d.yy))};
	case 12: return {SH_C3_4, d.x * (4.0f * d.zz - d.xx - d.yy),
		vec3(4.0f * d.zz - 3.0f * d.xx - d.yy, -2.0f * d.xy, 8.0f * d.xz)};
	case 13: return {SH_C3_5, d.z * (d.xx - d.yy), vec3(2.0f * d.xz, -2.0f * d.yz, d.xx - d.yy)};
	default: return {SH_C3_6, d.x * (d.xx - 3.0f * d.yy), vec3(3.0f * (d.xx - d.yy), -6.0f * d.xy, 0.0f)};
	}
}
IGS_DEVICE bool restCoefficientsEnd(const int k, const int degree)
{
	return k == shRestCoefficients(1) && degree < 2 || k == shRestCoefficients(2) && degree < 3;
}

IGS_DEVICE float shRestBasis(const int k, const ShDirection d)
{
	const ShRestTerm term = shRestTerm(k, d);
	return term.coefficient * term.value;
}

IGS_DEVICE vec4 shRestBasis4(const int j, IGS_IN(ShDirection) d)
{
	switch (j)
	{
	case 0: return vec4(shRestBasis(0, d), shRestBasis(1, d), shRestBasis(2, d), shRestBasis(3, d));
	case 1: return vec4(shRestBasis(4, d), shRestBasis(5, d), shRestBasis(6, d), shRestBasis(7, d));
	case 2: return vec4(shRestBasis(8, d), shRestBasis(9, d), shRestBasis(10, d), shRestBasis(11, d));
	default: return vec4(shRestBasis(12, d), shRestBasis(13, d), shRestBasis(14, d), 0.0f);
	}
}

// visibility_slots holds the visible ones of each 32 Gaussians and the slot of the first of them.
IGS_DEVICE bool gaussianVisible(const uint2 seen, const uint32_t idx)
{
	return ((seen.x >> (idx & 31)) & 1u) != 0u;
}

IGS_DEVICE uint32_t splatSlot(const uint2 seen, const uint32_t idx)
{
	return seen.y + countbits(seen.x & ((1u << (idx & 31)) - 1u));
}

IGS_DEVICE uint32_t resetDensificationStatsWord(const uint32_t word, const uint32_t element, const bool reset,
	const uint32_t step)
{
	return element + 1u < kDensificationStatsWords ? 0u
		: reset ? step << kMomentStartStepShift : word & ~kDensificationViewLimit;
}
