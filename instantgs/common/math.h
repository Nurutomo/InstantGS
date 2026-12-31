#pragma once

IGS_DEVICE float expApprox(const float x) { return exp2Approx(x * kLog2e); }
IGS_CONST float kLn2 = 0.6931471805599453f;
IGS_DEVICE float logApprox(const float x) { return log2Approx(x) * kLn2; }
IGS_DEVICE float sigmoidApprox(const float x) { return rcpApprox(1.0f + expApprox(-x)); }
IGS_DEVICE float logitApprox(const float y) { return logApprox(divApprox(y, 1.0f - y)); }
IGS_DEVICE float minPropagateNaN(const float a, const float b) { return (isnan(a) || a < b) ? a : b; }
IGS_DEVICE float maxPropagateNaN(const float a, const float b) { return (isnan(a) || a > b) ? a : b; }

IGS_CONST uint32_t kOrderedInf = 0xff800000u;
IGS_DEVICE uint32_t orderedBits(const float x)
{
	const uint32_t u = asuint(x);
	return u ^ (uint32_t(int(u) >> 31) | 0x80000000u);
}
IGS_DEVICE float orderedFloat(const uint32_t u) { return asfloat(u ^ (((u >> 31) - 1u) | 0x80000000u)); }

IGS_DEVICE uint32_t divide(const uint32_t x, const Divisor by, IGS_INOUT(uint32_t) remainder)
{
	const uint32_t q = mulHigh(x, by.reciprocal), r = x - q * by.d;
	remainder = r >= by.d ? r - by.d : r;
	return q + uint32_t(r >= by.d);
}

// byte / 255 correctly rounded, which a product with the reciprocal is not.
IGS_DEVICE float byteToNormalized(const uint32_t byte)
{
	const float value = float(byte);
	return fma(value, asfloat(0x3b808081u), value * asfloat(0xaf7efeffu));
}

IGS_DEVICE float2 transformPoint4x3XY(const float3 p, const ViewMatrix m)
{
	return {at(m, 0) * p.x + at(m, 4) * p.y + at(m, 8) * p.z + at(m, 12),
		at(m, 1) * p.x + at(m, 5) * p.y + at(m, 9) * p.z + at(m, 13)};
}
IGS_DEVICE float transformPoint4x3Z(const float3 p, const ViewMatrix m)
{
	return at(m, 2) * p.x + at(m, 6) * p.y + at(m, 10) * p.z + at(m, 14);
}
IGS_DEVICE float3 transformPoint4x3(const float3 p, const ViewMatrix m)
{
	const float2 xy = transformPoint4x3XY(p, m);
	return {xy.x, xy.y, transformPoint4x3Z(p, m)};
}
IGS_DEVICE vec3 transformVec4x3Transpose(const float3 p, const ViewMatrix m)
{
	return {at(m, 0) * p.x + at(m, 1) * p.y + at(m, 2) * p.z, at(m, 4) * p.x + at(m, 5) * p.y + at(m, 6) * p.z,
		at(m, 8) * p.x + at(m, 9) * p.y + at(m, 10) * p.z};
}

IGS_DEVICE vec3 dnormvdv(const vec3 direction, const vec3 gradient, const float inv_len)
{
	return inv_len * (gradient - dot(direction, gradient) * direction);
}

IGS_DEVICE uint32_t spreadHilbertAxis(uint32_t v)
{
	static_assert(kHilbertBits == 10, "the masks");
	v = (v * 0x00010001u) & 0x030000ffu;
	v = (v * 0x00000101u) & 0x0300f00fu;
	v = (v * 0x00000011u) & 0x030c30c3u;
	return (v * 0x00000005u) & 0x09249249u;
}

IGS_DEVICE uint32_t coord2Hilbert(const vec3 coord)
{
	const float cells = float((1 << kHilbertBits) - 1);
	uint32_t X[3];
	IGS_UNROLL
	for (int c = 0; c < 3; ++c)
		X[c] = uint32_t(fmin(fmax(coord[c] * cells, 0.0f), cells));
	IGS_UNROLL
	for (uint32_t Q = 1u << (kHilbertBits - 1); Q > 1u; Q >>= 1)
		IGS_UNROLL
		for (int i = 0; i < 3; ++i)
		{
			if ((X[i] & Q) != 0u)
				X[0] ^= Q - 1u;
			else
			{
				const uint32_t t = (X[0] ^ X[i]) & (Q - 1u);
				X[0] ^= t;
				X[i] ^= t;
			}
		}
	X[1] ^= X[0];
	X[2] ^= X[1];
	uint32_t t = X[2] >> 1;
	t ^= t >> 1;
	t ^= t >> 2;
	t ^= t >> 4;
	t ^= t >> 8;
	return (spreadHilbertAxis(X[0] ^ t) << 2) | (spreadHilbertAxis(X[1] ^ t) << 1) | spreadHilbertAxis(X[2] ^ t);
}

IGS_DEVICE float length2D(const float2 v) { return sqrtApprox(v.x * v.x + v.y * v.y); }
IGS_DEVICE float squaredDistance(const vec3 d) { return fma(d.z, d.z, fma(d.x, d.x, d.y * d.y)); }

IGS_DEVICE void insertDistance(const float d, IGS_INOUT(vec3) best)
{
	if (!(d < best.z))
		return;
	const float carry0 = max(d, best.x);
	best.x = min(d, best.x);
	best.z = max(carry0, best.y);
	best.y = min(carry0, best.y);
}

IGS_DEVICE uint32_t binOf(const uint32_t length)
{
	if (length == 0u)
		return 0u;
	const uint32_t e = bitWidth(length) - 1u, shift = e > kMantissaBits ? e - kMantissaBits : 0u;
	return (e << kMantissaBits) + ((length >> shift) & ((1u << kMantissaBits) - 1u));
}

IGS_DEVICE uint32_t droppedBits(const uint32_t near_key, const uint32_t far_key, const uint32_t slot_bits)
{
	return max(bitWidth(far_key - near_key) + slot_bits, 32u) - 32u;
}

IGS_DEVICE uint32_t minOrMax(const uint32_t x, const uint32_t other, const bool take_max)
{
	return take_max ? max(x, other) : min(x, other);
}

IGS_DEVICE void order2(IGS_INOUT(uint32_t) x, IGS_INOUT(uint32_t) y)
{
	const uint32_t t = min(x, y);
	y = max(x, y);
	x = t;
}
