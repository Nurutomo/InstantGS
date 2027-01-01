#pragma once

IGS_DEVICE float pow2(const int exponent)
{
	return asfloat(uint32_t(kFloatExponentBias + exponent) << kFloatExponentShift);
}
// 2^shift times pow2 of the signed byte k, at least -126 in every record: it moves into the exponent bits of 2^shift.
IGS_DEVICE float exponentScale(const uint32_t word, const int k, const int shift)
{
	const uint32_t bits = k < 3 ? word << (kFloatExponentShift - 8 * k) : word >> 1;
	return asfloat((bits + asuint(pow2(shift))) & 0x7f800000u);
}

IGS_CONST uint32_t kE4M3Bias = 960u, kFloatMinNormalE4M3 = 0x3c800000u;
// The bits of y, or below the normal codes those of y + 2^-6, hold the code above 20 bits of remainder.
// The block's exponent leaves y at 448 or less, the largest code.
IGS_DEVICE uint32_t roundStochasticNonNegative(const float y, const uint32_t random)
{
	const uint32_t b = asuint(y);
	const bool normal = b >= kFloatMinNormalE4M3;
	const uint32_t shifted = normal ? b : asuint(asfloat(b) + 0.015625f);
	return max(((shifted + (random >> 4)) >> 20) - (normal ? kE4M3Bias : kE4M3Bias + 8u), min(b, 1u));
}

struct RgbMoments { vec3 m1; float root; };
IGS_DEVICE RgbMoments decodeRgb(const uint32_t word, const uint32_t exponents)
{
	const float4 v = dequantizeWord(word);
	return {{v.x * exponentScale(exponents, 0, kCodeShift), v.y * exponentScale(exponents, 1, kCodeShift),
		v.z * exponentScale(exponents, 2, kCodeShift)}, v.w * exponentScale(exponents, 3, kCodeShift)};
}
IGS_DEVICE uint32_t encodeRgb(IGS_IN(RgbMoments) s, const uint32_t largest_bits[4], const uint32_t random,
	IGS_INOUT(uint32_t) next_exponents)
{
	const int e[4] = {blockExponent(largest_bits[0]), blockExponent(largest_bits[1]),
		blockExponent(largest_bits[2]), blockExponent(largest_bits[3])};
	next_exponents = packExponents(e[0], e[1], e[2], e[3]);
	return quantizeRgbRne({s.m1.x * pow2(-kCodeShift - e[0]), s.m1.y * pow2(-kCodeShift - e[1]),
		s.m1.z * pow2(-kCodeShift - e[2])})
		| (roundStochasticNonNegative(s.root * pow2(-e[3]), random) << 24);
}

IGS_DEVICE void dequantize(const uint32_t code, const uint2 record, const int k, IGS_INOUT(float) moment1,
	IGS_INOUT(float) root)
{
	const float4 value = dequantizeWord(code);
	moment1 = value.x * exponentScale(record.x, k, kCodeShift);
	root = value.y * exponentScale(record.y, k, kCodeShift);
}
IGS_DEVICE uint32_t quantize(const float moment1, const int m1_exponent, const uint32_t root_code)
{
	return quantizePairRne(moment1 * pow2(-kCodeShift - m1_exponent), 0.0f) | (root_code << 8);
}

// Behind 768 the last bits of the float are the value in units of 2^-14.
IGS_DEVICE uint32_t quantizeShRest(const float value, const int exponent, const uint32_t random)
{
	return (((asuint(fma(value, pow2(-exponent), 768.0f)) << 2) + (random >> 8)) >> 16) & 0xffu;
}

IGS_DEVICE uint32_t quantizeShCoefficient(const vec3 value, const uint32_t largest_bits[3], const uint32_t step,
	const uint32_t stream, const uint32_t gaussian, IGS_INOUT(uint32_t) sh_rest)
{
	uint32_t word = 0u;
	sh_rest = 0u;
	IGS_UNROLL
	for (uint32_t k = 0u; k < 3u; ++k)
	{
		const int exponent = shRestExponent(largest_bits[k]);
		sh_rest |= quantizeShRest(value[k], exponent, roundingBits(step, stream + k, gaussian)) << (8u * k);
		word |= (uint32_t(exponent) & 0xffu) << (8u * k);
	}
	return word;
}

IGS_DEVICE uint3 pushCoefficient(const uint3 w, const uint32_t bytes)
{
	return {(w.x >> 24) | (w.y << 8), (w.y >> 24) | (w.z << 8), (w.z >> 24) | (bytes << 8)};
}
