#pragma once

// The drawn conic as two squares, one of them free of the row: a splat's power is opacity_exponent - v^2 - u^2 with
// v = v_x dx and u = u_x dx + u_y dy. No rounding lifts it above opacity_exponent, however long the splat is.
struct ConicSquares
{
	float v_x, u_x, u_y;
};

IGS_DEVICE ConicSquares conicSquares(const ConicCholesky f)
{
	const float square = fma(f.w, f.w, f.t * f.t), inverse_root = rsqrtApprox(square), scale = f.s * inverse_root;
	return {scale * f.t, scale * f.w, square * inverse_root};
}

struct ColumnPowers
{
	float v, u, peak;
};

IGS_DEVICE ColumnPowers columnPowers(const ConicSquares conic, const float2 d, const float opacity_exponent)
{
	const float v = conic.v_x * d.x;
	return {v, fma(conic.u_x, d.x, conic.u_y * d.y), opacity_exponent - v * v};
}

// Row k of pair p, from the middle of the tile: 0 1, 2 3, -1 -2, -3 -4. The last two pairs mirror the first two.
IGS_CONST int rowOfPair(const int p, const int k) { return p < 2 ? 2 * p + k : 3 - 2 * p - k; }
IGS_CONST uint32_t placeOfPair(const uint32_t p) { return p < 2u ? p + 2u : 3u - p; }

// Outputs: 0 1 mean x y, 2 3 4 conic a b c, 5 6 7 red green blue, 8 opacity, 9 10 abs mean x y.
// The output that a column adds to memory: 0 1 - 8 5 7 10 - 2 4 3 - 6 9 - -, a hexadecimal digit each.
IGS_DEVICE uint32_t reductionOutput(const uint32_t column)
{
	return ((column < 8u ? 0xfa758f10u : 0xff96f342u) >> (4u * (column % 8u))) & 15u;
}

IGS_DEVICE float reductionScale(const uint32_t output, const float pair_inv_scale, const float W, const float H)
{
	const float conic_scale = -0.5f * kHalfColorInvScale * pair_inv_scale, mean_scale = 2.0f / kLog2e * conic_scale;
	float scale = conic_scale;
	if (output <= 1u)
		scale = mean_scale;
	if (output == kRecordFloats + kAbsMean)
		scale = -mean_scale * W;
	if (output == kRecordFloats + kAbsMean + 1)
		scale = -mean_scale * H;
	if (output >= 5u && output <= kRecordFloats)
		scale = kHalfColorInvScale * pair_inv_scale;
	return scale;
}

// Of d, the gradient of the power, lane j of four sums d first and d first second over the pixels: (first, second) is
// (dx, dx), (dy, dy) or (dy, dx), and lane 3 sums d alone. Column 2 j of the two matrix products weights d by 1 and by
// second, column 2 j + 1 by first and by first second, at (x, y) in the four columns and one half of the tile.
struct MomentWeights
{
	float mean, conic;
};

IGS_DEVICE MomentWeights momentWeights(const uint32_t n, const float x, const float y)
{
	const uint32_t j = n / 2u;
	const bool odd = n % 2u == 1u;
	if (j == 3u)
		return {odd ? 1.0f : 0.0f, 0.0f};
	const float weight = !odd ? 1.0f : j == 0u ? x : y;
	return {weight, (j == 1u ? y : x) * weight};
}

struct MirrorSigns
{
	float first, second;
};

IGS_DEVICE MirrorSigns mirrorSigns(const uint32_t j)
{
	return {j == 1u || j == 2u ? -1.0f : 1.0f, j == 1u ? -1.0f : 1.0f};
}

struct MatrixWeights
{
	uint32_t mean[2], conic[2], color[2], abs_mean;
	MirrorSigns mirror;
};

IGS_DEVICE MatrixWeights matrixWeights(const uint32_t lane)
{
	const uint32_t n = lane / 4u;
	const float x = -float(lane % 4u);
	MatrixWeights weights;
	IGS_UNROLL
	for (uint32_t k = 0u; k < 2u; ++k)
	{
		const float y = -0.5f - 2.0f * float(k);
		const MomentWeights inner = momentWeights(n, x, y), outer = momentWeights(n, x, y - 1.0f);
		weights.mean[k] = opaque(packHalf2(inner.mean, outer.mean));
		weights.conic[k] = opaque(packHalf2(inner.conic, outer.conic));
		weights.color[k] = opaque(half2Bits(toHalf2(n == 2u * k ? 1.0f : 0.0f)));
	}
	weights.abs_mean = opaque(half2Bits(toHalf2(n == 4u ? 1.0f : 0.0f)));
	weights.mirror = mirrorSigns(lane % 4u);
	return weights;
}

// The two sums of a lane over four columns. The rows above the middle came mirrored: their odd weights turn the sign.
IGS_DEVICE float2 columnMoments(const float4 mean, const float4 conic, const MirrorSigns mirror, const float first,
	const float second)
{
	const float sum = fma(first, mean.x + mean.z, fma(mirror.first, mean.w, mean.y));
	return {sum, fma(second, sum, fma(first, fma(mirror.second, conic.z, conic.x),
		fma(mirror.first * mirror.second, conic.w, conic.y)))};
}

IGS_DEVICE half2 pixelGradientDot(const half2 color[3], const half2 dlp[3], const half2 init)
{
	return fma(color[2], dlp[2], fma(color[1], dlp[1], fma(color[0], dlp[0], init)));
}
