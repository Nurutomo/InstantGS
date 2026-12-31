#pragma once

IGS_CONST float kWindowCentre = 0.384397341753f, kWindowEdge = 0.307801329123f;
IGS_CONST float kWindowRatio = kWindowCentre / kWindowEdge, kWindowEdgeSq = kWindowEdge * kWindowEdge;
IGS_CONST float kSsimPerRow = (kSsimC1 + kSsimC2) * (2.0f + kWindowRatio);

struct Rolling { float last, two; };
struct Moments { Rolling x, y, squares, products; };
IGS_DEVICE float roll(IGS_INOUT(Rolling) r, const float value)
{
	const float sum = r.two + value;
	r.two = r.last + kWindowRatio * value;
	r.last = value;
	return sum;
}

IGS_CONST float kSsimScaledC1 = kSsimC1 * (1.0f / kWindowEdgeSq);
// By the mean and second moment of x and the mean product. `squares` holds C1 + C2 of SSIM, `products` half of it.
IGS_DEVICE vec3 ssimDerivatives(const float sum_x, const float sum_y, const float squares, const float products,
	const bool inside)
{
	const float mu1 = kWindowEdgeSq * sum_x, mu2 = kWindowEdgeSq * sum_y;
	const float A = fma(mu1, sum_x, fma(mu2, sum_y, kSsimScaledC1)), B = squares - A;
	const float C = fma(mu1, sum_y, 0.5f * kSsimScaledC1), D = products - C;
	const float inv_ab = inside ? rcpPositive(0.5f * A * B) : 0.0f;
	const float by_product = C * inv_ab, d = D * inv_ab, cd = by_product * d, by_square = negatedProduct(cd, A);
	return vec3(fma(mu2, d - by_product, -mu1 * fma(cd, B, by_square)), by_square, by_product);
}

IGS_DEVICE float pixelGradient(IGS_IN(LossWeights) weights, const vec3 filtered, const float2 pixel)
{
	const float diff = pixel.x - pixel.y;
	const float moments = fma(pixel.y, filtered.z, fma(pixel.x, filtered.y, filtered.x));
	// Read ahead: in Slang a choice between weights.l1 and its negative is a branch with a load.
	const float l1 = weights.l1, signed_l1 = diff == 0.0f ? 0.0f : diff > 0.0f ? l1 : -l1;
	return fma(weights.l2, diff, fma(weights.ssim, moments, signed_l1));
}

struct LossRows { Moments sums; Rolling filter[3]; float2 centre[2]; };

struct Taps { float2 first, second, third; };
IGS_DEVICE Taps rowTaps(const float image, const uint32_t target)
{
	// Not byteToNormalized: its correct rounding costs the loss an instruction more.
	const float2 own = {image, float(target) * (1.0f / float(kImageByteMax))};
	return {own, {shiftDown(own.x, 1), shiftDown(own.y, 1)}, {shiftDown(own.x, 2), shiftDown(own.y, 2)}};
}

struct RowSums { float x, y, squares, products; float2 centre; };
IGS_DEVICE RowSums sumRow(IGS_INOUT(Moments) sums, IGS_IN(Taps) t)
{
	const float ratio1 = kWindowRatio * t.second.x, ratio2 = kWindowRatio * t.second.y;
	return {roll(sums.x, t.first.x + t.third.x + ratio1), roll(sums.y, t.first.y + t.third.y + ratio2),
		roll(sums.squares, fma(ratio1, t.second.x, fma(ratio2, t.second.y, fma(t.first.x, t.first.x,
			fma(t.first.y, t.first.y, fma(t.third.x, t.third.x, fma(t.third.y, t.third.y, kSsimPerRow))))))),
		roll(sums.products, fma(ratio1, t.second.y, fma(t.first.x, t.first.y,
			fma(t.third.x, t.third.y, 0.5f * kSsimPerRow)))), t.third};
}

IGS_DEVICE float filteredGradient(IGS_INOUT(LossRows) rows, IGS_IN(LossWeights) weights, IGS_IN(RowSums) sums,
	const int row, const bool inside)
{
	const vec3 derivative = ssimDerivatives(sums.x, sums.y, sums.squares, sums.products, inside);
	vec3 filtered = vec3(0.0f);
	IGS_FORCE_UNROLL
	for (int i = 0; i < 3; ++i)
		filtered[i] = roll(rows.filter[i], fma(kWindowRatio, shiftDown(derivative[i], 1),
			derivative[i] + shiftDown(derivative[i], 2)));
	const float gradient = pixelGradient(weights, filtered, rows.centre[row]);
	rows.centre[row] = sums.centre;
	return gradient;
}
