#pragma once

struct BilinearTaps
{
	int y0, y1, x0, x1;
	float ly0, ly1, lx0, lx1;
};

IGS_DEVICE BilinearTaps tapsAt(const float sy, const float sx, const int height, const int width)
{
	BilinearTaps tap;
	tap.y0 = min(int(floor(sy)), height - 1);
	tap.x0 = min(int(floor(sx)), width - 1);
	tap.y1 = min(tap.y0 + 1, height - 1);
	tap.x1 = min(tap.x0 + 1, width - 1);
	tap.ly1 = min(max(sy - float(tap.y0), 0.0f), 1.0f);
	tap.lx1 = min(max(sx - float(tap.x0), 0.0f), 1.0f);
	tap.ly0 = 1.0f - tap.ly1;
	tap.lx0 = 1.0f - tap.lx1;
	return tap;
}

IGS_DEVICE int reflectIndex(int x, const int size)
{
	if (size <= 1)
		return 0;
	while (x < 0 || x >= size)
	{
		if (x < 0)
			x = -x;
		if (x >= size)
			x = 2 * size - 2 - x;
	}
	return x;
}

struct WeightedTensor { float xx, xy, yy, weight; };
IGS_DEVICE void addTensor(IGS_INOUT(WeightedTensor) sum, const float xx, const float xy, const float yy,
	const float band, const float wavelength_sq_inv)
{
	const float weight = band * band * band;
	const float scale = weight * wavelength_sq_inv * rcpApprox(xx + yy + 1e-6f);
	sum.xx = fma(xx, scale, sum.xx);
	sum.xy = fma(xy, scale, sum.xy);
	sum.yy = fma(yy, scale, sum.yy);
	sum.weight = sum.weight + weight;
}

IGS_DEVICE float dominantFrequency(const WeightedTensor sum)
{
	const float inv = rcpApprox(sum.weight + 1e-6f);
	const float sxx = sum.xx * inv, sxy = sum.xy * inv, syy = sum.yy * inv;
	const float half_trace = (sxx + syy) * 0.5f;
	const float det = fma(sxx, syy, -(sxy * sxy));
	const float delta = sqrtApprox(fmax(fma(half_trace, half_trace, -det), 0.0f));
	return sqrtApprox(half_trace + delta);
}

IGS_DEVICE float2 sobel(const float v00, const float v01, const float v02, const float v10, const float v12,
	const float v20, const float v21, const float v22)
{
	return {v02 - v00 - 2.0f * v10 + 2.0f * v12 - v20 + v22, -v00 - 2.0f * v01 - v02 + v20 + 2.0f * v21 + v22};
}
