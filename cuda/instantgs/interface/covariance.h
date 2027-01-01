#pragma once

constexpr void gaussianCovariance(const float* q, const float norm, const float (&scale)[3], float* out)
{
	const float w = q[0] / norm, x = q[1] / norm, y = q[2] / norm, z = q[3] / norm;
	float a[3][3] = {
		{1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)},
		{2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)},
		{2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)}};
	for (int col = 0; col < 3; ++col)
		for (int row = 0; row < 3; ++row)
			a[row][col] *= scale[col];
	for (int r = 0; r < 3; ++r)
		for (int c = r; c < 3; ++c)
			*out++ = a[r][0] * a[c][0] + a[r][1] * a[c][1] + a[r][2] * a[c][2];
}
