#pragma once

// A backend brings DownscaleArgs with the addresses of its buffers, and rows_x, which the group shares.
IGS_CONST int kDownscaleThreads = 256;

IGS_DEVICE void downscaleTile(IGS_IN(DownscaleArgs) args, const int3 group, const uint32_t thread)
{
	const DownscaleSizes size = args.sizes;
	const int plane = group.z, tile_y = group.y * size.tile_h;
	const int tile_end = min(tile_y + size.tile_h, size.out_h);
	const int first_window = args.windows[size.out_w + tile_y], last_window = args.windows[size.out_w + tile_end - 1];
	const int row_begin = first_window & 0xffff;
	const int rows = (last_window & 0xffff) + (last_window >> 16) - row_begin;

	const int column = int(thread % kDownscaleTileW), out_x = group.x * kDownscaleTileW + column;
	if (out_x < size.out_w)
	{
		const int window = args.windows[out_x], count = window >> 16;
		const Ptr<float> weight = args.weights + out_x * size.taps_x;
		for (int row = int(thread / kDownscaleTileW); row < rows; row += kDownscaleThreads / kDownscaleTileW)
		{
			const Ptr<uint8_t> from =
				args.source + (plane * size.in_h + row_begin + row) * size.in_w + (window & 0xffff);
			float sum = byteToNormalized(from[0]) * weight[0];
			for (int j = 1; j < count; ++j)
				sum = fma(byteToNormalized(from[j]), weight[j], sum);
			rows_x[row][column] = sum;
		}
	}
	IGS_GROUP_BARRIER();

	if (out_x >= size.out_w)
		return;
	for (int y = tile_y + int(thread / kDownscaleTileW); y < tile_end; y += kDownscaleThreads / kDownscaleTileW)
	{
		const int window = args.windows[size.out_w + y], first = (window & 0xffff) - row_begin, count = window >> 16;
		const Ptr<float> weight = args.weights + size.out_w * size.taps_x + y * size.taps_y;
		float sum = rows_x[first][column] * weight[0];
		for (int j = 1; j < count; ++j)
			sum = fma(rows_x[first + j][column], weight[j], sum);
		const float scaled = fmin(fmax(sum, 0.0f), 1.0f) * float(kImageByteMax);
		args.target[(plane * size.out_h + y) * size.out_w + out_x] = uint8_t(scaled + kImageRoundingOffset);
	}
}
