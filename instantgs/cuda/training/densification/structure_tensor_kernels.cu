#include "training/densification/structure_kernels.h"
#include <cuda_runtime_api.h>
#include <algorithm>
#include <stdexcept>
#include <string>
#include "common/cuda.cuh"
#include "common/math.cuh"
#include "training/densification/structure_math.h"

using namespace STRUCTURE_TENSOR;

namespace
{
struct ResampledLevel
{
	const float* values;
	int height, width;
	float height_scale, width_scale;
};

__forceinline__ __device__ float sourceIndex(const float scale, const int dst)
{
	const float src = scale * (dst + 0.5f) - 0.5f;
	return src < 0.0f ? 0.0f : src;
}

__forceinline__ __device__ BilinearTaps bilinearTaps(const ResampledLevel& level, const int y, const int x)
{
	return tapsAt(sourceIndex(level.height_scale, y), sourceIndex(level.width_scale, x), level.height, level.width);
}

__forceinline__ __device__ float bilinearMix(const BilinearTaps& tap, const float v00, const float v01, const float v10,
	const float v11)
{
	const float v0 = tap.lx0 * v00 + tap.lx1 * v01;
	const float v1 = tap.lx0 * v10 + tap.lx1 * v11;
	return tap.ly0 * v0 + tap.ly1 * v1;
}

__forceinline__ __device__ float bilinearSample(const float* __restrict__ input, const int base, const int in_w,
	const BilinearTaps& tap)
{
	return bilinearMix(tap, input[base + tap.y0 * in_w + tap.x0], input[base + tap.y0 * in_w + tap.x1],
		input[base + tap.y1 * in_w + tap.x0], input[base + tap.y1 * in_w + tap.x1]);
}

template <typename Difference>
__forceinline__ __device__ float bandResponseAt(const Difference& difference_at)
{
	float sum_sq = 0.0f;
	#pragma unroll
	for (int c = 0; c < 3; ++c)
	{
		const float d = difference_at(c);
		sum_sq += d * d;
	}
	return sqrtApprox(sum_sq);
}

constexpr int kBlurThreads = 256;

struct BlurArgs
{
	const uint8_t* const* images;
	ResampledLevel src, next;
	float *out, *max_trace;
	int out_h, out_w;
	float weights[16];
};

__forceinline__ __device__ float3 sobelProductsAt(const float* __restrict__ smooth, const int y, const int x,
	const int H, const int W)
{
	const bool up = y > 0, down = y + 1 < H, left = x > 0, right = x + 1 < W;
	float3 products = {};
	#pragma unroll
	for (int c = 0; c < 3; ++c)
	{
		const float* p = smooth + (c * H + y) * W + x;
		const float v00 = up && left ? p[-W - 1] : 0.0f, v01 = up ? p[-W] : 0.0f, v02 = up && right ? p[-W + 1] : 0.0f;
		const float v10 = left ? p[-1] : 0.0f, v12 = right ? p[1] : 0.0f;
		const float v20 = down && left ? p[W - 1] : 0.0f, v21 = down ? p[W] : 0.0f;
		const float v22 = down && right ? p[W + 1] : 0.0f;
		const float2 d = sobel(v00, v01, v02, v10, v12, v20, v21, v22);
		products.x += d.x * d.x;
		products.y += d.x * d.y;
		products.z += d.y * d.y;
	}
	return products;
}

template <bool UPSAMPLED>
__forceinline__ __device__ float bandSampleAt(const BlurArgs& a, const int view, const int y, const int x)
{
	const int plane = a.src.height * a.src.width, p = y * a.src.width + x;
	const float* current = a.src.values + view * 3 * plane + p;
	if constexpr (UPSAMPLED)
	{
		const BilinearTaps tap = bilinearTaps(a.next, y, x);
		const int next_plane = a.next.height * a.next.width;
		return bandResponseAt([&](const int c) { return current[c * plane]
			- bilinearSample(a.next.values, (view * 3 + c) * next_plane, a.next.width, tap); });
	}
	else
		return bandResponseAt(
			[&](const int c) { return current[c * plane] - a.next.values[(view * 3 + c) * plane + p]; });
}

template <Stage STAGE, int RADIUS>
__global__ void __launch_bounds__(kBlurThreads) structureBlurCUDA(const __grid_constant__ BlurArgs a)
{
	constexpr bool kBand = STAGE == Stage::Band || STAGE == Stage::BandUpsampled;
	constexpr int kComponents = STAGE == Stage::Products ? 3 : 1;
	constexpr int kTileH = blurTileHeight(STAGE, RADIUS);
	constexpr int kSharedW = kBlurTileW + 2 * RADIUS, kSharedH = kTileH + 2 * RADIUS;
	__shared__ float values[kComponents][kSharedH * kSharedW], along_x[kComponents][kSharedH * kBlurTileW];
	const int tile_x = (int)blockIdx.x * kBlurTileW, tile_y = (int)blockIdx.y * kTileH;
	const int plane = (int)blockIdx.z, tid = (int)threadIdx.x;
	const int in_h = a.src.height, in_w = a.src.width, in_plane = in_h * in_w;
	const float normalize = STAGE == Stage::DownNormalized ? rcpApprox(a.max_trace[plane / 3] + 1e-6f) : 1.0f;

	for (int pos = tid; pos < kSharedH * kSharedW; pos += kBlurThreads)
	{
		const int sy = pos / kSharedW, sx = pos - sy * kSharedW;
		const int y = reflectIndex(tile_y + sy - RADIUS, a.out_h), x = reflectIndex(tile_x + sx - RADIUS, a.out_w);
		if constexpr (STAGE == Stage::Bytes)
			values[0][pos] = byteToNormalized(a.images[plane / 3][plane % 3 * in_plane + y * in_w + x]);
		else if constexpr (STAGE == Stage::Plane)
			values[0][pos] = a.src.values[plane * in_plane + y * in_w + x];
		else if constexpr (STAGE == Stage::Products)
		{
			const float3 products = sobelProductsAt(a.src.values + plane * 3 * in_plane, y, x, in_h, in_w);
			values[0][pos] = products.x;
			values[1][pos] = products.y;
			values[2][pos] = products.z;
		}
		else
		{
			const BilinearTaps tap = bilinearTaps(a.src, y, x);
			if constexpr (kBand)
			{
				constexpr bool kUpsampled = STAGE == Stage::BandUpsampled;
				values[0][pos] = bilinearMix(tap,
					bandSampleAt<kUpsampled>(a, plane, tap.y0, tap.x0),
					bandSampleAt<kUpsampled>(a, plane, tap.y0, tap.x1),
					bandSampleAt<kUpsampled>(a, plane, tap.y1, tap.x0),
					bandSampleAt<kUpsampled>(a, plane, tap.y1, tap.x1));
			}
			else
				values[0][pos] = bilinearSample(a.src.values, plane * in_plane, in_w, tap) * normalize;
		}
	}
	__syncthreads();

	for (int pos = tid; pos < kSharedH * kBlurTileW; pos += kBlurThreads)
	{
		const int sy = pos / kBlurTileW, tx = pos - sy * kBlurTileW;
		if (tile_x + tx >= a.out_w)
			continue;
		#pragma unroll
		for (int i = 0; i < kComponents; ++i)
		{
			float sum = 0.0f;
			#pragma unroll
			for (int k = 0; k <= 2 * RADIUS; ++k)
				sum += values[i][sy * kSharedW + tx + k] * a.weights[k];
			along_x[i][pos] = sum;
		}
	}
	__syncthreads();

	float largest = 0.0f;
	for (int pos = tid; pos < kTileH * kBlurTileW; pos += kBlurThreads)
	{
		const int ty = pos / kBlurTileW, tx = pos - ty * kBlurTileW;
		const int x = tile_x + tx, y = tile_y + ty;
		if (x >= a.out_w || y >= a.out_h)
			continue;
		float blurred[kComponents];
		#pragma unroll
		for (int i = 0; i < kComponents; ++i)
		{
			float sum = 0.0f;
			#pragma unroll
			for (int k = 0; k <= 2 * RADIUS; ++k)
				sum += along_x[i][(ty + k) * kBlurTileW + tx] * a.weights[k];
			a.out[((plane * kComponents + i) * a.out_h + y) * a.out_w + x] = blurred[i] = sum;
		}
		if constexpr (STAGE == Stage::Products)
			largest = fmaxf(largest, blurred[0] + blurred[2]);
	}
	if constexpr (STAGE == Stage::Products)
	{
		const uint32_t bits = warpMaxNonNegative(largest);
		if ((tid & 31) == 0)
			atomicMax((unsigned int*)a.max_trace + plane, bits);
	}
}

struct MultiscaleArgs
{
	const uint8_t* const* images;
	const float* smooth;
	__half* out;
	int out_h, out_w;
	ResampledLevel tensor[kStructureLevels], band[kStructureBands];
	float wavelength_sq_inv[kStructureLevels];
};

__device__ __forceinline__ void addLevel(WeightedTensor& sum, const ResampledLevel& tensor, const int b, const int y,
	const int x, const float band, const float wavelength_sq_inv)
{
	const BilinearTaps tap = bilinearTaps(tensor, y, x);
	const int plane = tensor.height * tensor.width, base = b * 3 * plane;
	const float xx = bilinearSample(tensor.values, base, tensor.width, tap);
	const float xy = bilinearSample(tensor.values, base + plane, tensor.width, tap);
	const float yy = bilinearSample(tensor.values, base + 2 * plane, tensor.width, tap);
	addTensor(sum, xx, xy, yy, band, wavelength_sq_inv);
}

__global__ void __launch_bounds__(kStructureMapGroupW * kStructureMapGroupH)
multiscaleAccumulateCUDA(const __grid_constant__ MultiscaleArgs a)
{
	const int x = blockIdx.x * kStructureMapGroupW + threadIdx.x, y = blockIdx.y * kStructureMapGroupH + threadIdx.y;
	if (x >= a.out_w || y >= a.out_h)
		return;
	const int b = blockIdx.z, pixels = a.out_h * a.out_w, p = y * a.out_w + x;

	const uint8_t* __restrict__ image = a.images[b];
	const float* smooth = a.smooth + b * 3 * pixels;
	const float detail = bandResponseAt(
		[&](const int c) { return byteToNormalized(image[c * pixels + p]) - smooth[c * pixels + p]; });
	WeightedTensor sum = {};
	addLevel(sum, a.tensor[0], b, y, x, detail, a.wavelength_sq_inv[0]);
	#pragma unroll
	for (int i = 0; i < kStructureBands; ++i)
	{
		const ResampledLevel& band = a.band[i];
		const float response = bilinearSample(band.values, b * band.height * band.width, band.width,
			bilinearTaps(band, y, x));
		addLevel(sum, a.tensor[i + 1], b, y, x, response, a.wavelength_sq_inv[i + 1]);
	}
	a.out[b * pixels + p] = __float2half_rn(dominantFrequency(sum));
}

ResampledLevel resampledLevel(const StructureLevel& level, const int H, const int W)
{
	return {level.values, level.height, level.width, (float)level.height / (float)H, (float)level.width / (float)W};
}

using BlurKernel = decltype(&structureBlurCUDA<Stage::Plane, 4>);

template <Stage STAGE, int... RADII>
BlurKernel blurKernelOf(const int radius)
{
	BlurKernel kernel = nullptr;
	((radius == RADII ? void(kernel = structureBlurCUDA<STAGE, RADII>) : void()), ...);
	if (kernel == nullptr)
		throw std::out_of_range("blur radius must be one of the compiled radii, got " + std::to_string(radius));
	return kernel;
}

// The radii that structureBlurPlan gives for images of any size.
BlurKernel blurKernel(const Stage stage, const int radius)
{
	switch (stage)
	{
	case Stage::Bytes: return blurKernelOf<Stage::Bytes, kBaseRadius>(radius);
	case Stage::Plane: return blurKernelOf<Stage::Plane, 4, 7>(radius);
	case Stage::Products: return blurKernelOf<Stage::Products, kBaseRadius>(radius);
	case Stage::Down: return blurKernelOf<Stage::Down, 5>(radius);
	case Stage::DownNormalized: return blurKernelOf<Stage::DownNormalized, 2, 3, 4, 5>(radius);
	case Stage::Band: return blurKernelOf<Stage::Band, 4, 5>(radius);
	case Stage::BandUpsampled: break;
	}
	return blurKernelOf<Stage::BandUpsampled, 4, 5>(radius);
}
}

namespace STRUCTURE_TENSOR
{

void launchStructureBlur(const Stage stage, const uint8_t* const* images,
	const StructureLevel& src, const StructureLevel& next, const Blur& blur, float* out, float* max_trace,
	const int planes, cudaStream_t stream)
{
	const int H = (int)blur.height, W = (int)blur.width, radius = (int)blur.kernel_size / 2;
	BlurArgs args{images, resampledLevel(src, H, W), resampledLevel(next, src.height, src.width), out,
		max_trace, H, W, {}};
	const auto weights = gaussianWeights(blur.kernel_size, blur.sigma);
	std::copy(weights.begin(), weights.end(), args.weights);
	const dim3 grid(blocksFor(W, kBlurTileW), blocksFor(H, blurTileHeight(stage, radius)), planes);
	launch_graph::launchKernel(stream, blurKernel(stage, radius), grid, kBlurThreads, 0, args);
}

void launchMultiscaleAccumulate(const uint8_t* const* images, const float* smooth, __half* out,
	const int B, const int oh, const int ow, const std::array<StructureLevel, kStructureLevels>& tensor,
	const std::array<StructureLevel, kStructureBands>& band,
	const std::array<float, kStructureLevels>& wavelength_sq_inv, cudaStream_t stream)
{
	MultiscaleArgs args{images, smooth, out, oh, ow};
	for (int i = 0; i < kStructureLevels; ++i)
	{
		args.tensor[i] = resampledLevel(tensor[i], oh, ow);
		args.wavelength_sq_inv[i] = wavelength_sq_inv[i];
	}
	for (int i = 0; i < kStructureBands; ++i)
		args.band[i] = resampledLevel(band[i], oh, ow);
	const dim3 grid(blocksFor(ow, kStructureMapGroupW), blocksFor(oh, kStructureMapGroupH), B);
	launch_graph::launchKernel(stream, multiscaleAccumulateCUDA, grid,
		dim3(kStructureMapGroupW, kStructureMapGroupH), 0, args);
}
}
