#pragma once
#include <ATen/core/Tensor.h>
#include <ATen/ops/empty.h>
#include <cstdint>
#include "rasterizer/pairs.h"

namespace instantgs {
constexpr auto kTensorDevice = at::kCUDA;

struct GaussianParameters {
	at::Tensor pos_opacity, dc, sh_rest, scaling, rotation;
	int64_t size() const { return pos_opacity.size(0); }
	at::Device device() const { return pos_opacity.device(); }
};

struct ForwardScratch {
	at::Tensor geom, binning, img, sample, block_bounds;
	pair_capacity::PairReplayState pair_replay;

	explicit ForwardScratch(const GaussianParameters& parameters)
	{
		for (auto* buffer : {&geom, &binning, &img, &sample, &block_bounds})
			*buffer = at::empty({0}, parameters.pos_opacity.options().dtype(at::kByte));
	}
};

inline at::Tensor emptyImage(at::IntArrayRef shape, at::ScalarType dtype, at::Device device = kTensorDevice)
{
	return at::empty(shape, at::TensorOptions().dtype(dtype).device(device));
}
inline void downloadImages(at::ArrayRef<at::Tensor>) {}

void computeBlockBounds(ForwardScratch& scratch, const GaussianParameters& parameters);
void finishSteps();  // Runs those of the current training again that found too little room.
}

// A buffer that grows loses its content. One that grows in place keeps it, in compressed memory.
void ReserveStateBufferCUDA(at::Tensor& buffer, const int64_t n, bool in_place = false);
int64_t StateBufferBytesCUDA();
