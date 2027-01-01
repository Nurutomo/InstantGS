#pragma once
#include <ATen/core/Tensor.h>
#include <memory>
#include <cstdint>
#include "rasterizer/buffers.h"

namespace instantgs {
constexpr auto kTensorDevice = at::kCPU;

struct GaussianParameters {
	std::shared_ptr<StorageTensors> tensors;
	int64_t size() const { return tensors->P; }
	at::Device device() const { return kTensorDevice; }
};

// Host memory with a device image behind it, which downloadImages() copies into the memory.
at::Tensor emptyImage(at::IntArrayRef shape, at::ScalarType dtype, at::Device = kTensorDevice);
void downloadImages(at::ArrayRef<at::Tensor> images);
void freeUnusedImages();

void computeBlockBounds(ForwardScratch& scratch, const GaussianParameters& parameters);
}
