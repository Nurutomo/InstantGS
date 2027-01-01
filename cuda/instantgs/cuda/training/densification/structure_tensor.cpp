#include "training/densification/structure_tensor.h"
#include "training/densification/structure_kernels.h"
#include <ATen/ops/tensor.h>
#include <ATen/ops/empty.h>
#include <ATen/ops/zeros.h>
#include <algorithm>
#include <c10/cuda/CUDAStream.h>

namespace STRUCTURE_TENSOR
{

// Blends four levels of structure tensors, weighted by their band responses, into out [B,H,W]: sqrt(lambda_max), FP16.
static void MultiscaleCUDA(const at::Tensor& image_addresses, const StructureBlurPlan& plan, const at::Tensor& out)
{
	const int B = (int)out.size(0), H = (int)out.size(1), W = (int)out.size(2);
	const auto options = out.options().dtype(at::kFloat);
	const auto stream = c10::cuda::getCurrentCUDAStream();
	const auto* const images = reinterpret_cast<const uint8_t* const*>(image_addresses.data_ptr<int64_t>());
	const auto max_trace = at::zeros({B}, options);
	const auto level = [&](const at::Tensor& tensor) -> StructureLevel {
		if (!tensor.defined())
			return {nullptr, H, W};
		return {tensor.data_ptr<float>(), (int)tensor.size(2), (int)tensor.size(3)};
	};
	const auto blur = [&](const Stage stage, const at::Tensor& src, const Blur& to, const at::Tensor& next = {}) {
		const bool gray = stage == Stage::Band || stage == Stage::BandUpsampled;
		const auto dst = at::empty({B, gray ? 1 : 3, to.height, to.width}, options);
		launchStructureBlur(stage, images, level(src), level(next), to, dst.data_ptr<float>(),
			max_trace.data_ptr<float>(), gray || stage == Stage::Products ? B : 3 * B, stream);
		return dst;
	};
	const auto smooth = blur(Stage::Bytes, {}, plan.base);
	const auto products = blur(Stage::Products, smooth, plan.base);
	std::array<at::Tensor, kStructureLevels> tensor;
	for (int i = 0; i < kStructureLevels; ++i)
		tensor[i] = blur(Stage::DownNormalized, products, plan.integration[i]);
	std::array<at::Tensor, kStructureBands> band;
	auto current = smooth;
	for (int i = 0; i < kStructureBands; ++i)
	{
		const bool upsampled = i + 1 == kStructureBands;
		auto next = blur(upsampled ? Stage::Down : Stage::Plane, current, plan.smooth[i]);
		band[i] = blur(upsampled ? Stage::BandUpsampled : Stage::Band, current, plan.response[i], next);
		current = std::move(next);
	}
	launchMultiscaleAccumulate(images, smooth.data_ptr<float>(),
		reinterpret_cast<__half*>(out.data_ptr<at::Half>()), B, H, W,
		{level(tensor[0]), level(tensor[1]), level(tensor[2]), level(tensor[3])},
		{level(band[0]), level(band[1]), level(band[2])}, plan.wavelength_sq_inv, stream);
}

}

namespace instantgs {

StructureTensorCache computeStructureTensors(const StructureCameraGroups& groups,
	const std::vector<DeviceImage>& targets)
{
	StructureTensorCache cache;
	for (const auto& [shape, cameras] : groups)
	{
		const auto [height, width] = shape;
		const auto plan = STRUCTURE_TENSOR::structureBlurPlan(height, width);
		const auto output = at::empty({(int64_t)cameras.size(), height, width},
			at::TensorOptions().dtype(at::kHalf).device(kTensorDevice));
		std::vector<int64_t> addresses;
		for (const size_t camera : cameras)
		{
			cache.emplace(camera, output.select(0, addresses.size()));
			addresses.push_back(reinterpret_cast<int64_t>(targets.at(camera).data_ptr()));
		}
		const auto images = at::tensor(addresses, at::TensorOptions().dtype(at::kLong).device(kTensorDevice));
		const int64_t chunk = std::max<int64_t>(1, STRUCTURE_TENSOR::kStructureChunkPixels / (height * width));
		for (int64_t start = 0; start < images.numel(); start += chunk)
		{
			const int64_t stop = std::min(start + chunk, images.numel());
			STRUCTURE_TENSOR::MultiscaleCUDA(images.slice(0, start, stop), plan, output.slice(0, start, stop));
		}
	}
	return cache;
}

}
