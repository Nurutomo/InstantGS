#include "tensors.h"
#include <cstdint>
#include <algorithm>
#include <map>
#include <mutex>
#include <ATen/ops/from_blob.h>
#include <c10/util/accumulate.h>
#include "common/transfers.h"
#include "interface/image.h"
#include "rasterizer/rasterizer.h"
#include "training/loss.h"
#include "training/training.h"
#include "training/storage/storage.h"

namespace instantgs {

namespace
{
struct ImageBuffers
{
	struct Image
	{
		Buffer host, device;
	};
	std::mutex mutex;
	std::map<void*, Image> used;
	std::vector<Image> free;

	void* take(size_t bytes)
	{
		const std::lock_guard lock(mutex);
		auto found = std::find_if(free.begin(), free.end(),
			[&](const Image& image) { return image.host.size >= bytes; });
		if (found == free.end())
		{
			const Gpu& g = currentGpu();
			if (!free.empty())  // All are too small: the new pair takes the place of one, else they would pile up.
				dropLast();
			found = free.insert(free.end(),
				{makeBuffer(g, bytes, VK_MEMORY_PROPERTY_HOST_CACHED_BIT), deviceHeap().make(g, bytes)});
		}
		const Image image = *found;
		free.erase(found);
		used[image.host.mapped] = image;
		return image.host.mapped;
	}
	void dropLast()
	{
		currentStream().synchronize();
		freeBuffer(currentGpu(), free.back().host);
		deviceHeap().give(currentGpu(), free.back().device);
		free.pop_back();
	}
	void give(void* mapped)
	{
		const std::lock_guard lock(mutex);
		free.push_back(used.at(mapped));
		used.erase(mapped);
	}
	Image at(const at::Tensor& image)
	{
		const std::lock_guard lock(mutex);
		const auto found = used.find(image.data_ptr());
		TORCH_CHECK_VALUE(found != used.end(), "Expected tensor to be from device.empty_like");
		return found->second;
	}
};

ImageBuffers& imageBuffers()
{
	static auto* const buffers = new ImageBuffers;
	return *buffers;
}
}

at::Tensor emptyImage(at::IntArrayRef shape, const at::ScalarType dtype, at::Device)
{
	const size_t bytes = c10::multiply_integers(shape) * c10::elementSize(dtype);
	return at::from_blob(imageBuffers().take((bytes + 3) & ~size_t{3}), shape,
		[](void* mapped) { imageBuffers().give(mapped); }, dtype);
}

void downloadImages(at::ArrayRef<at::Tensor> images)
{
	std::vector<Transfers::Copy> copies;
	for (const auto& image : images)
	{
		const auto buffers = imageBuffers().at(image);
		copies.push_back({buffers.device.buffer, buffers.host.buffer, {0, 0, image.nbytes()}});
	}
	currentTransfers().run(1, 0, [&](auto...) { return copies; }, Transfers::nothing);
}

void freeUnusedImages()
{
	ImageBuffers& images = imageBuffers();
	const std::lock_guard lock(images.mutex);
	while (!images.free.empty())
		images.dropLast();
}

}

void trainingForward(instantgs::TrainingState& state, TrainingCall& call)
{
	call.block = {.pair_slot = (uint32_t)call.iteration};
	const auto& s = state.forward_settings;
	const auto& d = call.batch->draw;
	const auto& settings = call.batch->settings;
	const auto& [B, H, W] = d.shape;
	const int P = (int)state.buffers.tensors->P;
	openForDraw(state, call, instantgs::frameOf(W, H, (uint32_t)B));
	call.block.flags |= (settings.collect_densification_stats ? igs::FLAG_ABS_GRAD : 0u)
		| (settings.collect_frequency_stats ? igs::FLAG_FREQ_STATS : 0u);

	using CudaRasterizer::Rasterizer;
	const CudaRasterizer::ImageSettings image{W, H, s.background.data_ptr<float>()};
	Rasterizer::describe(state.buffers, instantgs::drawCameras(d, s), {P, settings.sh_degree, s.compact_box_mult},
		image, call.block);
	const VkCommandBuffer list = state.execution.pending.list;
	if (call.clears_block_bounds)
	{
		vkCmdFillBuffer(list, state.buffers.buffers.at("block_bounds").buffer, 0, VK_WHOLE_SIZE, 0xffffffffu);
		instantgs::Stream::barrier(list);
	}
	Rasterizer::forward(state.buffers, call.block, ringSlot(call), list, list, FORWARD::Variant::kTraining);
}

void recordLoss(instantgs::TrainingState& state, TrainingCall& call)
{
	igs::Iteration& block = call.block;
	const auto& targets = call.batch->targets;
	for (size_t view = 0; view < targets.size(); ++view)
		igs::setAddress(block.cams[view].gt_lo, block.cams[view].gt_hi, targets[view]->address);
	const int pixels = (int)(block.H * block.W);
	block.loss = lossWeights((int)block.views, pixels, state.schedule.loss);
	block.pair_inv_scale = 1.0f / pixelGradientScale(pixels);
	recordLoss(state.execution.pending.list, state.buffers, block, ringSlot(call));
}

void backwardAndApplyAdam(instantgs::TrainingState& state, TrainingCall& call)
{
	igs::Iteration& block = call.block;
	block.adam = call.batch->adam;
	block.flags |= call.batch->settings.use_sparse_adam ? igs::FLAG_SPARSE : 0u;
	CudaRasterizer::Rasterizer::backward(state.buffers, state.schedule.freq_transmittance_gate, block, ringSlot(call),
		state.execution.pending.list);
}

namespace instantgs {
void computeBlockBounds(ForwardScratch& scratch, const GaussianParameters& parameters)
{
	CudaRasterizer::computeBlockBounds(scratch, parameters.tensors);
}

at::Tensor renderForward(const FORWARD::Variant variant, const ForwardSettings& settings,
	const GaussianParameters& parameters, const Camera& camera, const int degree,
	ForwardScratch& scratch, const at::Tensor& color_buffer)
{
	const int image_height = camera.image_height, image_width = camera.image_width;
	const int P = (int)parameters.size();
	const Buffer output = imageBuffers().at(color_buffer).device;
	if (P == 0)
	{
		fillBackground(color_buffer, settings.background);
		upload(output, color_buffer.data_ptr(), color_buffer.nbytes());
		return color_buffer;
	}
	const CudaRasterizer::ImageSettings image_settings{
		image_width, image_height, settings.background.data_ptr<float>()};
	CudaRasterizer::Rasterizer::forwardRender(scratch, drawCameras(camera, settings),
		{P, degree, settings.compact_box_mult}, image_settings, output, variant);
	return color_buffer;
}

ForwardScratch::ForwardScratch(const GaussianParameters& parameters) : ForwardScratch(parameters.tensors) {}
}
