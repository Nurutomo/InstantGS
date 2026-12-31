#include "tensors.h"
#include <cuda.h>
#include <cuda_runtime_api.h>
#include <cstdint>
#include <memory>
#include <vector>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include "common/launch_graph.h"
#include "interface/image.h"
#include "rasterizer/rasterizer.h"
#include "scene.h"
#include "training/loss.h"
#include "training/training.h"

namespace
{
template <typename Entry>
Entry driverEntry(const char* name)
{
	void* entry = nullptr;
	C10_CUDA_CHECK(cudaGetDriverEntryPointByVersion(name, &entry, CUDA_VERSION, cudaEnableDefault));
	TORCH_CHECK(entry != nullptr, name, ": ", cudaGetErrorString(cudaErrorSymbolNotFound));
	return reinterpret_cast<Entry>(entry);
}
#define DRIVER(name) driverEntry<decltype(&name)>(#name)

void driverCheck(const CUresult result, const char* operation)
{
	const char* text = "unknown error";
	if (result != CUDA_SUCCESS)
		DRIVER(cuGetErrorString)(result, &text);
	TORCH_CHECK(result == CUDA_SUCCESS, operation, ": ", text);
}

struct DeviceRange
{
	struct Handle { size_t bytes; CUmemGenericAllocationHandle handle; };
	CUdeviceptr base = 0;
	size_t reserved = 0, mapped = 0, granularity = 0;
	CUmemAllocationProp prop = {};
	std::vector<Handle> handles;
	decltype(&cuMemUnmap) unmap = DRIVER(cuMemUnmap);
	decltype(&cuMemRelease) release = DRIVER(cuMemRelease);
	decltype(&cuMemAddressFree) address_free = DRIVER(cuMemAddressFree);
};
size_t g_device_range_bytes = 0;

DeviceRange* reserveDeviceRange(const int device)
{
	auto range = std::make_unique<DeviceRange>();
	range->prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
	range->prop.location = {CU_MEM_LOCATION_TYPE_DEVICE, device};
	range->prop.allocFlags.compressionType = CU_MEM_ALLOCATION_COMP_GENERIC;
	static const auto granularity = DRIVER(cuMemGetAllocationGranularity);
	driverCheck(granularity(&range->granularity, &range->prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM),
		"cuMemGetAllocationGranularity");
	size_t free_bytes = 0, total_bytes = 0;
	C10_CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
	range->reserved = (total_bytes + range->granularity - 1) / range->granularity * range->granularity;
	static const auto reserve = DRIVER(cuMemAddressReserve);
	driverCheck(reserve(&range->base, range->reserved, 0, 0, 0), "cuMemAddressReserve");
	return range.release();
}

void mapDeviceRange(DeviceRange& range, const size_t bytes)
{
	if (bytes <= range.mapped)
		return;
	const size_t handle_bytes = (bytes - range.mapped + range.granularity - 1) / range.granularity * range.granularity;
	static const auto create = DRIVER(cuMemCreate);
	static const auto map = DRIVER(cuMemMap);
	static const auto set_access = DRIVER(cuMemSetAccess);
	CUmemGenericAllocationHandle handle = 0;
	CUresult created = create(&handle, handle_bytes, &range.prop, 0);
	if (created == CUDA_ERROR_OUT_OF_MEMORY)
	{
		c10::cuda::CUDACachingAllocator::emptyCache();
		created = create(&handle, handle_bytes, &range.prop, 0);
	}
	if (created == CUDA_ERROR_OUT_OF_MEMORY)
		throw std::runtime_error("CUDA out of memory. Tried to allocate "
			+ std::to_string(handle_bytes >> 20) + " MiB");
	driverCheck(created, "cuMemCreate");
	const CUdeviceptr at = range.base + range.mapped;
	driverCheck(map(at, handle_bytes, 0, handle, 0), "cuMemMap");
	const CUmemAccessDesc access = {range.prop.location, CU_MEM_ACCESS_FLAGS_PROT_READWRITE};
	driverCheck(set_access(at, handle_bytes, &access, 1), "cuMemSetAccess");
	range.handles.push_back({handle_bytes, handle});
	range.mapped += handle_bytes;
	g_device_range_bytes += handle_bytes;
}

void releaseDeviceRange(void* context) noexcept
{
	DeviceRange* const range = static_cast<DeviceRange*>(context);
	cudaDeviceSynchronize();
	CUdeviceptr at = range->base;
	for (const DeviceRange::Handle& handle : range->handles)
	{
		range->unmap(at, handle.bytes);
		range->release(handle.handle);
		at += handle.bytes;
	}
	range->address_free(range->base, range->reserved);
	g_device_range_bytes -= range->mapped;
	delete range;
}

void growInPlace(at::Tensor& t, const size_t n)
{
	DeviceRange* range = t.storage().data_ptr().cast_context<DeviceRange>(&releaseDeviceRange);
	const int64_t size = (int64_t)n, none = 0;
	if (range == nullptr)
	{
		range = reserveDeviceRange((int)t.get_device());
		t.set_(c10::Storage(c10::Storage::use_byte_size_t(), 0,
			at::DataPtr(reinterpret_cast<void*>(range->base), range, &releaseDeviceRange, t.device())),
			0, at::IntArrayRef(&none, 1));
	}
	const size_t bytes = n * t.element_size();
	mapDeviceRange(*range, bytes);
	t.storage().set_nbytes(bytes);
	t.set_(t.storage(), 0, at::IntArrayRef(&size, 1));
}

auto resizeFunctional(at::Tensor& t)
{
	return [&t](size_t N) {
		ReserveStateBufferCUDA(t, N);
		return reinterpret_cast<char*>(t.data_ptr());
	};
}
}

void ReserveStateBufferCUDA(at::Tensor& buffer, const int64_t n, const bool in_place)
{
	if (buffer.numel() >= n)
		return;
	if (in_place)
	{
		growInPlace(buffer, (size_t)n);
		return;
	}
	buffer.set_();
	buffer.set_(buffer.new_empty({n}));
}

int64_t StateBufferBytesCUDA()
{
	return (int64_t)g_device_range_bytes;
}

namespace
{

CudaRasterizer::Rasterizer::ResizeBuffers forwardBuffers(instantgs::ForwardScratch& scratch)
{
	auto& binning = scratch.binning;
	return {resizeFunctional(scratch.geom), [&](size_t N) {
			if (binning.numel() < (int64_t)N)
				scratch.pair_replay.zeroed_tiles = 0;
			return resizeFunctional(binning)(N);
		}, resizeFunctional(scratch.img), resizeFunctional(scratch.sample), scratch.pair_replay};
}

CudaRasterizer::Rasterizer::GaussianInputs gaussianInputs(const instantgs::GaussianParameters& parameters,
	int degree, float compact_box_mult, const instantgs::ForwardScratch& scratch)
{
	const auto& [pos_opacity, dc, sh_rest, scales, rotations] = parameters;
	return {(int)pos_opacity.size(0), degree, static_cast<const float4*>(pos_opacity.data_ptr()),
		static_cast<const vec3*>(dc.data_ptr()), sh_rest.data_ptr<STORAGE::ShRestValue>(),
		static_cast<const vec3*>(scales.data_ptr()), static_cast<const float4*>(rotations.data_ptr()), compact_box_mult,
		static_cast<const CudaRasterizer::BlockBounds*>(scratch.block_bounds.data_ptr())};
}

}

void trainingForward(instantgs::TrainingState& state, TrainingCall& call)
{
	const auto& s = state.forward_settings;
	const auto& d = call.batch->draw;
	const auto& settings = call.batch->settings;
	instantgs::RasterBuffers& scratch = state.buffers;
	const auto& [B, H, W] = d.shape;
	const auto& parameters = state.storage.parameters;
	const int P = (int)parameters.size();
	const unsigned int splat_cap = scratch.pair_replay.pairs.planSplats(B * P);
	const int opacity_stride = opacityStride(settings.collect_densification_stats, settings.collect_frequency_stats);
	ReserveStateBufferCUDA(scratch.projected_grads, gradWords(splat_cap, opacity_stride), true);
	call.grads = projectedGrads(scratch.projected_grads.data_ptr<float>(), splat_cap, opacity_stride);
	for (auto* image : {&scratch.color, &scratch.gradient})
		ReserveStateBufferCUDA(*image, NUM_CHANNELS * drawPixels(B, W, H));
	ReserveStateBufferCUDA(scratch.block_bounds,
		exponentBlocks(state.storage.capacity) * sizeof(CudaRasterizer::BlockBounds));

	const auto stream = c10::cuda::getCurrentCUDAStream();
	if (call.clears_block_bounds)
		C10_CUDA_CHECK(cudaMemsetAsync(scratch.block_bounds.data_ptr(), 0xff, scratch.block_bounds.nbytes(), stream));

	using CudaRasterizer::Rasterizer;
	const auto buffers = forwardBuffers(scratch);

	const auto scene = gaussianInputs(parameters, settings.sh_degree, s.compact_box_mult, scratch);
	const CudaRasterizer::ImageSettings image{W, H, s.background.data_ptr<float>()};
	call.drawn = Rasterizer::forward(B == 1 ? FORWARD::Variant::kTraining : FORWARD::Variant::kTrainingBatch,
		buffers, instantgs::drawCameras(d, s), scene, image, scratch.color.data_ptr(),
		splat_cap, settings.entropy_weight != 0.0f, call.iteration, stream, state.execution.list);
}

void recordLoss(instantgs::TrainingState& state, TrainingCall& call)
{
	const auto& targets = call.batch->targets;
	LossInputs loss{.views = (int)targets.size(), .height = (int)targets[0].size(1), .width = (int)targets[0].size(2)};
	for (int view = 0; view < loss.views; ++view)
		loss.targets[view] = targets[view].data_ptr<uint8_t>();
	loss.weights = lossWeights(loss.views, loss.height * loss.width, state.schedule.loss);
	const instantgs::RasterBuffers& scratch = state.buffers;
	recordLoss(state.execution.list, loss, scratch.color.data_ptr(), scratch.gradient.data_ptr());
}

void backwardAndApplyAdam(instantgs::TrainingState& state, TrainingCall& call)
{
	const auto& settings = call.batch->settings;
	const auto& c = call.drawn;
	launch_graph::List& chain = state.execution.list;
	const instantgs::RasterBuffers& scratch = state.buffers;
	AdamStep step{call.batch->adam, STORAGE::gaussianTensors(state.storage.tensors)};
	if (!settings.collect_densification_stats)
		step.densification_stats = nullptr;
	step.ema_residual = dataOrNull<EmaResidual>(scratch.ema_residual);
	step.sparse = settings.use_sparse_adam;
	step.entropy_reciprocals = scratch.entropy_reciprocals.data_ptr<float>();
	step.block_bounds = static_cast<CudaRasterizer::BlockBounds*>(scratch.block_bounds.data_ptr());

	const int clear_record = chain.count;
	CudaRasterizer::clearProjectedGrads(c, call.grads, step.entropy_reciprocals, chain);
	const int backward_record = chain.count;

	CudaRasterizer::Rasterizer::backward(c, reinterpret_cast<const uint32_t*>(scratch.gradient.data_ptr()), call.grads,
		renderVariant(settings.collect_densification_stats, settings.collect_frequency_stats), step,
		state.schedule.freq_transmittance_gate, scratch.pair_replay.overflow_flag, clear_record, chain);
	chain.setDependencies(clear_record, launch_graph::recordBit(c.render_record));
	chain.setDependencies(backward_record, leavesBefore(chain, clear_record) | launch_graph::recordBit(clear_record));
}

namespace instantgs {
void computeBlockBounds(ForwardScratch& scratch, const GaussianParameters& parameters)
{
	using CudaRasterizer::BlockBounds;
	const auto& pos_opacity = parameters.pos_opacity;
	ReserveStateBufferCUDA(scratch.block_bounds, exponentBlocks(parameters.size()) * sizeof(BlockBounds));
	CudaRasterizer::computeBlockBounds((int)parameters.size(), static_cast<const float4*>(pos_opacity.data_ptr()),
		parameters.scaling.data_ptr<float>(), static_cast<BlockBounds*>(scratch.block_bounds.data_ptr()),
		c10::cuda::getCurrentCUDAStream());
}

at::Tensor renderForward(const FORWARD::Variant variant, const ForwardSettings& settings,
	const GaussianParameters& parameters, const Camera& camera, const int degree,
	ForwardScratch& scratch, const at::Tensor& color_buffer)
{
	const int image_height = camera.image_height, image_width = camera.image_width;
	if (parameters.size() == 0)
	{
		fillBackground(color_buffer, settings.background);
		return color_buffer;
	}
	const auto buffers = forwardBuffers(scratch);
	const auto scene = gaussianInputs(parameters, degree, settings.compact_box_mult, scratch);
	const CudaRasterizer::ImageSettings image_settings{
		image_width, image_height, settings.background.data_ptr<float>()};
	CudaRasterizer::Rasterizer::forwardRender(variant, buffers, drawCameras(camera, settings), scene, image_settings,
		color_buffer.data_ptr(), c10::cuda::getCurrentCUDAStream());
	return color_buffer;
}
}
