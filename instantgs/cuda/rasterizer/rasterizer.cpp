#include "rasterizer/buffers.h"
#include "common/launch_graph.h"
#include "rasterizer/pairs.h"
#include <algorithm>

using pair_capacity::PairReplayState;

namespace CudaRasterizer
{
static launch_graph::Graph& renderForwardGraph()
{
	static launch_graph::Graph graph;
	return graph;
}

void resetRasterizerState()
{
	renderForwardGraph().clear();
}

void prewarmForward(int views)
{
	FORWARD::loadTrainingKernels(views);
	loadTrainingKernels();
}

void prewarmBackward(int views, bool abs_grad, bool statistics)
{
	BACKWARD::loadTrainingKernels(views, renderVariant(abs_grad, statistics));
}

Rasterizer::ForwardResult Rasterizer::forward(const FORWARD::Variant variant, const ResizeBuffers& buffers,
	const Cameras& cams, const GaussianInputs& scene, const ImageSettings& image, void* out_color,
	const unsigned int splat_cap, const bool entropy, const int64_t training_sequence, cudaStream_t stream,
	launch_graph::List& list)
{
	using launch_graph::recordBit;
	const int B = cams.B;
	const bool training = FORWARD::storesTraining(variant);
	PairReplayState& replay = buffers.pair_replay;
	const int Pflat = B * scene.P;

	const instantgs::Frame frame = instantgs::frameOf(image.width, image.height, (uint32_t)B);
	const dim3 tile_grid(frame.grid_x, frame.grid_y, 1);
	const int num_tiles = (int)frame.tiles;

	const size_t masked = training ? Pflat : 0;
	auto chunkptr = reinterpret_cast<std::uintptr_t>(buffers.geometry(required<GeometryState>(masked, splat_cap)));
	GeometryState geomState = GeometryState::fromChunk(chunkptr, masked, splat_cap);

	const size_t contributor_words = training ? drawPixels(B, image.width, image.height) : 0;
	auto img_chunkptr =
		reinterpret_cast<std::uintptr_t>(buffers.image(required<ImageState>(contributor_words, num_tiles)));
	ImageState imgState = ImageState::fromChunk(img_chunkptr, contributor_words, num_tiles);

	if (training_sequence >= 0)
		replay.throwIfOverflowed(training_sequence - 2, stream);
	const unsigned int cap = replay.pairs.planCapacity(Pflat, num_tiles);
	auto binning_chunkptr = reinterpret_cast<std::uintptr_t>(buffers.binning(required<BinningState>(cap, num_tiles)));
	BinningState binningState = BinningState::fromChunk(binning_chunkptr, cap, num_tiles);
	if (replay.zeroed_tiles != num_tiles)
	{
		char* const first = reinterpret_cast<char*>(binningState.counts);
		char* const end = reinterpret_cast<char*>(binningState.tile_count + num_tiles);
		requireCuda(cudaMemsetAsync(first, 0, end - first, stream), "pair count clear");
		replay.zeroed_tiles = num_tiles;
	}

	const ImageTileSplitRule image_rule = imageTileSplitRule(multiprocessorCount(), num_tiles);
	auto sample_chunkptr = reinterpret_cast<std::uintptr_t>(
		buffers.sample(requiredSampleStateBytes(training, cap, num_tiles)));
	const SampleState sampleState = SampleState::fromChunk(sample_chunkptr, training, cap, num_tiles);
	const FORWARD::TileSplit tile_split = FORWARD::TileSplit::fromChunk(sample_chunkptr);

	const int depth_bits = pairDepthBits(num_tiles, B * visibilityWords(scene.P), splat_cap);
	binningState.pairs = reinterpret_cast<uint64_t*>(sampleState.sampled_T_ar);
	binningState.tile_cap = sampleState.tile_cap;
	binningState.splat_bits = (uint32_t)getHigherMsb(splat_cap);
	const FORWARD::PreprocessOutput output{
		geomState.means2D_conic_opacity, tile_grid, geomState.rgb_opacity,
		training ? geomState.visibility_slots : nullptr, splat_cap, entropy, binningState, depth_bits,
		training ? geomState.clamped_bits : nullptr};
	FORWARD::preprocess(scene, image, cams, output, list);
	recordTilePlaces(list, binningState, imgState, num_tiles);
	const int places = list.count - 1, long_sorts = list.count;
	recordLongTileSorts(list, binningState, imgState);

	ReadbackSlot readback;
	const int pair_slot = replay.pairs.claimReadback(cap, splat_cap, pairItems(Pflat, num_tiles), Pflat, stream,
		readback, training_sequence >= 0 ? replay.overflow_flag : nullptr, training_sequence);
	// Behind the short sort it would wait until all blocks of that one have started, and end last.
	recordBucketOffsets(list, binningState, imgState, splat_cap, num_tiles, image_rule,
		tile_split.tile_split_list, readback);
	const int buckets = list.count - 1, sorts = list.count;
	recordTileSorts(list, binningState, imgState, num_tiles);
	const int schedule = list.count;
	recordTileSchedule(list, binningState, imgState, num_tiles);
	for (const int record : {buckets, sorts, schedule})
		list.setDependencies(record, recordBit(places));

	const int render = list.count;
	if (!training)
		recordClearCounts(list, binningState, num_tiles);
	const FORWARD::RenderInput input = {tile_split, imgState.ranges, binningState.point_list, imgState.bucket_offsets,
		{sampleState.live_buckets, imgState.bucket_status, sampleState.bucket_cap, (uint32_t)num_tiles},
		sampleState.sampled_T_ar, image.width, image.height, geomState.means2D_conic_opacity, geomState.rgb_opacity,
		imgState.n_contrib, {image.background[0], image.background[1], image.background[2]}, out_color,
		imgState.tile_order};
	FORWARD::render(variant, input, list);
	// The tiles read none of the counts: a picture clears them beside its tiles.
	for (int i = render; i < list.count; ++i)
		list.setDependencies(i, recordBit(long_sorts) | recordBit(sorts) | recordBit(buckets) | recordBit(schedule));

	return {cams, scene, geomState, binningState, input,
		tileBucketShift(cap, image_rule.light_pairs, image_rule.heavy_pairs), pair_slot, buckets, render};
}

void Rasterizer::backward(const ForwardResult& drawn, const uint32_t* dL_dpixels_px2, const ProjectedGrads& grads,
	const RenderVariant variant, const AdamStep& step, uint32_t freq_transmittance_gate,
	const unsigned int* overflow_flag, const int clear_record, launch_graph::List& list)
{
	const unsigned int render_bit = launch_graph::recordBit(list.count);
	BACKWARD::render(drawn, dL_dpixels_px2, grads, variant, freq_transmittance_gate, clear_record, list);
	BACKWARD::preprocessAndStep(drawn, grads, step, overflow_flag, list);
	// Launched before the step, the counts would leave the cache before the projection adds to them.
	recordClearCounts(list, drawn.binning, (int)drawn.input.live_buckets.tiles);
	list.setDependencies(list.count - 1, render_bit);
}

int renderDraw(const FORWARD::Variant variant, const Rasterizer::ResizeBuffers& buffers, const Cameras& cams,
	const Rasterizer::GaussianInputs& scene, const ImageSettings& image, void* out_color, cudaStream_t stream)
{
	launch_graph::List list;
	const int pair_slot = Rasterizer::forward(variant, buffers, cams, scene, image, out_color,
		buffers.pair_replay.pairs.planSplats(cams.B * scene.P), false, -1, stream, list).pair_slot;
	renderForwardGraph().launch(list, stream);
	return pair_slot;
}

void Rasterizer::forwardRender(const FORWARD::Variant variant, const ResizeBuffers& buffers, const Cameras& cams,
	const GaussianInputs& scene, const ImageSettings& image, void* out_color, cudaStream_t stream)
{
	int slot;
	do
		slot = renderDraw(variant, buffers, cams, scene, image, out_color, stream);
	while (buffers.pair_replay.pairs.consumeDraw(slot));
}
}
