#include <ATen/TensorOperators.h>
#include <ATen/ops/cat.h>
#include <ATen/ops/constant_pad_nd.h>
#include <ATen/ops/einsum.h>
#include <ATen/ops/from_blob.h>
#include <ATen/ops/scalar_tensor.h>
#include <torch/csrc/utils/pybind.h>
#include <pybind11/stl.h>
#include <numeric>
#include "common/transfers.h"
#include "metrics/metric_args.h"

namespace instantgs {
namespace {

Groups partGroups(uint32_t width, uint32_t height)
{
	return {igs::blocksFor(width, igs::kPartSide), igs::blocksFor(height, igs::kPartSide)};
}

struct MetricImage
{
	const uint32_t channels, height, width, half;
	const SharedBuffer pixels;

	explicit MetricImage(const at::Tensor& image)
		: channels((uint32_t)image.size(0)), height((uint32_t)image.size(1)), width((uint32_t)image.size(2)),
		half(image.scalar_type() == at::kHalf), pixels(sharedBuffer(currentGpu(), (image.nbytes() + 3) & ~3ull))
	{
		const at::Tensor values = image.contiguous();
		upload(*pixels, values.const_data_ptr(), values.nbytes());
	}
};

struct Step
{
	const char* kernel;
	igs::MetricArgs args;
	Groups groups;
};

double score(Programs& programs, const std::vector<Step>& steps, size_t part_count, const MetricImage& image,
	const MetricImage& target, const Buffer& weights)
{
	const SharedBuffer parts = sharedBuffer(currentGpu(), sizeof(float) * part_count);
	const std::map<std::string, Buffer> buffers =
		{{"image", *image.pixels}, {"target", *target.pixels}, {"weights", weights}, {"parts", *parts}};
	programs.bind(0, [&](const std::string& name) -> const Buffer& { return buffers.at(name); });
	currentStream().once([&](VkCommandBuffer cmd) {
		for (size_t k = 0; k < steps.size(); ++k)
		{
			const auto& [kernel, args, groups] = steps[k];
			programs.slot<igs::MetricArgs>(k) = args;
			Stream::barrier(cmd);
			programs.run(cmd, kernel, 0, k, groups);
		}
	});
	const std::vector<float> values = download<float>(*parts, part_count);
	return std::accumulate(values.begin(), values.end(), 0.0);
}

at::Tensor pixelMean(const char* kernel, const MetricImage& image, const MetricImage& target)
{
	static Programs* const programs = [] {
		const auto made = new Programs(currentGpu(), sizeof(igs::MetricArgs), 1);
		for (const char* name : {"squared_error", "ssim"})
			made->add(name);
		return made;
	}();
	Groups groups = partGroups(image.width, image.height);
	groups.z = image.channels;
	const size_t part_count = (size_t)groups.x * groups.y * groups.z;
	const Step step = {kernel, {.width = image.width, .height = image.height,
		.image_pixels = image.width * image.height, .half_image = image.half}, groups};
	return at::scalar_tensor(score(*programs, {step}, part_count, image, target, {}), at::kFloat) / image.channels;
}

at::Tensor psnr(const MetricImage& image, const MetricImage& target)
{
	return -10 * pixelMean("squared_error", image, target).log10();
}

at::Tensor ssim(const MetricImage& image, const MetricImage& target) { return pixelMean("ssim", image, target); }

// G w G^T of a convolution's weights w [output, input, 3, 3], as [product, group of blocks, input, block, output].
at::Tensor winogradWeights(const at::Tensor& weight)
{
	static constexpr double kWeightTransform[igs::kInputSide][3] = {
		{6, 0, 0}, {-4, -4, -4}, {-4, 4, -4}, {1, 2, 4}, {1, -2, 4}, {0, 0, 24}};
	const at::Tensor transform = at::from_blob((void*)kWeightTransform, {igs::kInputSide, 3}, at::kDouble) / 24;
	const at::Tensor products = at::einsum("yr,xc->yxcr", {transform, transform}).reshape({igs::kProducts, 9});
	const at::Tensor values = weight.reshape({-1, igs::kGroupBlocks, 4, weight.size(1), 3, 3})
		.permute({5, 4, 0, 3, 1, 2}).reshape({9, -1});
	return products.matmul(values.to(at::kDouble)).to(at::kFloat);
}

void addConvolution(std::vector<Step>& steps, const igs::MetricArgs& args, const Buffer& inputs, const Buffer& products)
{
	const uint32_t tiles = igs::blocksFor(args.width, igs::kTileSide) * igs::blocksFor(args.height, igs::kTileSide);
	const uint32_t strip = igs::kStripBlocks / std::max(args.in_blocks, args.out_blocks);
	for (uint32_t first = 0; first < tiles; first += strip)
	{
		const uint32_t count = std::min(strip, tiles - first);
		igs::MetricArgs pass = args;
		pass.first_tile = first;
		pass.destination = inputs.address;
		steps.push_back({"winograd_inputs", pass, {igs::blocksFor(count * args.in_blocks, igs::kPixelThreads), 1}});
		pass.source = inputs.address;
		pass.destination = products.address;
		steps.push_back({"winograd_products", pass,
			{args.out_blocks / igs::kGroupBlocks, igs::blocksFor(count, igs::kGroupTiles), igs::kProducts}});
		pass.source = products.address;
		pass.destination = args.destination;
		steps.push_back({"winograd_outputs", pass, {igs::blocksFor(count * args.out_blocks, igs::kPixelThreads), 1}});
	}
}

class Lpips
{
public:
	// The parameters of lpipsPyTorch.LPIPS: weight and bias of each convolution, then the weights of each distance.
	explicit Lpips(const std::vector<at::Tensor>& parameters)
	{
		std::vector<at::Tensor> values;
		uint32_t size = 0;
		const auto append = [&](const at::Tensor& tensor) {
			values.push_back(tensor.reshape(-1));
			const uint32_t first = size;
			size += (uint32_t)tensor.numel() / 4;
			return first;
		};
		size_t i = 0;
		for (const uint32_t convolutions : {2, 2, 3, 3, 3})
		{
			Stage& stage = stages.emplace_back();
			for (; stage.layers.size() < convolutions; i += 2)
			{
				const at::Tensor inputs = at::constant_pad_nd(parameters[i],
					{0, 0, 0, 0, 0, -parameters[i].size(1) & 3});
				const uint32_t out_blocks = (uint32_t)inputs.size(0) / 4, in_blocks = (uint32_t)inputs.size(1) / 4;
				stage.layers.push_back({in_blocks, out_blocks, append(winogradWeights(inputs))});
				append(parameters[i + 1]);
			}
		}
		for (Stage& stage : stages)
			stage.distance_weights = append(parameters[i++]);
		weights = sharedBuffer(g, sizeof(igs::float4) * size);
		upload(*weights, at::cat(values).const_data_ptr(), weights->size);
		for (const char* name : {"vgg_normalize", "winograd_inputs", "winograd_products", "winograd_outputs",
			"vgg_pool", "lpips_distance"})
			programs.add(name);
	}

	at::Tensor operator()(const MetricImage& image, const MetricImage& target)
	{
		const VkDeviceSize largest = g.max_storage_range / (sizeof(igs::float4) * stages[0].layers[0].out_blocks);
		const uint32_t band_pixels = (uint32_t)std::min(freeMemory(g) / kPixelBytes, largest);
		const uint32_t band_rows = std::max(band_pixels / image.width / kBandMargin, 3u) * kBandMargin;
		double sum = 0;
		for (uint32_t first = 0, last; first < image.height; first = last)
		{
			const uint32_t begin = first ? first - kBandMargin : 0;
			const uint32_t end = std::min(begin + band_rows, image.height);
			last = end < image.height ? end - kBandMargin : end;
			sum += scoreBand(image, target, begin, end - begin, first - begin, last - first);
		}
		return at::scalar_tensor(sum, at::kFloat);
	}

private:
	double scoreBand(const MetricImage& image, const MetricImage& target, uint32_t begin, uint32_t height,
		uint32_t margin, uint32_t rows)
	{
		uint32_t width = image.width, image_height = image.height, part_count = 0;
		const size_t feature_bytes = sizeof(igs::float4) * stages[0].layers[0].out_blocks * width * height;
		const size_t strip_bytes = sizeof(igs::float4) * igs::kProducts * igs::kStripBlocks;
		SharedBuffer features[2] = {sharedBuffer(g, feature_bytes), sharedBuffer(g, feature_bytes)};
		SharedBuffer next = sharedBuffer(g, feature_bytes);
		const SharedBuffer inputs = sharedBuffer(g, strip_bytes), products = sharedBuffer(g, strip_bytes);
		std::vector<Step> steps = {{"vgg_normalize", {.other = features[1]->address,
			.destination = features[0]->address, .width = width, .height = height, .first_row = begin,
			.image_pixels = width * image_height, .half_image = image.half},
			{igs::blocksFor(width, igs::kPixelThreads), height}}};
		for (const Stage& stage : stages)
		{
			if (part_count > 0)
			{
				const uint32_t blocks = stage.layers.front().in_blocks;
				for (SharedBuffer& source : features)
				{
					steps.push_back({"vgg_pool", {.source = source->address, .destination = next->address,
						.width = width, .height = height, .in_blocks = blocks},
						{igs::blocksFor(width / 2 * blocks, igs::kPixelThreads), height / 2}});
					std::swap(source, next);
				}
				width /= 2;
				height /= 2;
				image_height /= 2;
				margin /= 2;
				rows /= 2;
			}
			for (const auto& [in_blocks, out_blocks, first_weight] : stage.layers)
				for (SharedBuffer& source : features)
				{
					addConvolution(steps, {.source = source->address, .destination = next->address, .width = width,
						.height = height, .in_blocks = in_blocks, .out_blocks = out_blocks,
						.first_weight = first_weight}, *inputs, *products);
					std::swap(source, next);
				}
			const uint32_t blocks = stage.layers.back().out_blocks;
			const VkDeviceSize margin_bytes = sizeof(igs::float4) * blocks * width * margin;
			const Groups groups = partGroups(width, rows);
			steps.push_back({"lpips_distance", {.source = features[0]->address + margin_bytes,
				.other = features[1]->address + margin_bytes, .width = width, .height = rows, .in_blocks = blocks,
				.first_weight = stage.distance_weights, .first_part = part_count, .image_pixels = width * image_height},
				groups});
			part_count += groups.x * groups.y;
		}
		return score(programs, steps, part_count, image, target, *weights);
	}

	struct Layer
	{
		uint32_t in_blocks, out_blocks, first_weight;
	};
	struct Stage
	{
		std::vector<Layer> layers;
		uint32_t distance_weights;
	};
	// Images beyond the free memory are scored in bands; the margin covers the rows that a feature sees.
	// It is a multiple of 16: the four pools of a band then fall on the same rows as those of the image.
	static constexpr uint32_t kPixelBytes = 2048, kBandMargin = 128;
	static constexpr uint32_t kMaxSteps = 1 << 15;  // Of a band: about 400 a megapixel, more for very wide images.

	const Gpu& g = currentGpu();
	Programs programs{g, sizeof(igs::MetricArgs), kMaxSteps};
	std::vector<Stage> stages;
	SharedBuffer weights;
};

}

void bindMetrics(py::module_& metrics)
{
	py::class_<MetricImage>(metrics, "MetricImage");
	metrics.def("metric_image_pair", [](const at::Tensor& image, const at::Tensor& target) {
		return std::make_pair(std::make_unique<MetricImage>(image), std::make_unique<MetricImage>(target));
	}, py::kw_only(), py::arg("image"), py::arg("target"), py::call_guard<py::gil_scoped_release>());
	metrics.def("psnr", &psnr, py::call_guard<py::gil_scoped_release>());
	metrics.def("ssim", &ssim, py::call_guard<py::gil_scoped_release>());
	py::class_<Lpips>(metrics, "LPIPS")
		.def(py::init<const std::vector<at::Tensor>&>())
		.def("__call__", &Lpips::operator(), py::call_guard<py::gil_scoped_release>());
}

}
