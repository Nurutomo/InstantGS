#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include "common/platform.h"
#include "training/prewarm.h"

namespace py = pybind11;

using namespace instantgs;

namespace
{
const Gpu* gpu = nullptr;

void openDevice()
{
	kernel_directory = libraryPath(reinterpret_cast<void*>(&openDevice)).parent_path() / "instantgs/spv";
	if (!gpu)
		gpu = openGpu(0);
}

// The kernels are destroyed at the end: Gpu::pipeline_cache keeps what the driver compiled.
void prewarmTraining(const std::vector<int>& batch_sizes)
{
	Programs programs(*gpu, sizeof(igs::RadixPass), kRadixPasses);
	std::set<std::tuple<int, bool, bool>> draws;
	for (const int views : batch_sizes)
		draws.insert({{views, false, false}, {views, true, false}, {views, true, true}});
	prewarmTrainingKernels(programs, draws, true, true);
	loadEventKernels(programs);
	loadKnnKernels(programs);
	loadStructureKernels(programs);
	programs.add("gt_downscale");
	programs.create();
}

void prewarmRender()
{
	Programs programs(*gpu, 1, 1);
	CudaRasterizer::prewarmForward(programs, FORWARD::Variant::kRender);
	programs.add("block_bounds");
	programs.create();
}
}

PYBIND11_MODULE(instantgs_context, context)
{
	const auto free_gil = py::call_guard<py::gil_scoped_release>();
	context.def("open_device", &openDevice, free_gil);
	context.def("prewarm_training", &prewarmTraining, free_gil);
	context.def("prewarm_render", &prewarmRender, free_gil);
	context.attr("TENSOR_DEVICE") = "cpu";
	context.attr("gpu") = py::capsule(&gpu);
}
