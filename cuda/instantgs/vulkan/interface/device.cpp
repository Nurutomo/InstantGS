#include <torch/csrc/utils/pybind.h>
#include "common/platform.h"
#include "common/programs.h"
#include "tensors.h"

namespace instantgs {
void bindMetrics(py::module_& metrics);

void bindDevice(py::module_& device)
{
  kernel_directory = libraryPath(reinterpret_cast<void*>(&bindDevice)).parent_path() / "instantgs/spv";
  context_gpu = *py::module_::import("instantgs_context").attr("gpu").cast<py::capsule>().get_pointer<const Gpu*>();

  device.def("synchronize", [] { currentStream().synchronize(); }, py::call_guard<py::gil_scoped_release>());
  device.def("memory_allocated", [] { return device_memory.now; });
  device.def("max_memory_allocated", [] { return device_memory.peak; });
  device.def("reset_peak_memory_stats", [] { device_memory.peak = device_memory.now; });
  device.def("empty_cache", [] { freeUnusedImages(); deviceHeap().trim(currentGpu()); });
  // Vulkan cannot use what the metrics leave in torch's pool.
  device.attr("reset_rasterizer_state") = py::module_::import("torch.cuda").attr("empty_cache");
  auto metrics = device.def_submodule("metrics");
  bindMetrics(metrics);
}

}
