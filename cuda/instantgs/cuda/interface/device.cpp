#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAFunctions.h>
#include <torch/csrc/utils/pybind.h>
#include "rasterizer/rasterizer.h"
#include "tensors.h"

namespace instantgs {

void bindDevice(py::module_& device)
{
  const auto cuda = py::module_::import("torch.cuda");
  for (const char* name : {"memory_allocated", "reset_peak_memory_stats", "empty_cache"})
    device.attr(name) = cuda.attr(name);
  device.def("synchronize", [] { finishSteps(); py::gil_scoped_release release; c10::cuda::device_synchronize(); });
  // torch counts its own allocator only.
  device.def("max_memory_allocated", [] {
    const auto stats = c10::cuda::CUDACachingAllocator::getDeviceStats(c10::cuda::current_device());
    return stats.allocated_bytes[static_cast<size_t>(c10::CachingAllocator::StatType::AGGREGATE)].peak
        + StateBufferBytesCUDA();
  });
  device.def("reset_rasterizer_state", &CudaRasterizer::resetRasterizerState);
}

}
