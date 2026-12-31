#include <pybind11/pybind11.h>
#include "common/cuda.h"

namespace py = pybind11;

namespace
{
void openDevice()
{
	requireCuda(cudaInitDevice(0, 0, 0), "cudaInitDevice");
}
}

PYBIND11_MODULE(instantgs_context, context)
{
	context.def("open_device", &openDevice, py::call_guard<py::gil_scoped_release>());
	context.attr("TENSOR_DEVICE") = "cuda";
}
