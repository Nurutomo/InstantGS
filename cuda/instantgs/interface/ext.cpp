#include <torch/csrc/utils/pybind.h>

namespace instantgs {
void bindCamera(py::module_& raster, py::module_& camera_upload);
void bindRenderState(py::module_& raster);
void bindTraining(py::module_& raster, py::module_& gaussian_model);
void bindMetricImages(py::module_& image_ops, py::module_& device);
void bindDevice(py::module_& device);
void bindGaussianParameters(py::module_& raster);
void bindModelParameters(py::module_& gaussian_model);
}

using namespace instantgs;

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
  auto camera_upload = m.def_submodule("camera_upload");
  auto image_ops = m.def_submodule("image_ops");
  auto device = m.def_submodule("device");
  auto gaussian_model = m.def_submodule("gaussian_model");
  bindGaussianParameters(m);
  bindModelParameters(gaussian_model);
  bindDevice(device);
  bindCamera(m, camera_upload);
  bindMetricImages(image_ops, device);
  bindRenderState(m);
  bindTraining(m, gaussian_model);
}
