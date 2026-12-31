#include "scene.h"
#include <torch/csrc/utils/pybind.h>
#include <pybind11/stl.h>
#include <ATen/ops/empty.h>
#include <ATen/ops/empty_strided.h>
#include <ATen/ops/linalg_inv.h>
#include <algorithm>
#include <cmath>
#include <map>
#include <pybind11/numpy.h>

namespace instantgs {

static StackedCameraTransforms cameraTransforms(
    const py::array_t<double>& rotations, const py::array_t<double>& translations)
{
  const auto R = rotations.unchecked<3>();
  const auto T = translations.unchecked<2>();
  const auto count = R.shape(0);
  py::gil_scoped_release release;
  auto world_to_camera = at::empty_strided({count, 4, 4}, {4 * 4, 1, 4}, at::kDouble);
  auto pose = world_to_camera.accessor<double, 3>();
  for (py::ssize_t i = 0; i < count; ++i) {
    for (int row = 0; row < 3; ++row) {
      for (int col = 0; col < 3; ++col)
        pose[i][row][col] = R(i, col, row);
      pose[i][row][3] = T(i, row);
    }
    for (int col = 0; col < 4; ++col)
      pose[i][3][col] = col == 3 ? 1.0 : 0.0;
  }
  // Match the reference round trip through camera-to-world and its rounding before casting to float32.
  const auto matrices = at::linalg_inv(at::linalg_inv(world_to_camera));
  const auto transform = matrices.accessor<double, 3>();
  const auto views = at::empty({count, 4, 4}, at::kFloat), centers = at::empty({count, 3}, at::kFloat);
  auto* view = views.data_ptr<float>();
  auto* position = centers.data_ptr<float>();
  for (py::ssize_t i = 0; i < count; ++i) {
    for (int row = 0; row < 4; ++row)
      for (int col = 0; col < 4; ++col)
        *view++ = static_cast<float>(transform[i][col][row]);
    for (int row = 0; row < 3; ++row) {
      const double second = R(i, row, 1) * T(i, 1);
      const double center = 0.0 + std::fma(R(i, row, 2), T(i, 2), std::fma(R(i, row, 0), T(i, 0), second));
      *position++ = static_cast<float>(-center);
    }
  }
  return {views, centers};
}

std::pair<StackedCameraTransforms, py::list> uploadCameraTransforms(
    const py::array_t<double>& rotations, const py::array_t<double>& translations)
{
  auto stacked = cameraTransforms(rotations, translations);
  const auto views = stacked.first.unbind(), positions = stacked.second.unbind();
  py::list rows(views.size());
  for (size_t row = 0; row < views.size(); ++row)
    rows[row] = py::make_tuple(views[row], positions[row]);
  return {std::move(stacked), std::move(rows)};
}

using CameraImage = std::pair<at::Tensor, at::Tensor>;  // Full size, drawn size.

static std::vector<int64_t> downscaledSize(const at::Tensor& image, double scale)
{
  const auto low_size = [scale](int64_t size) {
    return static_cast<int64_t>(std::max(1.0, std::nearbyint(size / scale)));
  };
  return {image.size(0), low_size(image.size(1)), low_size(image.size(2))};
}

// The training state makes the pixels of a smaller image: here it has the full-size image and its own size.
static std::vector<CameraImage> uploadCameraImages(
    const std::vector<at::Tensor>& images, const std::vector<std::pair<size_t, double>>& drawn)
{
  std::map<size_t, at::Tensor> full;
  for (const auto& [camera, scale] : drawn)
    if (scale == 1)
      full.try_emplace(camera, images[camera].to(kTensorDevice, at::kByte, true));
  std::vector<CameraImage> uploaded;
  for (const auto& [camera, scale] : drawn) {
    const auto image = full.try_emplace(camera, images[camera]).first->second;
    uploaded.emplace_back(image, scale == 1 ? image :
        at::empty(downscaledSize(image, scale), image.options().device(at::kMeta)));
  }
  return uploaded;
}

void bindCamera(py::module_& raster, py::module_& camera_upload)
{
  py::class_<Camera>(raster, "Camera")
    .def(py::init([](int64_t uid, int height, int width, const at::Tensor& view, const at::Tensor& center,
                     float tx, float ty, at::Tensor full_image, at::Tensor target) {
      return Camera{uid, height, width, view.cpu().contiguous(), center.cpu().contiguous(),
                    tx, ty, std::move(full_image), std::move(target)};
    }), py::kw_only(), py::arg("uid"), py::arg("height"), py::arg("width"), py::arg("world_view_transform"),
        py::arg("camera_center"), py::arg("tanfovx"), py::arg("tanfovy"),
        py::arg("full_image"), py::arg("original_image"))
    .def_readonly("uid", &Camera::uid)
    .def_readonly("world_view_transform", &Camera::world_view_transform)
    .def_readonly("camera_center", &Camera::camera_center)
    .def_readonly("tanfovx", &Camera::tanfovx)
    .def_readonly("tanfovy", &Camera::tanfovy)
    .def_readonly("original_image", &Camera::target);
  camera_upload.def("upload_camera_transforms", &uploadCameraTransforms);
  camera_upload.def("upload_camera_images", &uploadCameraImages, py::call_guard<py::gil_scoped_release>());
}

}
