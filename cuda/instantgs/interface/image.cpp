#include "interface/image.h"
#include <torch/csrc/utils/pybind.h>
#include <pybind11/stl.h>
#include <ATen/ops/empty.h>
#include <ATen/ops/scalar_tensor.h>
#include <algorithm>
#include "common/constants.h"
#include "tensors.h"

namespace instantgs {

static at::Tensor byteImageToNormalized(const at::Tensor& image)
{
  // On the image's device: a GPU multiplies by the reciprocal of a number that comes from the host.
  return image.to(at::kFloat).div_(at::scalar_tensor(kImageByteMax, image.options().dtype(at::kFloat)));
}

static at::Tensor quantizeImageBytesInPlace(at::Tensor image)
{
  return image.clamp_(0.0, 1.0).mul_(kImageByteMax).add_(kImageRoundingOffset).to(at::kByte);
}

static uint8_t imageByte(const at::Half value)
{
  return static_cast<uint8_t>(std::clamp<float>(value, 0.0f, 1.0f) * kImageByteMax + kImageRoundingOffset);
}

static uint8_t imageByte(const uint8_t value)
{
  return value;
}

void fillBackground(const at::Tensor& image, const at::Tensor& background)
{
  const auto rounded = background.to(at::kHalf).view({-1, 1, 1});
  image.copy_(image.scalar_type() == at::kHalf ? rounded : quantizeImageBytesInPlace(rounded.to(at::kFloat)));
}

void bindMetricImages(py::module_& image_ops, py::module_& device)
{
  device.def("empty_like", [](const at::Tensor& image, at::ScalarType dtype) {
    return emptyImage(image.sizes(), dtype, image.device());
  }, py::arg("image"), py::kw_only(), py::arg("dtype"));
  device.def("download", [](const std::vector<at::Tensor>& images) { downloadImages(images); },
             py::call_guard<py::gil_scoped_release>());
  image_ops.def("metric_image_pair", [](const at::Tensor& image, const at::Tensor& target) {
    auto color = image.scalar_type() == at::kHalf
        ? image.to(at::kFloat).clamp_(0.0, 1.0) : byteImageToNormalized(image);
    color = color.unsqueeze(0);
    auto gt = byteImageToNormalized(target).unsqueeze(0);
    return std::make_pair(std::move(color), std::move(gt));
  }, py::kw_only(), py::arg("image"), py::arg("target"));
  image_ops.def("png_pixels", [](const at::Tensor& image) {
    if (!image.is_cpu()) {
      const auto bytes = image.scalar_type() == at::kHalf ? quantizeImageBytesInPlace(image.to(at::kFloat)) : image;
      return bytes.permute({1, 2, 0}).contiguous().cpu();
    }
    // ATen starts a team of threads in every thread of the image writer; they spin beside the encoders.
    const auto planes = image.contiguous();
    const auto pixels = at::empty({planes.size(1), planes.size(2), 3}, at::kByte);
    const int64_t count = planes.size(1) * planes.size(2);
    uint8_t* const to = pixels.mutable_data_ptr<uint8_t>();
    const auto interleave = [&](const auto* const from) {
      for (int64_t i = 0; i < count; ++i)
        for (int64_t channel = 0; channel < 3; ++channel)
          to[3 * i + channel] = imageByte(from[channel * count + i]);
    };
    if (planes.scalar_type() == at::kHalf)
      interleave(planes.const_data_ptr<at::Half>());
    else
      interleave(planes.const_data_ptr<uint8_t>());
    return pixels;
  }, py::call_guard<py::gil_scoped_release>());
}

}
