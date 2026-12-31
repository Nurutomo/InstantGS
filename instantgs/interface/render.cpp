#include "scene.h"
#include <torch/csrc/utils/pybind.h>
#include <pybind11/stl.h>
#include "tensors.h"

namespace instantgs {

struct RenderState {
  using Variant = FORWARD::Variant;
  ForwardSettings settings;
  GaussianParameters parameters;
  ForwardScratch scratch;
  int sh_degree;
  Variant variant;

  RenderState(GaussianParameters parameters, const at::Tensor& background, float compact_box_mult, int sh_degree,
              double extent, bool fp16_image)
      : settings{background.cpu().contiguous(), compact_box_mult, static_cast<float>(extent)},
        parameters(std::move(parameters)), scratch(this->parameters), sh_degree(sh_degree),
        variant(fp16_image ? Variant::kRenderFP16 : Variant::kRender)
  {
    computeBlockBounds(scratch, this->parameters);
  }

  // Computes the block bounds that renders skip by: call it again after any Gaussian changes.
  void setGaussians(GaussianParameters parameters, int sh_degree)
  {
    computeBlockBounds(scratch, parameters);
    this->parameters = std::move(parameters);
    this->sh_degree = sh_degree;
  }

  at::Tensor render(const Camera& viewpoint_camera, std::optional<at::Tensor> out)
  {
    const int image_height = viewpoint_camera.image_height, image_width = viewpoint_camera.image_width;
    const auto dtype = renderImageDtype(variant);
    const std::array<int64_t, 3> shape{NUM_CHANNELS, image_height, image_width};
    if (out) {
      TORCH_CHECK_VALUE(out->device() == parameters.device(), "Expected out tensor to have device ",
                        parameters.device(), ", but got ", out->device(), " instead");
      TORCH_CHECK_VALUE(out->scalar_type() == dtype, "Expected out tensor to have dtype ", dtype, ", but got ",
                        out->scalar_type(), " instead");
      TORCH_CHECK_VALUE(out->sizes().equals(shape), "Expected out tensor to have shape ", at::IntArrayRef(shape),
                        ", but got ", out->sizes(), " instead");
      TORCH_CHECK_VALUE(out->is_contiguous(), "out argument must be contiguous, but got: ", out->strides());
    }
    const auto image = renderForward(variant, settings, parameters, viewpoint_camera, sh_degree, scratch,
                                     out ? *out : emptyImage(shape, dtype, parameters.device()));
    if (!out) downloadImages(image);
    return image;
  }
};

void bindRenderState(py::module_& raster)
{
  py::class_<RenderState>(raster, "RenderState")
    .def(py::init<GaussianParameters, at::Tensor, float, int, double, bool>(), py::arg("parameters"),
         py::kw_only(), py::arg("background"), py::arg("compact_box_mult"), py::arg("sh_degree"), py::arg("extent"),
         py::arg("fp16_image") = false)
    .def_property_readonly("image_dtype", [](const RenderState& raster) {
      return renderImageDtype(raster.variant);
    })
    .def("set_gaussians", [](RenderState& raster, const py::object& gaussians) {
      raster.setGaussians(gaussians.attr("gaussian_parameters").cast<GaussianParameters>(),
                          gaussians.attr("active_sh_degree").cast<int>());
    }, py::arg("gaussians"))
    .def("render", &RenderState::render, py::arg("camera"), py::kw_only(), py::arg("out") = std::nullopt);
}

}
