#pragma once
#include <ATen/core/Tensor.h>
#include <map>
#include <utility>
#include <vector>
#include "common/formats.h"
#include "rasterizer/draw.h"
#include "tensors.h"

namespace instantgs {

struct Camera {
  int64_t uid;
  int image_height, image_width;
  at::Tensor world_view_transform, camera_center;
  float tanfovx, tanfovy;
  at::Tensor full_image, target;
};

constexpr at::ScalarType renderImageDtype(FORWARD::Variant variant)
{
  return variant == FORWARD::Variant::kRenderFP16 ? at::kHalf : at::kByte;
}

struct ForwardSettings {
  at::Tensor background;
  float compact_box_mult, depth_scale;
};

inline CudaRasterizer::Cameras drawCameras(const Camera& camera, const ForwardSettings& settings)
{
  return {1, camera.world_view_transform.data_ptr<float>(), camera.camera_center.data_ptr<float>(), &camera.tanfovx,
      &camera.tanfovy, CameraImageIndices{}, settings.depth_scale};
}

at::Tensor renderForward(FORWARD::Variant variant, const ForwardSettings& settings,
  const GaussianParameters& parameters, const Camera& camera, int degree, ForwardScratch& scratch,
  const at::Tensor& color_buffer);

struct ActiveShDegree {
  int value = 0;
};

struct IterationSettings {
  bool collect_frequency_stats, collect_densification_stats;
  float entropy_weight;
  bool use_sparse_adam;
  int sh_degree;
  float scale_reg;
};

using StackedCameraTransforms = std::pair<at::Tensor, at::Tensor>;

struct DrawShape {
  int views, height, width;
};

struct TrainingDrawArgs {
  DrawShape shape;
  at::Tensor viewmatrix, campos;
  std::vector<float> tan_fovx, tan_fovy;
  CameraImageIndices image_indices{};
};

inline CudaRasterizer::Cameras drawCameras(const TrainingDrawArgs& draw, const ForwardSettings& settings)
{
  return {draw.shape.views, draw.viewmatrix.data_ptr<float>(), draw.campos.data_ptr<float>(), draw.tan_fovx.data(),
      draw.tan_fovy.data(), draw.image_indices, settings.depth_scale};
}

struct CameraDraw {
  int64_t iteration;
  DrawShape shape;
  std::vector<size_t> cameras;
};

// By height and width.
using StructureCameraGroups = std::map<std::pair<int, int>, std::vector<size_t>>;

}
