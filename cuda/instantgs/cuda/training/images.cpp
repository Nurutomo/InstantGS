#include "training/images.h"
#include <ATen/ops/tensor.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <map>
#include "training/gt_downscale.h"

namespace instantgs {

using ImageSize = std::pair<int, int>;

struct Downscale
{
  const DownscalePlan plan;
  const at::Tensor windows, weights;

  Downscale(ImageSize in, ImageSize out)
    : plan(downscalePlan(in.first, in.second, out.first, out.second)),
      windows(at::tensor(plan.windows, at::kInt).to(kTensorDevice)),
      weights(at::tensor(plan.weights, at::kFloat).to(kTensorDevice)) {}

  void launch(const at::Tensor& from, const at::Tensor& to) const
  {
    gtDownscale({from.data_ptr<uint8_t>(), to.data_ptr<uint8_t>(),
        windows.data_ptr<int>(), weights.data_ptr<float>(), plan.sizes}, c10::cuda::getCurrentCUDAStream());
  }
};

std::vector<DeviceImage> uploadTargets(const std::vector<Camera>& cameras)
{
  std::vector<DeviceImage> targets;
  std::map<std::pair<ImageSize, ImageSize>, Downscale> downscales;
  std::map<int64_t, std::vector<size_t>> smaller;
  for (const Camera& camera : cameras) {
    if (camera.target.is_meta())
      smaller[camera.uid].push_back(targets.size());
    targets.push_back(camera.target);
  }
  for (const auto& [uid, members] : smaller) {
    const auto full = cameras[members.front()].full_image.to(kTensorDevice, at::kByte, true);
    const ImageSize in = {(int)full.size(1), (int)full.size(2)};
    for (const size_t member : members) {
      const ImageSize out = {cameras[member].image_height, cameras[member].image_width};
      targets[member] = emptyImage({3, out.first, out.second}, at::kByte);
      downscales.try_emplace({in, out}, in, out).first->second.launch(full, targets[member]);
    }
  }
  C10_CUDA_CHECK(cudaDeviceSynchronize());
  return targets;
}

}
