#include <ATen/ops/empty.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include "common/formats.h"
#include "common/parallel.h"
#include "interface/ply.h"
#include "training/knn.h"
#include "training/storage/storage.h"
#include "training/storage/storage_kernels.h"

namespace instantgs {

// Whole exponent blocks behind the live rows. tensor_data: a view would keep this memory on the card in a training.
static at::Tensor emptyParameter(int64_t gaussian_count, at::IntArrayRef row, at::ScalarType dtype = kParamDtype)
{
  auto shape = row.vec();
  shape.insert(shape.begin(), wholeExponentBlocks(gaussian_count));
  return emptyImage(shape, dtype).slice(0, 0, gaussian_count).tensor_data();
}

static void copyParameters(const GaussianParameters& parameters, ParameterPart work, cudaMemcpyKind kind)
{
  using namespace STORAGE;
  void* const device[] = {parameters.pos_opacity.data_ptr(), parameters.dc.data_ptr(), parameters.sh_rest.data_ptr(),
      parameters.scaling.data_ptr(), parameters.rotation.data_ptr()};
  const auto card = parameters.pos_opacity.device().index();
  c10::cuda::getCurrentCUDAStream(card).synchronize();  // Its last work may still use the memory of the tensors.
  const ParameterPlan plan{size_t(parameters.size())};
  parallelFor(plan.parts(), plan.parts() / 8 + 1, [&](size_t begin, size_t end) {
    const c10::cuda::CUDAStreamGuard guard(c10::cuda::getStreamFromPool(false, card));
    const auto stream = c10::cuda::getCurrentCUDAStream();
    const auto host = at::empty({int64_t(plan.largest())}, at::TensorOptions().dtype(at::kByte).pinned_memory(true));
    for (size_t k = begin; k < end; ++k)
      plan.visit(k, host.data_ptr(), [&](size_t first, size_t rows, uint32_t* const* words) {
        const bool upload = kind == cudaMemcpyHostToDevice;
        if (upload)
          work(first, rows, words);
        for (int slot = 0; slot < kParameterCount; ++slot) {
          void* const part = static_cast<char*>(device[slot]) + tensorBytes(StorageTensor(slot), first);
          C10_CUDA_CHECK(cudaMemcpyAsync(upload ? part : words[slot], upload ? words[slot] : part,
              tensorBytes(StorageTensor(slot), rows), kind, stream));
        }
        stream.synchronize();
        if (!upload)
          work(first, rows, words);
      });
  });
}

GaussianParameters uploadParameters(size_t count, ParameterPart fill)
{
  const int64_t gaussian_count = count;
  const GaussianParameters parameters{emptyParameter(gaussian_count, {4}), emptyParameter(gaussian_count, {1, 3}),
      emptyParameter(gaussian_count, {kShRestRows}, kShRestValueDtype), emptyParameter(gaussian_count, {3}),
      emptyParameter(gaussian_count, {4})};
  copyParameters(parameters, fill, cudaMemcpyHostToDevice);
  return parameters;
}

void downloadParameters(const GaussianParameters& parameters, ParameterPart take)
{
  finishSteps();
  copyParameters(parameters, take, cudaMemcpyDeviceToHost);
}

void initialScales(const GaussianParameters& parameters)
{
  const auto gaussian_count = parameters.size();
  const auto scratch = emptyImage({static_cast<int64_t>(knnScratchBytes(gaussian_count))}, at::kByte);
  knn(gaussian_count, static_cast<const float4*>(parameters.pos_opacity.data_ptr()),
      static_cast<float3*>(parameters.scaling.data_ptr()), static_cast<char*>(scratch.data_ptr()),
      c10::cuda::getCurrentCUDAStream());
}

at::Tensor positions(const GaussianParameters& p) { return p.pos_opacity.slice(1, 0, 3); }
at::Tensor opacities(const GaussianParameters& p) { return p.pos_opacity.slice(1, 3); }
at::Tensor scalings(const GaussianParameters& p) { return p.scaling; }
at::Tensor rotations(const GaussianParameters& p) { return p.rotation; }
at::Tensor baseColors(const GaussianParameters& p) { return p.dc; }

at::Tensor features(const GaussianParameters& p, bool include_dc)
{
  const auto gaussian_count = p.size();
  auto out = at::empty({gaussian_count, kShRestCoefficients + int(include_dc), 3}, p.pos_opacity.options());
  if (gaussian_count)
    STORAGE::readFeatures(p.sh_rest.data_ptr<int8_t>(),
        include_dc ? p.dc.data_ptr<float>() : nullptr, gaussian_count, out.data_ptr<float>(),
        c10::cuda::getCurrentCUDAStream());
  return out;
}

at::Tensor covariance(const GaussianParameters& p, float modifier)
{
  const auto gaussian_count = p.size();
  auto out = at::empty({gaussian_count, 6}, p.pos_opacity.options());
  if (gaussian_count)
    STORAGE::readCovariance(p.scaling.data_ptr<float>(), p.rotation.data_ptr<float>(), modifier, gaussian_count,
        out.data_ptr<float>(), c10::cuda::getCurrentCUDAStream());
  return out;
}
}
