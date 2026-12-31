#include <ATen/ops/empty.h>
#include <ATen/ops/from_blob.h>
#include <ATen/ops/cat.h>
#include <algorithm>
#include <cmath>
#include "common/transfers.h"
#include "interface/covariance.h"
#include "interface/parameter_parts.h"
#include "interface/ply.h"
#include "training/knn.h"
#include "training/storage/storage.h"

namespace instantgs {

static std::vector<Transfers::Copy> partCopies(const ParameterPlan& plan, size_t k, const Buffer& host,
                                               const StorageTensors& tensors, bool to_device)
{
  std::vector<Transfers::Copy> out;
  plan.visit(k, host.mapped, [&](size_t first, size_t count, uint32_t* const* words) {
    for (int slot = 0; slot < kParameterCount; ++slot)
    {
      const VkBuffer device = tensors.copies[0][slot]->buffer;
      const VkDeviceSize at = tensorBytes(StorageTensor(slot), first), host_at = 4 * (words[slot] - words[0]);
      const VkDeviceSize bytes = tensorBytes(StorageTensor(slot), count);
      out.push_back(to_device ? Transfers::Copy{host.buffer, device, {host_at, at, bytes}}
        : Transfers::Copy{device, host.buffer, {at, host_at, bytes}});
    }
  });
  return out;
}

GaussianParameters uploadParameters(size_t count, ParameterPart fill)
{
  auto tensors = std::make_shared<StorageTensors>();
  for (int slot = 0; slot < kParameterCount; ++slot)
    tensors->copies[0][slot] = sharedBuffer(currentGpu(), tensorBytes(StorageTensor(slot), count));
  tensors->P = static_cast<uint32_t>(count);
  const ParameterPlan plan{count};
  currentTransfers().run(plan.parts(), plan.largest(), [&](size_t k, const Buffer& host, size_t) {
    plan.visit(k, host.mapped, fill);
    return partCopies(plan, k, host, *tensors, true);
  }, Transfers::nothing);
  return {std::move(tensors)};
}

void downloadParameters(const GaussianParameters& parameters, ParameterPart take)
{
  const ParameterPlan plan{size_t(parameters.size())};
  currentTransfers().run(plan.parts(), plan.largest(),
    [&](size_t k, const Buffer& host, size_t) { return partCopies(plan, k, host, *parameters.tensors, false); },
    [&](size_t k, const Buffer& host, size_t) { plan.visit(k, host.mapped, take); });
}

void initialScales(const GaussianParameters& parameters) { knn(*parameters.tensors); }

at::Tensor modelTensor(const GaussianParameters& parameters, StorageTensor slot)
{
  const int64_t width = kStorageTensors[slot].bytes / 4;
  auto words = parameters.size() ? download<float>(*parameters.tensors->copies[0][slot], width * parameters.size())
      : std::vector<float>();
  return at::from_blob(words.data(), {parameters.size(), width}, at::kFloat).clone();
}

at::Tensor positions(const GaussianParameters& p) { return modelTensor(p, kPosOpacity).slice(1, 0, 3); }
at::Tensor opacities(const GaussianParameters& p) { return modelTensor(p, kPosOpacity).slice(1, 3); }
at::Tensor scalings(const GaussianParameters& p) { return modelTensor(p, kScale); }
at::Tensor rotations(const GaussianParameters& p) { return modelTensor(p, kRotation); }
at::Tensor baseColors(const GaussianParameters& p) { return modelTensor(p, kDc).unsqueeze(1); }

at::Tensor features(const GaussianParameters& p, bool include_dc)
{
  const auto rest = at::empty({p.size(), kShRestCoefficients, kShChannels}, at::kFloat);
  auto* const values = rest.data_ptr<float>();
  downloadParameters(p, [&](size_t first, size_t count, uint32_t* const* words) {
    for (size_t i = 0; i < count; ++i)
      for (int k = 0; k < kShRestValues; ++k) {
        const auto code = *shRestCode(words[kRest], i, k);
        const auto* exponents = shRestExponents(words[kRest], i - i % kExponentBlockGaussians, k / kShChannels);
        values[(first + i) * kShRestValues + k] = std::ldexp(float(code), exponents[k % kShChannels]);
      }
  });
  return include_dc ? at::cat({baseColors(p), rest}, 1) : rest;
}

at::Tensor covariance(const GaussianParameters& p, float modifier)
{
  const auto scaling = scalings(p), rotation = rotations(p);
  auto out = at::empty({p.size(), 6}, at::kFloat);
  const auto *scales = scaling.data_ptr<float>(), *quaternions = rotation.data_ptr<float>();
  auto* covariances = out.data_ptr<float>();
  parallelFor(p.size(), 8192, [&](size_t begin, size_t end) {
    for (size_t i = begin; i < end; ++i) {
      const float* q = quaternions + 4 * i;
      const float norm = std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
      const float* raw = scales + 3 * i;
      const float scale[3] = {modifier * std::exp(raw[0]), modifier * std::exp(raw[1]), modifier * std::exp(raw[2])};
      gaussianCovariance(q, norm, scale, covariances + 6 * i);
    }
  });
  return out;
}
}
