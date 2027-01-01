#pragma once
#include <ATen/core/Tensor.h>
#include "interface/parameter_parts.h"
#include "tensors.h"

namespace instantgs {

// The groups of properties in the order of the file: save_ply names them so, packModelPly writes them so.
enum PlyGroup { kPlyXyz, kPlyDc, kPlyShRest, kPlyOpacity, kPlyScaling, kPlyRotation };

// `fill` and `take` run on several threads.
GaussianParameters uploadParameters(size_t count, ParameterPart fill);
void downloadParameters(const GaussianParameters& parameters, ParameterPart take);
void initialScales(const GaussianParameters& parameters);
at::Tensor positions(const GaussianParameters& p);
at::Tensor opacities(const GaussianParameters& p);
at::Tensor scalings(const GaussianParameters& p);
at::Tensor rotations(const GaussianParameters& p);
at::Tensor baseColors(const GaussianParameters& p);
at::Tensor features(const GaussianParameters& p, bool include_dc);
at::Tensor covariance(const GaussianParameters& p, float modifier);
}
