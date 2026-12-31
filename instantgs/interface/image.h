#pragma once
#include <ATen/core/Tensor.h>

namespace instantgs {
void fillBackground(const at::Tensor& image, const at::Tensor& background);
}
