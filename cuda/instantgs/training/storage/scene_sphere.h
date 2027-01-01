#pragma once
#include <cmath>
#include <cstddef>

namespace instantgs {

struct SceneSphere {
  float centre[3], inv_extent;
};

inline SceneSphere sceneSphere(const float* pos_opacity, size_t n)
{
  const double count = static_cast<double>(n);
  double sum[3] = {}, distance = 0.0;
  for (size_t i = 0; i < n; ++i)
    for (int c = 0; c < 3; ++c)
      sum[c] += pos_opacity[4 * i + c];
  SceneSphere scene;
  for (int c = 0; c < 3; ++c)
    scene.centre[c] = static_cast<float>(sum[c] / count);
  for (size_t i = 0; i < n; ++i)
    for (int c = 0; c < 3; ++c)
      distance += std::fabs(pos_opacity[4 * i + c] - scene.centre[c]);
  scene.inv_extent = static_cast<float>(3.0 * count / (4.0 * distance));
  return scene;
}

}
