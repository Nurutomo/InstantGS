#pragma once
#include "scene.h"

namespace instantgs {

using DeviceImage = at::Tensor;

std::vector<DeviceImage> uploadTargets(const std::vector<Camera>& cameras);

}
