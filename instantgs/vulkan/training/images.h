#pragma once
#include "common/transfers.h"

namespace instantgs {

using DeviceImage = SharedBuffer;

struct Camera;
std::vector<DeviceImage> uploadTargets(const std::vector<Camera>& cameras);

}
