#pragma once
#include "scene.h"
#include "training/densification/structure_kernels.h"
#include "training/images.h"
#include <unordered_map>

namespace instantgs {

using StructureTensorCache = std::unordered_map<size_t, DeviceImage>;
StructureTensorCache computeStructureTensors(const StructureCameraGroups& groups,
	const std::vector<DeviceImage>& targets, Programs& programs);

}
