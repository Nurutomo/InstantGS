#include "common/vulkan.h"
#include <vulkan/vulkan.hpp>

namespace instantgs {

void checkResult(VkResult result, const char* call)
{
	if (result != VK_SUCCESS)
		fail(std::string(call, strcspn(call, "(")) + ": " + vk::to_string(static_cast<vk::Result>(result)));
}

}
