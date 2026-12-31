#pragma once
#include "common/contract.h"

#ifdef __cplusplus
#include "common/programs.h"

namespace igs {
#endif

struct RadixPass
{
	uint shift;
};

IGS_CONST uint kRadixBlock = 4096u;
IGS_CONST uint kRadixBits = 8u, kRadixDigits = 1u << kRadixBits;

#ifdef __cplusplus
}

namespace instantgs {

using BufferWords = std::vector<std::pair<const char*, uint64_t>>;

inline std::string scatterKernel(const Gpu& g)
{
	return "radix_scatter_w" + std::to_string(g.subgroup);
}

inline BufferWords sortBuffers(uint32_t items)
{
	const uint64_t n = items;
	return {{"sort_key", n}, {"sort_key_2", n}, {"sort_value", n}, {"sort_value_2", n},
		{"table", igs::kRadixDigits * (1 + (uint64_t)igs::blocksFor(items, igs::kRadixBlock))}, {"event", kEvCount}};
}

constexpr uint32_t kRadixPasses = 32 / igs::kRadixBits;

inline void loadSortKeysKernels(Programs& programs)
{
	for (uint32_t p = 0; p < kRadixPasses; ++p)
		programs.slot<igs::RadixPass>(p) = {igs::kRadixBits * p};
	for (const char* name : {"histogram", "radix_scan"})
		programs.add(name);
	programs.add(scatterKernel(programs.g), programs.g.subgroup);
}

template <class Run>
void sortKeys(VkCommandBuffer cmd, const Gpu& g, const Run& run)
{
	for (uint32_t p = 0; p < kRadixPasses; ++p)
		for (const std::string& kernel : {std::string("histogram"), std::string("radix_scan"), scatterKernel(g)})
		{
			run(kernel, p);
			Stream::barrier(cmd);
		}
}

inline std::string sortBuffer(const std::string& name, int copy)
{
	const std::string in = copy ? "_2" : "", out = copy ? "" : "_2";
	const std::map<std::string, std::string> names = {{"keys_in", "sort_key" + in}, {"values_in", "sort_value" + in},
		{"keys_out", "sort_key" + out}, {"values_out", "sort_value" + out}};
	const auto other = names.find(name);
	return other == names.end() ? name : other->second;
}

}
#endif
