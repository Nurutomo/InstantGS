#pragma once

IGS_DEVICE void findBin(const RWStructuredBuffer<uint32_t> counts, const uint32_t k, const uint32_t first,
	const uint32_t bins, const uint32_t need, IGS_INOUT(uint32_t) bin, IGS_INOUT(uint32_t) rank,
	IGS_INOUT(uint32_t) count)
{
	const uint32_t per = bins / kDensityThreads, mine = first + k * per;
	uint32_t local = 0u;
	for (uint32_t b = 0u; b < per; ++b)
		local += counts[mine + b];
	uint32_t before = groupPrefix(k, local);
	if (before < need && need <= before + local)
		for (uint32_t b = 0u; b < per; ++b)
		{
			const uint32_t c = counts[mine + b];
			if (need <= before + c)
			{
				s_found[0] = k * per + b;
				s_found[1] = need - before;
				s_found[2] = c;
				break;
			}
			before += c;
		}
	IGS_GROUP_BARRIER();
	bin = s_found[0];
	rank = s_found[1];
	count = s_found[2];
	IGS_GROUP_BARRIER();
}

// +inf sits alone in its bin of the first digit: no finite key reaches it, NaN keys lie above.
IGS_CONST uint32_t kInfBin = kOrderedInf >> (32u - kPruneBits);
IGS_DEVICE bool cutPrefix(const RWStructuredBuffer<uint32_t> counts, const uint32_t k, const uint32_t digits,
	const int P, const int max_remove, IGS_INOUT(uint32_t) prefix, IGS_INOUT(uint32_t) rank, IGS_INOUT(uint32_t) count)
{
	prefix = 0u;
	count = 0u;
	const int m = min(max_remove, P - int(counts[kInfBin]) - 1);
	rank = uint32_t(max(m, 0));
	if (m <= 0)
		return false;
	IGS_FORCE_UNROLL
	for (uint32_t digit = 0u; digit < 3u; ++digit)
		if (digit < digits)
		{
			const uint32_t bits = digit == 2u ? kPruneLastBits : kPruneBits;
			uint32_t bin = 0u;
			findBin(counts, k, digit << kPruneBits, 1u << bits, rank, bin, rank, count);
			prefix = (prefix << bits) | bin;
		}
	return true;
}
