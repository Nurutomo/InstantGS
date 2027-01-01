#pragma once
#include <cstdint>

namespace instantgs {

struct Rooms
{
	uint32_t pair_cap = 0, splat_cap = 0, bucket_cap = 0;
	bool operator==(const Rooms& r) const
	{
		return pair_cap == r.pair_cap && splat_cap == r.splat_cap && bucket_cap == r.bucket_cap;
	}
};

}
