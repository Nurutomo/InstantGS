#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include "common/constants.h"

constexpr double kFirstGaussiansShare = 0.5;
constexpr double kFirstPairRatio = 16.0;
constexpr double kRoomsPerPlannedPair = 2.5;

inline int64_t firstGaussians(int64_t gaussian_count, int64_t capacity)
{
	return std::max(gaussian_count, (int64_t)(kFirstGaussiansShare * capacity));
}

struct CapacityTracker
{
	static constexpr double kGrowth = 1.25;
	static constexpr double kRatioDecay = 1.0 - 1.0 / 1024.0;

	double first_ratio;
	double ratio_max = 0.0;
	double count_max = 0.0;  // Does not fade: a draw that overflowed has its room when it is drawn again.

	void note(double count, double items)
	{
		ratio_max = std::max(kRatioDecay * ratio_max, count / items);
		count_max = std::max(count_max, count);
	}
	double expected(double items) const { return (ratio_max > 0.0 ? ratio_max : first_ratio) * items; }
	double need(double items) const { return std::max(count_max, expected(items)); }
	double plan(double items) const { return std::ceil(kGrowth * expected(items)); }
};

// Small Gaussians give pairs by their number, large ones by the tiles of the image: the mean in between.
inline double pairItems(double splats, double tiles) { return std::sqrt(splats * tiles); }

constexpr uint32_t kMaxPairs = UINT32_MAX / (kRoomsPerPlannedPair + 1.0 / kPairsPerSpilled);
inline void checkPairs(uint32_t count)
{
	if (count > kMaxPairs)
		throw std::runtime_error("required pair capacity must be at most " + std::to_string(kMaxPairs)
			+ ", got " + std::to_string(count));
}

constexpr double kKeptRoomShare = 0.9;

// A kept room holds the need: a draw that overflows it is drawn again until it fits.
inline uint32_t grownRoom(uint32_t room, double need, double planned)
{
	return room >= std::max(need, kKeptRoomShare * planned) ? room
		: (uint32_t)std::min(128.0 * std::ceil(std::max(need, planned) / 128.0), (double)kMaxPairs);
}

inline uint32_t pairRoom(uint32_t room, const CapacityTracker& pairs, double splats, uint32_t tiles)
{
	const double items = pairItems(splats, tiles);
	return grownRoom(std::max(room, tiles), pairs.need(items), pairs.plan(items));
}

// The steps of the room are whole float4 of opacity gradients: the clear writes them so.
inline uint32_t splatRoom(uint32_t room, const CapacityTracker& visible, double splats)
{
	return grownRoom(room, visible.need(splats), std::min(visible.plan(splats), splats));
}

inline int getHigherMsb(uint32_t n) { return n == 0u ? 0 : std::ilogb(n) + 1; }

// A pair is depth, block of 32 Gaussians, splat: a block has its splats in order, so equal depths go by the Gaussian.
// The key has no tile: the first limit only keeps the depths, and so the picture, as they are.
inline int pairDepthBits(uint32_t tiles, uint32_t blocks, uint32_t splat_cap)
{
	return std::min(32 - getHigherMsb(tiles), 64 - getHigherMsb(blocks) - getHigherMsb(splat_cap));
}

constexpr uint32_t kLeastTileCap = 128;
inline uint32_t tileCapacity(double rooms, uint32_t tiles)
{
	return std::max((uint32_t)(rooms / tiles) & ~31u, kLeastTileCap);
}

inline uint64_t longTileCapacity(uint64_t pairs, uint64_t tiles) { return tiles + pairs / kLongSortPart; }
inline uint64_t largeSplatCapacity(uint64_t pairs) { return pairs / (kLargeSplatTiles + 1u) + 1u; }

// The pairs that keep the processors busy for `waves` waves of 20 buckets each, 32 pairs a bucket.
constexpr double kLightBucketWaves = 1.0, kHeavyBucketWaves = 8.0;
inline uint32_t bucketPairs(double waves, double processors, double tiles)
{
	return (uint32_t)std::clamp(std::ceil(32.0 * (waves * (20.0 * processors) - tiles)), 0.0, double(UINT32_MAX));
}

constexpr int kTileSplitPairsCoefficient = 16;
struct ImageTileSplitRule
{
	uint32_t pairs_per_tile_split;
	uint32_t light_pairs;
	uint32_t heavy_pairs;
};
inline ImageTileSplitRule imageTileSplitRule(uint32_t processors, uint32_t tiles)
{
	return {kTileSplitPairsCoefficient * processors, bucketPairs(kLightBucketWaves, processors, tiles),
		bucketPairs(kHeavyBucketWaves, processors, tiles)};
}

// Rounding up adds at most half to the parts of a tile, as it has more than two.
inline uint32_t tileSplitPartCapacity(uint32_t pairs_per_tile_split)
{
	return 3u * pairs_per_tile_split / 2u * (kTileSplitMin + 1u) / kTileSplitMin + 2u;
}

inline uint32_t bucketCapacity(uint32_t pairs, const ImageTileSplitRule& rule, uint32_t tiles)
{
	return tiles + std::max({bucketsOf(std::min(pairs, rule.light_pairs), kMinBucketShift),
		bucketsOf(std::min(pairs, rule.heavy_pairs), kMidBucketShift), bucketsOf(pairs, kMaxBucketShift)});
}
