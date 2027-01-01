#pragma once

#include "common/contract.h"

#ifdef __cplusplus
namespace igs {
#endif

// Words of the buffer `status`. The next draw must find the counts at 0.
IGS_CONST uint TS_PAIRS = 0u, TS_SPILLED = 1u, TS_DEEP = 2u, TS_LARGE = 3u, TS_VISIBLE = 4u, TS_VIEW_VISIBLE = 5u;
IGS_CONST uint TS_LONG_TILES = TS_VIEW_VISIBLE + kMaxBatchViews, TS_IND_LONG = TS_LONG_TILES + 1u;
IGS_CONST uint TS_IND_SPILL = TS_IND_LONG + 3u, TS_COUNTS = TS_IND_SPILL + 3u;
// The plan of the tiles, which place_tiles sets back.
IGS_CONST uint TS_OVERFLOW = TS_COUNTS, TS_SPLIT_LEN = TS_COUNTS + 1u, TS_BUCKET_SHIFT = TS_COUNTS + 2u;
IGS_CONST uint TS_FAULT = TS_COUNTS + 3u, TS_RENDER_WORK = TS_COUNTS + 4u, TS_LIVE_BUCKETS = TS_COUNTS + 5u;
IGS_CONST uint TS_IND_PARTS = TS_COUNTS + 6u, TS_IND_CLEAR = TS_COUNTS + 9u, TS_IND_BACKWARD = TS_COUNTS + 12u;
IGS_CONST uint TS_BUCKET_LISTS = TS_COUNTS + 15u;
IGS_CONST uint TS_WORDS = TS_BUCKET_LISTS + kBucketLists;
struct ReadbackSlot { uint pairs, splats, overflow; };

IGS_CONST uint FAULT_WAIT = 1u;

#ifdef __cplusplus
}
#endif
