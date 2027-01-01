// Shuffles from past the last lane give undefined values, only in columns that this strip does not write.
#include "contract.slang"
#include "training/loss_math.h"

[[vk::binding(1, 0)]] StructuredBuffer<uint> image;
[[vk::binding(2, 0)]] RWStructuredBuffer<uint> dL_dpixels_px2;

static const int kStripColumns = LOSS_SUBGROUP - 2 * kStripHalo;

float shiftDown(float value, constexpr int delta)
{
    return spirv_asm
    {
        OpCapability GroupNonUniformShuffleRelative;
        result:$$float = OpGroupNonUniformShuffleDown Subgroup $value $(uint(delta));
    };
}

float negatedProduct(float a, float b) { return -a * b; }

struct RowPair
{
    uint image;
    uint2 target;
};

RowPair loadRows(const Ptr<uint8_t, Access.Read> target, const bool reads, const int y, const int px2, const int pixel)
{
    RowPair rows = {};
    if (reads && uint(y) < it.H)
    {
        rows.image = image[px2];
        rows.target.x = target[pixel];
        if (y + 1 < int(it.H))
            rows.target.y = target[pixel + int(it.W)];
    }
    return rows;
}

[shader("compute")]
[numthreads(2 * LOSS_SUBGROUP, 1, 1)]
void main(uint3 gid : SV_GroupID)
{
    setHalfModes();
    const int W = int(it.W), H = int(it.H);
    const int lane = int(WaveGetLaneIndex());
    const uint strips_x = blocksFor(it.W, uint(kStripColumns));
    // The maximum of equal values: one for the whole wave.
    const uint strip = WaveActiveMax(2u * gid.x + WaveGetWaveIndex());
    uint strip_x;
    const int y0 = int(divide(strip, { strips_x, it.strips_x_reciprocal }, strip_x) * it.strip_rows);
    if (y0 >= H)
        return;
    const int x = int(strip_x) * kStripColumns + lane - kStripHalo;
    const bool reads = uint(x) < uint(W), inside_x = uint(x + 1) < uint(W);
    const bool writes = lane < kStripColumns && x + kStripHalo < W;
    const int y_end = min(y0 + int(it.strip_rows), (H + 1) & ~1) + kStripHalo;

    const uint plane = 3u * it.views - 1u - gid.y, view = plane / 3u, channel = plane - view * 3u;
    const Ptr<uint8_t, Access.Read> target = bit_cast<Ptr<uint8_t, Access.Read>>(uint2(it.cams[view].gt_lo,
        it.cams[view].gt_hi));

    LossRows rows = {};
    int px2 = (int(plane * pixel2Rows(it.H)) + (y0 >> 1)) * W + x, pixel = (int(channel) * H + y0) * W + x;
    const RowPair halo = loadRows(target, reads, y0 - kStripHalo, px2 - W, pixel - 2 * W);
    sumRow(rows.sums, rowTaps(unpackHalf2(halo.image).x, halo.target.x));
    sumRow(rows.sums, rowTaps(unpackHalf2(halo.image).y, halo.target.y));
    for (int y = y0; y < y_end; y += 2, px2 += W, pixel += 2 * W)
    {
        const RowPair pair = loadRows(target, reads, y, px2, pixel);
        const float2 image_rows = { unpackHalf2(pair.image).x, y + 1 < H ? unpackHalf2(pair.image).y : 0.0f };
        const Taps taps[2] = { rowTaps(image_rows[0], pair.target[0]), rowTaps(image_rows[1], pair.target[1]) };
        const RowSums sums[2] = { sumRow(rows.sums, taps[0]), sumRow(rows.sums, taps[1]) };
        float grad[2];
        [ForceUnroll]
        for (int o = 0; o < 2; ++o)
        {
            const bool inside = inside_x && uint(y + o - 1) < uint(H);
            grad[o] = filteredGradient(rows, it.loss, sums[o], o, inside);
        }
        if (writes && y > y0)
            dL_dpixels_px2[px2 - W + kStripHalo] = packHalf2(grad[0], grad[1]);
    }
}
