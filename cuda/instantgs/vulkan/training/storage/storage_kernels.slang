#include "densification_kernels.h"
#include "block32.slang"
#include "quantization.slang"
#include "layout.slang"
#include "gaussian.slang"

#if defined(GATHER_GAUSSIANS) || defined(GATHER_GAUSSIAN_ADAM_STATES)
// A new Gaussian g takes entry = sort_value[g]: the old index; bit 31: its history restarts.
[[vk::binding(1, 0)]] StructuredBuffer<uint> event;
[[vk::binding(2, 0)]] StructuredBuffer<uint> sort_value;
[[vk::binding(3, 0)]] StructuredBuffer<uint> append_source;

#ifdef GATHER_GAUSSIANS
[[vk::binding(4, 0)]] StructuredBuffer<float4> pos_opacity;
[[vk::binding(5, 0)]] StructuredBuffer<uint> scaling;
[[vk::binding(6, 0)]] StructuredBuffer<uint> sh_rest;
[[vk::binding(7, 0)]] StructuredBuffer<uint> freq_stats;
[[vk::binding(8, 0)]] StructuredBuffer<uint> probe_slot;
[[vk::binding(9, 0)]] RWStructuredBuffer<float4> pos_opacity_out;
[[vk::binding(10, 0)]] RWStructuredBuffer<uint> scaling_out;
[[vk::binding(11, 0)]] RWStructuredBuffer<uint> sh_rest_out;
[[vk::binding(12, 0)]] RWStructuredBuffer<uint> freq_stats_out;
[[vk::binding(13, 0)]] RWStructuredBuffer<uint> probe_slot_out;
[[vk::binding(14, 0)]] StructuredBuffer<uint> dc;
[[vk::binding(15, 0)]] RWStructuredBuffer<uint> dc_out;
#else
[[vk::binding(4, 0)]] StructuredBuffer<float4> rotation;
[[vk::binding(5, 0)]] StructuredBuffer<uint> densification_stats;
[[vk::binding(6, 0)]] StructuredBuffer<uint> moments;
[[vk::binding(7, 0)]] StructuredBuffer<uint2> moment_exponents;
[[vk::binding(8, 0)]] StructuredBuffer<uint> sh_moments;
[[vk::binding(9, 0)]] StructuredBuffer<uint> sh_exponents;
[[vk::binding(10, 0)]] RWStructuredBuffer<float4> rotation_out;
[[vk::binding(11, 0)]] RWStructuredBuffer<uint> densification_stats_out;
[[vk::binding(12, 0)]] RWStructuredBuffer<uint> moments_out;
[[vk::binding(13, 0)]] RWStructuredBuffer<uint2> moment_exponents_out;
[[vk::binding(14, 0)]] RWStructuredBuffer<uint> sh_moments_out;
[[vk::binding(15, 0)]] RWStructuredBuffer<uint> sh_exponents_out;
#endif

struct GatherRow
{
    uint gaussian, source, appearance_source, block, lane;
    bool live, block_used, reset;
};

GatherRow gatherRow(uint3 gid, uint local_index)
{
    GatherRow row;
    row.block = groupIndex(gid) * (kBlockThreads / kExponentBlockGaussians) + blockStart(local_index);
    row.lane = blockLane();
    row.gaussian = kExponentBlockGaussians * row.block + row.lane;
    row.live = row.gaussian < event[kEvSurvivors];
    row.block_used = kExponentBlockGaussians * row.block < event[kEvSurvivors];
    const uint entry = row.live ? sort_value[row.gaussian] : 0u;
    row.source = entry & ~kMomentReset;
    row.reset = (entry & kMomentReset) != 0u;
    row.appearance_source = row.source >= ev.P ? append_source[row.source - ev.P] : row.source;
    return row;
}

#ifdef GATHER_GAUSSIANS
void shRestGatherWarp(GatherRow row)
{
    [loop]
    for (uint first = 0u; first < kShRestCoefficients; first += 4u)
    {
        float3 values[4];
        uint largest[12];
        [ForceUnroll]
        for (uint i = 0u; i < 4u; ++i)
        {
            values[i] = row.live && first + i < ev.sh_coefficients
                ? loadShRest(sh_rest, row.appearance_source, first + i) : float3(0.0f);
            [ForceUnroll]
            for (uint k = 0u; k < 3u; ++k)
                largest[3u * i + k] = magnitudeBits(values[i][k]);
        }
        blockMax<12>(largest);
        uint3 codes = uint3(0u);
        [ForceUnroll]
        for (uint i = 0u; i < 4u; ++i)
        {
            const uint c = first + i;
            uint next_codes;
            const uint exponents = quantizeShCoefficient(values[i],
                { largest[3u * i], largest[3u * i + 1u], largest[3u * i + 2u] }, ev.iteration,
                kGatherStreamShRest + c * kAdamRgbStreamStride, row.gaussian, next_codes);
            codes = pushCoefficient(codes, next_codes);
            if (row.lane == c)
                sh_rest_out[shRestExponentWords(row.gaussian) + c] = exponents;
        }
        [ForceUnroll]
        for (uint k = 0u; k < 3u; ++k)
            storeShRestWord(sh_rest_out, 3u * (first >> 2) + k, row.gaussian, codes[k]);
    }
}

[shader("compute")]
[numthreads(kBlockThreads, 1, 1)]
void main(uint3 gid : SV_GroupID, uint local_index : SV_GroupIndex)
{
    setFloatModes();
    const GatherRow row = gatherRow(gid, local_index);
    if (!row.block_used)
        return;
    shRestGatherWarp(row);
    if (!row.live)
        return;
    const uint gaussian = row.gaussian, source = row.source;
    const bool structure = ev.structure != 0u;
    float4 p = pos_opacity[source];
    if (structure)
        p.w = logitApprox(minPropagateNaN(sigmoidApprox(p.w), kOpacityCeiling));
    pos_opacity_out[gaussian] = p;
    static_assert(kFreqStatsWords == 3, "the frequency statistics move in the loop of the scales");
    [ForceUnroll]
    for (uint c = 0u; c < 3u; ++c)
    {
        scaling_out[3u * gaussian + c] = scaling[3u * source + c];
        dc_out[3u * gaussian + c] = dc[3u * row.appearance_source + c];
        if (ev.structure_stats != 0u && !structure)
            freq_stats_out[kFreqStatsWords * gaussian + c] = row.reset ? 0u : freq_stats[kFreqStatsWords * source + c];
    }
    if (ev.structure_stats != 0u && ev.probes != 0u)
        probe_slot_out[gaussian] = structure ? gaussian : source >= ev.P ? ev.probe_used + (source - ev.P)
            : probe_slot[source];
}
#else
void shAdamGatherWarp(GatherRow row)
{
    [loop]
    for (uint first = 0u; first < kShMomentExponentWords; first += 4u)
    {
        RgbMoments s[4];
        uint largest[16];
        [ForceUnroll]
        for (uint i = 0u; i < 4u; ++i)
        {
            const uint j = first + i;
            const bool load = row.live && !row.reset && j <= ev.sh_coefficients;
            s[i] = decodeRgb(load ? sh_moments[wideWord(row.source, j)] : 0u,
                load ? sh_exponents[kShMomentExponentWords * (row.source / kExponentBlockGaussians) + j] : 0u);
            const uint4 bits = magnitudeBits(s[i]);
            [ForceUnroll]
            for (uint c = 0u; c < 4u; ++c)
                largest[4u * i + c] = bits[c];
        }
        blockMax<16>(largest);
        [ForceUnroll]
        for (uint i = 0u; i < 4u; ++i)
        {
            const uint j = first + i;
            uint next_exponents;
            const uint next_word = encodeRgb(s[i],
                { largest[4u * i], largest[4u * i + 1u], largest[4u * i + 2u], largest[4u * i + 3u] },
                roundingBits(ev.iteration, kGatherStreamShRoot + j, row.gaussian), next_exponents);
            if (row.live)
                sh_moments_out[wideWord(row.gaussian, j)] = next_word;
            if (row.lane == j)
                sh_exponents_out[kShMomentExponentWords * row.block + j] = next_exponents;
        }
    }
}

void adamGatherWarp(GatherRow row)
{
    float moment1[kMomentComponents], root[kMomentComponents];
    uint largest[2 * kMomentComponents];
    uint old_word[kMomentWords] = {}, word[kMomentWords] = {};
    uint2 old_record[kMomentExponentWords / 2] = {}, record[kMomentExponentWords / 2] = {};
    if (row.live && !row.reset)
    {
        [ForceUnroll]
        for (uint w = 0u; w < kMomentWords; ++w)
            old_word[w] = moments[wideWord(row.source, w, kMomentWords)];
        [ForceUnroll]
        for (uint field = 0u; field < kMomentExponentWords / 2; ++field)
            old_record[field] = moment_exponents[
                kMomentExponentWords / 2 * (row.source / kExponentBlockGaussians) + field];
    }
    [ForceUnroll]
    for (uint n = 0u; n < kMomentComponents; ++n)
    {
        const uint field = momentField(n), c = momentComponent(n);
        dequantize(old_word[n / 2u] >> (16u * (n & 1u)), old_record[field], c, moment1[n], root[n]);
        largest[2u * n] = magnitudeBits(moment1[n]);
        largest[2u * n + 1u] = asuint(root[n]);
    }
    blockMax<2 * kMomentComponents>(largest);
    [ForceUnroll]
    for (uint n = 0u; n < kMomentComponents; ++n)
    {
        const uint field = momentField(n), c = momentComponent(n);
        const int m1_exponent = blockExponent(largest[2u * n]), root_exponent = blockExponent(largest[2u * n + 1u]);
        record[field].x |= (uint(m1_exponent) & 0xffu) << (8u * c);
        record[field].y |= (uint(root_exponent) & 0xffu) << (8u * c);
        const uint root_code = roundStochasticNonNegative(root[n] * pow2(-root_exponent),
            roundingBits(ev.iteration, kGatherStreamMainRoot + 4u * field + c, row.gaussian));
        word[n / 2u] |= quantize(moment1[n], m1_exponent, root_code) << (16u * (n & 1u));
    }
    [ForceUnroll]
    for (uint w = 0u; w < kMomentWords; ++w)
        if (row.live)
            moments_out[wideWord(row.gaussian, w, kMomentWords)] = word[w];
    [ForceUnroll]
    for (uint field = 0u; field < kMomentExponentWords / 2; ++field)
        if (row.lane == field)
            moment_exponents_out[kMomentExponentWords / 2 * row.block + field] = record[field];
}

[shader("compute")]
[numthreads(kBlockThreads, 1, 1)]
void main(uint3 gid : SV_GroupID, uint local_index : SV_GroupIndex)
{
    setFloatModes();
    const GatherRow row = gatherRow(gid, local_index);
    if (!row.block_used)
        return;
    if (row.live)
        rotation_out[row.gaussian] = rotation[row.appearance_source];
    if (row.live && ev.density_stats != 0u && ev.structure == 0u)
        [ForceUnroll]
        for (uint c = 0u; c < kDensificationStatsWords; ++c)
        {
            const uint word = densification_stats[kDensificationStatsWords * row.source + c];
            densification_stats_out[kDensificationStatsWords * row.gaussian + c] =
                ev.long_axis != 0u ? resetDensificationStatsWord(word, c, row.reset, ev.iteration) : word;
        }
    if (ev.structure != 0u)
        return;
    adamGatherWarp(row);
    shAdamGatherWarp(row);
}
#endif
#endif

#ifdef COMPACT_PROBE_TENSORS
[[vk::binding(1, 0)]] RWStructuredBuffer<uint> probe_slot;
[[vk::binding(2, 0)]] StructuredBuffer<uint> probe_count;
[[vk::binding(3, 0)]] StructuredBuffer<uint> probe_lossgrad;
[[vk::binding(4, 0)]] RWStructuredBuffer<uint> probe_count_out;
[[vk::binding(5, 0)]] RWStructuredBuffer<uint> probe_lossgrad_out;

[shader("compute")]
[numthreads(kDensityThreads, 1, 1)]
void main(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID)
{
    const uint i = groupIndex(gid) * kDensityThreads + tid.x;
    if (i >= ev.P)
        return;
    const uint slot = probe_slot[i];
    for (uint c = 0u; c < kProbeCells; ++c)
    {
        probe_count_out[kProbeCells * i + c] = probe_count[kProbeCells * slot + c];
        probe_lossgrad_out[kProbeCells * i + c] = probe_lossgrad[kProbeCells * slot + c];
    }
    probe_slot[i] = i;
}
#endif

#ifdef DECAY_OPACITY
[[vk::binding(1, 0)]] RWStructuredBuffer<float4> pos_opacity;

[shader("compute")]
[numthreads(kDensityThreads, 1, 1)]
void main(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID)
{
    setFloatModes();
    const uint i = groupIndex(gid) * kDensityThreads + tid.x;
    if (i >= ev.P)
        return;
    pos_opacity[i].w = logitApprox(sigmoidApprox(pos_opacity[i].w) * ev.opacity_decay);
}
#endif
