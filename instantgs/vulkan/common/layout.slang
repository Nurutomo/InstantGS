#pragma once
#include "block32.slang"
#include "quantization.slang"

uint wideWord(uint gaussian, uint w, uint words = kShRestCoefficients + 1)
{
    return (gaussian & ~31u) * words + (w << 5) + (gaussian & 31u);
}

// A block holds the words of its SH codes, the last bytes of its Gaussians, then a word of exponents a coefficient.
uint shRestWord(uint word, uint gaussian)
{
    return (gaussian >> 5) * kShRestBlockWords + (word << 5) + (gaussian & 31u);
}

uint shRestExponentWords(uint gaussian) { return shRestWord(kShRestWords, gaussian & ~31u) + 8u; }

uint loadShRestWord<Words : IArray<uint>>(Words sh_rest, uint word, uint gaussian)
{
    return word < kShRestWords ? sh_rest[shRestWord(word, gaussian)]
        : (sh_rest[shRestWord(kShRestWords, gaussian & ~31u) + (gaussian & 31u) / 4u] >> (8u * (gaussian & 3u))) & 255u;
}

// Every Gaussian of a block calls it with the same word.
void storeShRestWord(RWStructuredBuffer<uint> sh_rest, uint word, uint gaussian, uint codes)
{
    const bool last = word == kShRestWords;
    if (last)
        codes = blockBytes(codes);
    if (!last || (gaussian & 31u) < 8u)
        sh_rest[shRestWord(word, gaussian)] = codes;
}

float3 loadShRest<Words : IArray<uint>>(Words sh_rest, uint gaussian, uint c)
{
    const uint exponents = sh_rest[shRestExponentWords(gaussian) + c];
    float3 value;
    [ForceUnroll]
    for (uint k = 0u; k < 3u; ++k)
    {
        const uint byte = 3u * c + k;
        const int code = signedByte(loadShRestWord(sh_rest, byte / 4u, gaussian), byte % 4u);
        value[k] = float(code) * exponentScale(exponents, k, 0);
    }
    return value;
}

struct DensificationStats { float xyz_gradient_accum, xyz_gradient_accum_abs; uint meta; };
DensificationStats loadDensificationStats<Words : IArray<uint>>(Words rows, uint idx)
{
    static_assert(sizeof(DensificationStats) == kDensificationStatsWords * sizeof(int), "DensificationStats row width");
    return { asfloat(rows[kDensificationStatsWords * idx]), asfloat(rows[kDensificationStatsWords * idx + 1u]),
        rows[kDensificationStatsWords * idx + 2u] };
}
void storeDensificationStats(RWStructuredBuffer<uint> rows, uint idx, DensificationStats stats)
{
    rows[kDensificationStatsWords * idx] = asuint(stats.xyz_gradient_accum);
    rows[kDensificationStatsWords * idx + 1u] = asuint(stats.xyz_gradient_accum_abs);
    rows[kDensificationStatsWords * idx + 2u] = stats.meta;
}

struct FreqStats { uint accum_view_count, eta_high_count, eta_low_count; uint3 split_k; };
FreqStats loadFreqStats<Words : IArray<uint>>(Words rows, uint idx)
{
    const uint3 words = uint3(rows[kFreqStatsWords * idx], rows[kFreqStatsWords * idx + 1u],
        rows[kFreqStatsWords * idx + 2u]);
    return { words.x & 0xffffu, words.x >> 16, words.y & 0xffffu,
        uint3(words.y >> 16, words.z & 0xffffu, words.z >> 16) };
}
void storeFreqStats(RWStructuredBuffer<uint> rows, uint idx, FreqStats stats)
{
    rows[kFreqStatsWords * idx] = (stats.accum_view_count & 0xffffu) | (stats.eta_high_count << 16);
    rows[kFreqStatsWords * idx + 1u] = (stats.eta_low_count & 0xffffu) | (stats.split_k.x << 16);
    rows[kFreqStatsWords * idx + 2u] = stats.split_k.y | (stats.split_k.z << 16);
}
