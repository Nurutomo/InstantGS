typealias AdamStep = AdamValues;
#include "training/adam_step.h"

static const uint kRegisterViews = 2u;
static const uint kStagedViews = VIEWS > kRegisterViews ? VIEWS - kRegisterViews : 1u;
groupshared float sh_batch_view_stage[kStagedViews * 6 * kBlockThreads];
#include "training/sh_stage.h"

void shRestGradient4(uint j, float3 direction[kRegisterViews], float3 color_gradient[kRegisterViews], uint views,
    uint lane, out float3 gradient[4])
{
    [ForceUnroll]
    for (uint k = 0u; k < 4u; ++k)
        gradient[k] = float3(0.0f);
    [ForceUnroll]
    for (uint v = 0u; v < VIEWS; ++v)
    {
        if (v >= kRegisterViews && !viewVisible(views, v))
            continue;
        const float3 direction_v = v < kRegisterViews ? direction[v] : loadStaged(stagedDirection(v, lane));
        const float3 gradient_v = v < kRegisterViews ? color_gradient[v] : loadStaged(stagedGradient(v, lane));
        const float4 basis = shRestBasis4(j, shDirection(direction_v));
        gradient[0] += basis.x * gradient_v;
        gradient[1] += basis.y * gradient_v;
        gradient[2] += basis.z * gradient_v;
        gradient[3] += basis.w * gradient_v;
    }
}

void shAdamStepGaussian(uint idx, uint block, float3 direction[kRegisterViews], float3 color_gradient[kRegisterViews],
    uint views, bool live, bool update)
{
    const uint coefficients = shRestCoefficients(it.sh_degree), lane = blockLane();
    const LaneRates rates = laneRates(it.adam, update, it.adam.sh_step);
    [loop]
    for (uint first = 0u; first < coefficients; first += 4u)
    {
        const uint state = wideWord(idx, 1u + first), state_exp = block * kShMomentExponentWords + 1u + first;
        const uint code = 3u * (first >> 2);
        uint words[4], state_exponents[4], code_exponents[4], codes[3], next_codes[4];
        [ForceUnroll]
        for (uint k = 0u; k < 4u; ++k)
        {
            const bool stored = first + k < coefficients;
            words[k] = live && stored ? loadEvictFirst(sh_moments[state + kExponentBlockGaussians * k]) : 0u;
            state_exponents[k] = stored ? sh_exponents[state_exp + k] : 0u;
            code_exponents[k] = sh_rest[shRestExponentWords(idx) + first + k];
        }
        const uint code_words = shRestWord(code, idx);
        codes[0] = live ? sh_rest[code_words] : 0u;
        codes[1] = live ? sh_rest[code_words + kExponentBlockGaussians] : 0u;
        codes[2] = live ? loadShRestWord(sh_rest, code + 2u, idx) : 0u;
        float3 gradient[4];
        shRestGradient4(first >> 2, direction, color_gradient, views, idx % kBlockThreads, gradient);

        [ForceUnroll]
        for (uint i = 0u; i < 4u; ++i)
        {
            const uint c = first + i;
            const bool stored = c < coefficients;
            RgbMoments s = decodeRgb(words[i], state_exponents[i]);
            float3 x;
            [ForceUnroll]
            for (uint k = 0u; k < 3u; ++k)
                x[k] = float(signedByte(codes[(3u * i + k) / 4u], (3u * i + k) % 4u))
                    * exponentScale(code_exponents[i], k, 0);
            x = sharedSecondMomentStep(it.adam, rates, s, x, gradient[i]);
            const uint4 bits = magnitudeBits(s);
            uint largest[7] = { bits.x, bits.y, bits.z, bits.w, magnitudeBits(x.x), magnitudeBits(x.y),
                magnitudeBits(x.z) };
            blockMax<7>(largest);

            uint next_exponents;
            const uint next_word = encodeRgb(s, { largest[0], largest[1], largest[2], largest[3] },
                roundingBits(it.adam.adam_step, kAdamStreamShRoot + c * kAdamRgbStreamStride, idx), next_exponents);
            if (stored && next_word != words[i])
                storeEvictFirst(sh_moments[state + kExponentBlockGaussians * i], next_word);
            if (stored && lane == c && next_exponents != state_exponents[i])
                sh_exponents[state_exp + i] = next_exponents;

            const uint next_code_exponents = quantizeShCoefficient(x, { largest[4], largest[5], largest[6] },
                it.adam.adam_step, kAdamStreamShRest + c * kAdamRgbStreamStride, idx, next_codes[i]);
            if (stored && lane == c && next_code_exponents != code_exponents[i])
                sh_rest[shRestExponentWords(idx) + c] = next_code_exponents;
        }
        // Three coefficients leave the codes behind them as they are.
        if (first + 3u == coefficients)
            next_codes[3] = codes[2] >> 8;
        sh_rest[code_words] = next_codes[0] | (next_codes[1] << 24);
        sh_rest[code_words + kExponentBlockGaussians] = (next_codes[1] >> 8) | (next_codes[2] << 16);
        storeShRestWord(sh_rest, code + 2u, idx, (next_codes[2] >> 16) | (next_codes[3] << 8));
    }
}

void updateEma(inout float residual, float delta) { residual = fma(-delta, it.adam.ema_weight, residual); }

float opacityEntropy(float p, float raw, uint views, out bool applies)
{
    float inverse_counts = 0.0f;
    [ForceUnroll]
    for (uint v = 0u; v < VIEWS; ++v)
        if (viewVisible(views, v))
            inverse_counts += entropy_reciprocals[v];
    return opacityEntropy(it.adam, p, raw, inverse_counts, applies);
}

void mainAdamStepWarpGaussians<let COMPONENTS : int, let SCALE_DAR : bool>(inout float param[COMPONENTS],
    inout uint code[COMPONENTS], uint exponents, float step_size, uint gaussian, float gradient[COMPONENTS],
    bool update, bool stores, uint stream, float opacity_entropy)
{
    const uint2 record = moment_exponents[exponents >> 1];
    const LaneRates rates = laneRates(it.adam, update, step_size);
    float moment1[COMPONENTS], root[COMPONENTS];
    uint largest[2 * COMPONENTS];
    float4 pair[(COMPONENTS + 1) / 2];
    [ForceUnroll]
    for (int k = 0; k < COMPONENTS; k += 2)
        pair[k >> 1] = dequantizeWord(code[k] | (k + 1 < COMPONENTS ? code[k + 1] << 16 : 0u));
    [ForceUnroll]
    for (int k = 0; k < COMPONENTS; ++k)
    {
        const float4 value = pair[k >> 1];
        moment1[k] = ((k & 1) != 0 ? value.z : value.x) * exponentScale(record.x, uint(k), kCodeShift);
        root[k] = ((k & 1) != 0 ? value.w : value.y) * exponentScale(record.y, uint(k), kCodeShift);
        const float g = gradient[k];
        moment1[k] = fma(1.0f - it.adam.beta1, g, moment1[k] * rates.beta1);
        root[k] = sqrtApprox(fma(1.0f - it.adam.beta2, g * g, root[k] * root[k] * rates.beta2));
        param[k] = adamStepParam(it.adam, param[k], rates.step_size, moment1[k], root[k], SCALE_DAR, opacity_entropy);
        largest[k] = magnitudeBits(moment1[k]);
        largest[COMPONENTS + k] = asuint(root[k]);
    }
    blockMax<2 * COMPONENTS>(largest);
    int m1_exponents[4] = { 0, 0, 0, 0 }, root_exponents[4] = { 0, 0, 0, 0 };
    [ForceUnroll]
    for (int k = 0; k < COMPONENTS; ++k)
    {
        m1_exponents[k] = blockExponent(largest[k]);
        root_exponents[k] = blockExponent(largest[COMPONENTS + k]);
        const uint root_code = roundStochasticNonNegative(root[k] * pow2(-root_exponents[k]),
            roundingBits(it.adam.adam_step, stream + uint(k), gaussian));
        code[k] = quantize(moment1[k], m1_exponents[k], root_code);
    }
    const uint2 next = { packExponents(m1_exponents[0], m1_exponents[1], m1_exponents[2], m1_exponents[3]),
        packExponents(root_exponents[0], root_exponents[1], root_exponents[2], root_exponents[3]) };
    if (stores && blockLane() == 0u && any(next != record))
        moment_exponents[exponents >> 1] = next;
}

void loadMomentWords<let WORDS : int>(uint element, bool live, out uint word[WORDS])
{
    [ForceUnroll]
    for (int i = 0; i < WORDS; ++i)
        word[i] = live ? loadEvictFirst(moments[element + kExponentBlockGaussians * i]) : 0u;
}

void storeMomentWords<let WORDS : int>(uint element, uint word[WORDS], uint next[WORDS], bool stores)
{
    [ForceUnroll]
    for (int i = 0; i < WORDS; ++i)
        if (stores && next[i] != word[i])
            storeEvictFirst(moments[element + kExponentBlockGaussians * i], next[i]);
}

// `stores` is a condition on the stores, not a branch: the reductions behind one make the default step slower.
void scaleRotationAdamStepGaussian(uint idx, uint block, float3 scale_gradient, float4 rotation_gradient, bool stores,
    bool live, bool update)
{
    const float3 scale_raw = update ? loadScale(scaling, idx) : float3(0.0f);
    const float4 rotation_raw = update ? rotation[idx] : float4(0.0f);
    const bool ema = update && it.adam.ema_weight != 0.0f;
    float4 residual = float4(0.0f);
    if (ema)
        residual = float4(unpackHalf2(ema_residual[2u * idx]), unpackHalf2(ema_residual[2u * idx + 1u]));
    const uint element = wideWord(idx, 2u, kMomentWords), exponents = block * kMomentExponentWords;
    uint word[4];
    loadMomentWords(element, live, word);
    uint scale_code[3] = { word[0] & 0xffffu, word[0] >> 16, word[1] & 0xffffu };
    uint rotation_code[4] = { word[1] >> 16, word[2] & 0xffffu, word[2] >> 16, word[3] & 0xffffu };

    float next_scale[3] = { scale_raw.x, scale_raw.y, scale_raw.z };
    mainAdamStepWarpGaussians<3, true>(next_scale, scale_code, exponents + kScaleExponents, it.adam.scale_step, idx,
        { scale_gradient.x, scale_gradient.y, scale_gradient.z }, update, stores, kAdamStreamScale, 0.0f);
    if (update)
        [ForceUnroll]
        for (uint k = 0u; k < 3u; ++k)
        {
            scaling[3u * idx + k] = next_scale[k];
            updateEma(residual[k + 1u], next_scale[k] - scale_raw[k]);
        }
    if (ema)
    {
        ema_residual[2u * idx] = packHalf2(residual.x, residual.y);
        ema_residual[2u * idx + 1u] = packHalf2(residual.z, residual.w);
    }

    float next_rotation[4] = { rotation_raw.x, rotation_raw.y, rotation_raw.z, rotation_raw.w };
    mainAdamStepWarpGaussians<4, false>(next_rotation, rotation_code, exponents + kRotationExponents,
        it.adam.rotation_step, idx,
        { rotation_gradient.x, rotation_gradient.y, rotation_gradient.z, rotation_gradient.w }, update, stores,
        kAdamStreamRotation, 0.0f);
    if (update)
        rotation[idx] = float4(next_rotation[0], next_rotation[1], next_rotation[2], next_rotation[3]);

    const uint next[4] = { scale_code[0] | (scale_code[1] << 16), scale_code[2] | (rotation_code[0] << 16),
        rotation_code[1] | (rotation_code[2] << 16), rotation_code[3] | (word[3] & 0xffff0000u) };
    storeMomentWords(element, word, next, stores);
}

void xyzOpacityAdamStepGaussian(uint idx, uint block, float3 mean_gradient, bool stores, bool live, bool update,
    bool update_opacity, bool stores_opacity, float opacity_gradient, float opacity_entropy)
{
    const float4 position = update_opacity ? pos_opacity[idx] : float4(0.0f);
    const bool ema = update_opacity && it.adam.ema_weight != 0.0f;
    float2 residual = ema ? unpackHalf2(ema_residual[2u * idx]) : float2(0.0f);
    const uint element = wideWord(idx, 0u, kMomentWords), exponents = block * kMomentExponentWords;
    uint word[2];
    loadMomentWords(element, live, word);
    uint xyz_code[3] = { word[0] & 0xffffu, word[0] >> 16, word[1] & 0xffffu }, opacity_code[1] = { word[1] >> 16 };
    float next_xyz[3] = { position.x, position.y, position.z }, next_opacity[1] = { position.w };
    mainAdamStepWarpGaussians<3, false>(next_xyz, xyz_code, exponents + kXyzExponents, it.adam.xyz_step, idx,
        { mean_gradient.x, mean_gradient.y, mean_gradient.z }, update, stores, kAdamStreamXyz, 0.0f);
    mainAdamStepWarpGaussians<1, false>(next_opacity, opacity_code, exponents + kOpacityExponents, it.adam.opacity_step,
        idx, { opacity_gradient }, update_opacity, stores_opacity, kAdamStreamOpacity, opacity_entropy);
    if (update_opacity)
    {
        updateEma(residual.x, next_opacity[0] - position.w);
        pos_opacity[idx] = float4(next_xyz[0], next_xyz[1], next_xyz[2], next_opacity[0]);
    }
    if (ema)
        ema_residual[2u * idx] = packHalf2(residual.x, residual.y);

    const uint z_code = stores ? xyz_code[2] : word[1] & 0xffffu;
    const uint o_code = stores_opacity ? opacity_code[0] : word[1] >> 16;
    const uint next[2] = { xyz_code[0] | (xyz_code[1] << 16), z_code | (o_code << 16) };
    if (stores && next[0] != word[0])
        storeEvictFirst(moments[element], next[0]);
    if (next[1] != word[1])
        storeEvictFirst(moments[element + kExponentBlockGaussians], next[1]);
}

void dcAdamStepGaussian(uint idx, uint block, float3 gradient, bool stores, bool live, bool update)
{
    const uint word = live ? loadEvictFirst(sh_moments[wideWord(idx, 0u)]) : 0u;
    const uint exponents = sh_exponents[block * kShMomentExponentWords];
    RgbMoments s = decodeRgb(word, exponents);
    const float3 old_dc = update ? float3(dc[3u * idx], dc[3u * idx + 1u], dc[3u * idx + 2u]) : float3(0.0f);
    const float3 next_dc = sharedSecondMomentStep(it.adam, laneRates(it.adam, update, it.adam.dc_step), s, old_dc,
        gradient);
    if (update)
        [ForceUnroll]
        for (uint k = 0u; k < 3u; ++k)
            dc[3u * idx + k] = next_dc[k];
    const uint4 bits = magnitudeBits(s);
    uint largest[4] = { bits.x, bits.y, bits.z, bits.w };
    blockMax<4>(largest);
    uint next_exponents;
    const uint next_word = encodeRgb(s, largest, roundingBits(it.adam.adam_step, kAdamStreamDc, idx), next_exponents);
    if (stores && next_word != word)
        storeEvictFirst(sh_moments[wideWord(idx, 0u)], next_word);
    if (stores && blockLane() == 0u && next_exponents != exponents)
        sh_exponents[block * kShMomentExponentWords] = next_exponents;
}
