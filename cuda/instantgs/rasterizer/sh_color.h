#pragma once

IGS_DEVICE vec3 computeColorFromSH(const vec3 dc, const ShRestSource sh_rest, const uint32_t idx, const int deg,
	const vec3 pos, const vec3 campos, IGS_INOUT(uint32_t) clamp_bits)
{
	vec3 result = SH_C0 * dc;
	if (deg > 0)
	{
		const ShDirection d = shDirection(viewDirection(pos - campos).direction);
		IGS_UNROLL
		for (int k = 0; k < kShRestCoefficients; ++k)
		{
			if (restCoefficientsEnd(k, deg))
				break;
			result = result + shRestBasis(k, d) * loadShRest(sh_rest, idx, k);
		}
	}
	result += 0.5f;
	clamp_bits = (result.x < 0.0f ? 1u : 0u) | (result.y < 0.0f ? 2u : 0u) | (result.z < 0.0f ? 4u : 0u);
	return vec3(result.x < 0.0f ? 0.0f : result.x, result.y < 0.0f ? 0.0f : result.y,
		result.z < 0.0f ? 0.0f : result.z);
}
