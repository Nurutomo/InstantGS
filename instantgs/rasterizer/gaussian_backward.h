#pragma once

IGS_DEVICE vec3 computeColorFromSHPositionGradient(const int degree, const vec3 mean, const vec3 campos,
	const vec3 sh[kShRestCoefficients], const vec3 color_gradient, IGS_INOUT(vec3) direction)
{
	const ViewDirection view = viewDirection(mean - campos);
	direction = view.direction;
	const ShDirection d = shDirection(direction);
	vec3 dL_ddir = vec3(0.0f);
	// AMD's own driver keeps a loop with an early end, and with it the coefficients in memory.
	IGS_FORCE_UNROLL
	for (int band = 1; band <= kShMaxDegree; ++band)
		if (band <= degree)
			IGS_FORCE_UNROLL
			for (int k = band * band - 1; k < band * (band + 2); ++k)
			{
				const ShRestTerm term = shRestTerm(k, d);
				dL_ddir += term.coefficient * dot(sh[k], color_gradient) * term.derivative;
			}
	return dnormvdv(direction, dL_ddir, view.inverse_length);
}

// Rounded as the projection stores it: a conic other than the drawn one would show in a needle's gradient.
IGS_DEVICE ConicCholesky drawnConic(const float4 cov)
{
	const float2 no_mean = {0.0f, 0.0f};
	const ConicCholesky factor = conicCholesky(cov, rcpApprox(determinant(cov)));
	return unpackCholesky(packConicOpacity(no_mean, factor, 0.0f));
}

IGS_DEVICE vec3 computeCov2DBackward(const float3 mean, const vec3 scale, IGS_IN(mat3) R,
	IGS_IN(ViewIntrinsics) intrinsics, const ViewMatrix view, IGS_IN(Mean2DConicColorGrad) splat_grad,
	IGS_INOUT(mat3) grad_scaled_rotation, IGS_INOUT(float2) grad2d, IGS_INOUT(float4) cov2D_depth,
	IGS_INOUT(float) inv_filter_opacity)
{
	const float3 dL_dconic = splat_grad.dL_dconic2D;
	const float3 mean_view = transformPoint4x3(mean, view);

	const float inv_tz = rcpApprox(mean_view.z);  // The bits of the projection, which drawnConic repeats.
	const float2 ratios = perspectiveRatios(mean_view, inv_tz);
	const float3 t = clampCovarianceMean(ratios, mean_view.z, intrinsics);

	const ProjectedCov pc = projectCov(t, inv_tz, intrinsics, scale, R, view);
	const float3 cov = covarianceEntries(pc);
	cov2D_depth = {cov.x + kFilterVariance, cov.y, cov.z + kFilterVariance, mean_view.z};
	// The conic is (dx + m dy)^2 / e + dy^2 / c, e the variance of x + m y: no large terms cancel in a needle.
	const float root_c = rsqrtApprox(cov2D_depth.z), inv_c = root_c * root_c;
	const float m = -cov.y * inv_c;
	const vec3 u0 = pc.u0 + m * pc.u1, u1 = pc.u1;
	const vec3 T0 = pc.T0 + m * pc.T1, T1 = pc.T1;
	const float inv_e = rcpPositive(dot(u0, u0) + kFilterVariance * (1.0f + m * m));
	// The raw opacity takes the gradient of the drawn one: the filter's factor between them is left out of the chain.
	inv_filter_opacity = rsqrtApprox(unfilteredDeterminant(cov) * inv_e * inv_c);
	const float2 offset = splat_grad.dL_dmean2D;
	const ConicCholesky conic = drawnConic(cov2D_depth);
	const float along = fma(conic.s, offset.x, conic.w * offset.y);
	grad2d.x = conic.s * along;
	grad2d.y = fma(conic.w, along, conic.t * conic.t * offset.y);
	const float cross = dL_dconic.y + m * dL_dconic.z;
	const float g00 = -2.0f * inv_e * inv_e * (dL_dconic.x + m * (dL_dconic.y + cross));
	const float g01 = -2.0f * inv_e * inv_c * cross;
	const float g11 = -2.0f * inv_c * inv_c * dL_dconic.z;
	const vec3 dL_du0 = g00 * u0 + g01 * u1;
	const vec3 dL_du1 = g01 * u0 + g11 * u1;
	for (int k = 0; k < 3; ++k)
	{
		grad_scaled_rotation[k] += dL_du0 * T0[k];
		grad_scaled_rotation[k] += dL_du1 * T1[k];
	}

	const vec3 depth_axis = projectAxis(scale, R, vec3(at(view, 2), at(view, 6), at(view, 10)));
	const float dL_dJ02 = dot(depth_axis, dL_du0);
	const float dL_dJ12 = m * dL_dJ02 + dot(depth_axis, dL_du1);
	const float cov_x = abs(ratios.x) > intrinsics.limx ? 0.0f : inv_tz * dL_dJ02;
	const float cov_y = abs(ratios.y) > intrinsics.limy ? 0.0f : inv_tz * dL_dJ12;
	const float dL_dtx = intrinsics.focal_x * inv_tz * (2.0f * grad2d.x - cov_x);
	const float dL_dty = intrinsics.focal_y * inv_tz * (2.0f * grad2d.y - cov_y);
	// Along a camera ray the projected mean is fixed and unfiltered covariance scales as z^-2.
	const float radial = dot(u0, dL_du0) + dot(u1, dL_du1);
	const float dL_dtz = -inv_tz * radial - (ratios.x * dL_dtx + ratios.y * dL_dty);

	return transformVec4x3Transpose({dL_dtx, dL_dty, dL_dtz}, view);
}

struct GaussianActivations
{
	vec3 scale;
	vec4 rotation;
	float rotation_inv_norm;
	bool rotation_clamped;
};

IGS_DEVICE GaussianActivations activateGaussian(const vec3 scale_raw, const vec4 rotation_raw)
{
	const float norm_squared = rotationNormSquared(rotation_raw);
	const float inv_norm = rotationInverseNorm(norm_squared);
	return {activateScale(scale_raw), rotation_raw * inv_norm, inv_norm, norm_squared < kRotationNormSquaredFloor};
}

IGS_DEVICE vec4 quaternionNormalizationBackward(const vec4 rotation, const float inv_norm, const vec4 grad_normalized,
	const bool clamped)
{
	const float g_dot_q = clamped ? 0.0f : dot(grad_normalized, rotation);
	return (grad_normalized - rotation * g_dot_q) * inv_norm;
}

IGS_DEVICE void scaleRotationGrad(IGS_IN(GaussianActivations) act, IGS_IN(mat3) R, IGS_IN(mat3) grad_scaled_rotation,
	IGS_INOUT(vec3) grad_scale, IGS_INOUT(vec4) grad_rotation)
{
	const mat3 Rt = transpose(R);
	const mat3 dL_dMt = transpose(grad_scaled_rotation);
	const mat3 dL_dRt = mat3(dL_dMt[0] * act.scale.x, dL_dMt[1] * act.scale.y, dL_dMt[2] * act.scale.z);
	grad_scale = vec3(dot(Rt[0], dL_dRt[0]), dot(Rt[1], dL_dRt[1]), dot(Rt[2], dL_dRt[2]));
	const vec4 grad_normalized = quatToRotationBackward(act.rotation, dL_dRt);
	grad_rotation = quaternionNormalizationBackward(act.rotation, act.rotation_inv_norm, grad_normalized,
		act.rotation_clamped);
}

// No gradient for a channel that the projection clamped at 0.
IGS_DEVICE vec3 colorGradient(const vec3 dL_dRGB, const uint4 clamped, const uint32_t idx)
{
	const uint32_t bit = 1u << (idx & 31u);
	return {(clamped.x & bit) != 0u ? 0.0f : dL_dRGB.x, (clamped.y & bit) != 0u ? 0.0f : dL_dRGB.y,
		(clamped.z & bit) != 0u ? 0.0f : dL_dRGB.z};
}
