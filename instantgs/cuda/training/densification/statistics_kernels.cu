#include "training/densification/statistics_kernels.h"
#include "rasterizer/projection.cuh"
#include "training/densification/frequency.h"
namespace
{
__device__ __forceinline__ bool activeGaussian(const FreqStatsArgs& a, const int idx, const size_t splat)
{
	const float max_T = a.dL_dopacity[splat * opacityStride(true, true) + kMaxTHit], opacity = a.pos_opacity[idx].w;
	const float2 d = *reinterpret_cast<const float2*>(a.dL_dmean2D_conic_color + splat * kRecordFloats);
	return max_T != 0.0f && sigmoidApprox(opacity) > a.freq.opacity_threshold
		&& d.x * d.x + d.y * d.y > a.freq.grad_threshold2;
}

struct Geometry
{
	mat3 rotation;
	vec3 scale;
};

__device__ __forceinline__ void accumulateFreqCamera(const FreqStatsArgs& a, const FreqCamera& cam, const int idx,
	const size_t splat, const Geometry& geometry, FreqStats& stats)
{
	const float* __restrict__ c = a.dL_dmean2D_conic_color + splat * kRecordFloats + kCov2DDepth;
	const float2 mean2D = a.means2D_conic_opacity[splat].xy;
	const float2 sampled = splatSample(mean2D, c[0], c[1], c[2],
		hashNormal2(cam.seed_hash[0], cam.seed_hash[1], (unsigned int)idx));
	const float inv_wavelength_min = sampleFrequency(cam.map, sampled.x, sampled.y, a.W, a.H);

	const ProjectionJacobian J = projectionJacobian(cam, (mean2D.x - imageCentre(a.W)) * cam.inv_focal_x,
		(mean2D.y - imageCentre(a.H)) * cam.inv_focal_y, rcpApprox(c[3]));
	const vec3 a2 = projectedAxesLengthSq(viewRotation(cam.viewmatrix, geometry.rotation), geometry.scale, J);

	countView(stats, a2, inv_wavelength_min, a.freq);
}

constexpr int kGroup = 8;

__device__ __forceinline__ void accumulateProbeCameras(const FreqStatsArgs& a, const int idx, const unsigned views,
	const Geometry& geometry, const int lane)
{
	constexpr int kLaneCells = (kProbeCells + kGroup - 1) / kGroup;
	const size_t first = (size_t)a.probe_slot[idx] * kProbeCells;
	ProbeCount count[kLaneCells];
	float lossgrad[kLaneCells];
	#pragma unroll
	for (int k = 0; k < kLaneCells; ++k)
		if (const int cell = lane + kGroup * k; cell < kProbeCells)
		{
			count[k] = a.probe_count[first + cell];
			// Only the counts are ever cleared: a sum without a count is an old one.
			lossgrad[k] = count[k].seen != 0 ? a.probe_lossgrad[first + cell] : 0.0f;
		}
	for (int v = 0; v < a.views; ++v)
	{
		if (!viewVisible(views, v))
			continue;
		const FreqCamera& cam = a.cams[v];
		const size_t splat = splatSlot(a.visibility_slots[v * visibilityWords(a.n_points) + (idx >> 5)], idx);
		const float2 mean2D = a.means2D_conic_opacity[splat].xy;
		const float depth = a.dL_dmean2D_conic_color[splat * kRecordFloats + kCov2DDepth + 3];
		const mat3 Rt = viewRotation(cam.viewmatrix, geometry.rotation);
		const vec3 centre((mean2D.x - imageCentre(a.W)) * (depth * cam.inv_focal_x),
			(mean2D.y - imageCentre(a.H)) * (depth * cam.inv_focal_y), depth);

		#pragma unroll
		for (int k = 0; k < kLaneCells; ++k)
		{
			const int cell = lane + kGroup * k;
			if (cell >= kProbeCells)
				continue;
			const ProbePoint at = probePoint(cam, centre, Rt, geometry.scale, cell, a.freq.probe_radius,
				imageCentre(a.W), imageCentre(a.H), a.W, a.H);
			if (!at.visible)
				continue;

			const ProjectionJacobian J = projectionJacobian(cam, at.x_z, at.y_z, at.inv_z);
			const float eta_max = largestEta(projectedAxesLengthSq(Rt, geometry.scale, J),
				sampleFrequency(cam.map, at.px, at.py, a.W, a.H));
			++count[k].seen;
			if (eta_max > a.freq.eta_high_threshold)
				++count[k].high;
			lossgrad[k] += imageGradMagnitude(a.dL_dpixels_px2, v, at.px, at.py, a.W, a.H) * a.grad_scale;
		}
	}
	#pragma unroll
	for (int k = 0; k < kLaneCells; ++k)
		if (const int cell = lane + kGroup * k; cell < kProbeCells)
		{
			a.probe_count[first + cell] = count[k];
			a.probe_lossgrad[first + cell] = lossgrad[k];
		}
}

template <bool PROBE>
__global__ void __launch_bounds__(kStatisticsThreads) updateFreqStatsCUDA(const __grid_constant__ FreqStatsArgs a)
{
	if (*a.overflow_flag != 0u)
		return;
	__shared__ int s_active_count;
	__shared__ unsigned s_active_views[PROBE ? kStatisticsThreads : 1];
	__shared__ Geometry s_geometry[PROBE ? kStatisticsThreads : 1];
	const int row = (int)threadIdx.x, first = (int)blockIdx.x * kStatisticsThreads, idx = first + row;
	if constexpr (PROBE)
	{
		if (row == 0)
			s_active_count = 0;
		__syncthreads();
	}
	if (idx < a.n_points)
	{
		Geometry geometry;
		FreqStats stats;
		unsigned views = 0u;
		for (int v = 0; v < a.views; ++v)
		{
			const uint2 seen = a.visibility_slots[v * visibilityWords(a.n_points) + (idx >> 5)];
			if (!gaussianVisible(seen, idx))
				continue;
			const size_t splat = splatSlot(seen, idx);
			if (!activeGaussian(a, idx, splat))
				continue;
			if (views == 0u)
			{
				geometry = {quatToRotation(activateRotation(loadRotation(a.rotation, idx))),
					activateScale(a.scaling[idx])};
				stats = reinterpret_cast<const FreqStats*>(a.freq_stats)[idx];
			}
			views |= 1u << v;
			accumulateFreqCamera(a, a.cams[v], idx, splat, geometry, stats);
		}
		if (views != 0u)
		{
			reinterpret_cast<FreqStats*>(a.freq_stats)[idx] = stats;
			if constexpr (PROBE)
			{
				s_active_views[atomicAdd(&s_active_count, 1)] = (unsigned)row | (views << 8);
				s_geometry[row] = geometry;
			}
		}
	}
	if constexpr (PROBE)
	{
		__syncthreads();
		for (int item = row; item < kGroup * s_active_count; item += kStatisticsThreads)
		{
			const unsigned packed = s_active_views[item / kGroup], active_row = packed & 0xffu;
			accumulateProbeCameras(a, first + active_row, packed >> 8, s_geometry[active_row], item % kGroup);
		}
	}
}
}

namespace STATISTICS
{
void updateFreqStats(const FreqStatsArgs& args, const bool probes, launch_graph::List& list)
{
	list.add(probes ? updateFreqStatsCUDA<true> : updateFreqStatsCUDA<false>,
		blocksFor(args.n_points, kStatisticsThreads), kStatisticsThreads, 0, args);
}

void loadFreqStatsKernels(const bool probes)
{
	loadKernels("statistics kernel load", probes ? updateFreqStatsCUDA<true> : updateFreqStatsCUDA<false>);
}
}
