#pragma once
#include <cstddef>
#include <cstdint>
#include "common/cuda.h"
#include "training/storage/scene_sphere.h"
#include "training/storage/storage_kernels.h"

constexpr int kSplitParentThreads = 128;
constexpr int kSplitParentLanes = 8;
static_assert(32 % kSplitParentLanes == 0 && kSplitParentThreads % 32 == 0, "a parent group lies inside one warp");

// An array that the event does not use is not set: the kernels go by the flags.
struct EventBlock : STORAGE::GaussianTensors
{
	int64_t* counts;
	bool *clone_mask, *split_mask, *prune_mask, *reset_mask, *survivor_mask;
	int *clone_gaussians, *split_gaussians, *append_source;
	int64_t* starts;
	unsigned int *keep_bits, *prune_keys, *select_work;
	int P, most_gaussians;
	int64_t capacity, probe_used;
	bool structure, long_axis, probes, opacity_gate, structure_stats, density_stats;
	int iteration, moments_zeroed_step, sh_coefficients, max_remove;
	StructureSelection selection;
	LongAxisSplit split;
	float prune_min_opacity, log2_beta2, survivor_min_opacity, max_scale;
	instantgs::SceneSphere scene;
};

struct LoadScratch;

namespace DENSIFICATION
{
void loadEventKernels();
void selectLongAxisParents(const EventBlock& a, cudaStream_t stream);
void structureDensifySelect(const EventBlock& a, cudaStream_t stream);
int64_t pruneSelectWords(int P);
void splitParentKeepCount(const EventBlock& a, cudaStream_t stream);
void splitPlanTotals(const EventBlock& a, cudaStream_t stream);
void densifyAndClone(const EventBlock& a, cudaStream_t stream);
void densifyAndSplit(const EventBlock& a, cudaStream_t stream);
void longAxisSplit(const EventBlock& a, cudaStream_t stream);
void markSurvivors(const EventBlock& a, cudaStream_t stream);
void hilbertOrder(const EventBlock& a, const int* kept, uint64_t* keys, uint64_t* sorted, void* sort_temp,
	cudaStream_t stream);
}

void loadDensityEventKernels(const LoadScratch& scratch);
void loadEventSelectionKernels(const LoadScratch& scratch);
void loadEventReadbackKernel();
constexpr unsigned int kEventPublished = 1u;
void launchEventReadback(const int64_t* dev, int64_t* mapped, cudaStream_t stream);
cudaError_t flaggedGaussians(void* scratch, size_t& bytes, bool* flags, int* gaussians, int64_t* count,
	int n, cudaStream_t stream);
cudaError_t exclusiveChildSum(void* scratch, size_t& bytes, int64_t* children, int n, cudaStream_t stream);
