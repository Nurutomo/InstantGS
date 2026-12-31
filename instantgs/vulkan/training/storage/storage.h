#pragma once
#include <cstdint>
#include <memory>
#include <vector>
#include "scene.h"
#include "training/densification/densification_kernels.h"
#include "training/schedule.h"
#include "training/storage/scene_sphere.h"

namespace instantgs {

using namespace STORAGE;

struct TrainingStorage {
	GaussianParameters parameters;
	std::shared_ptr<StorageTensors> tensors = std::make_shared<StorageTensors>();
	std::shared_ptr<Buffer> event_memory;  // A training lends the room of the pairs, which rest during an event.
	EventPrograms event_programs{currentGpu()};
	std::vector<AdamValues> adam;
	int64_t gaussian_count, capacity, probe_slots_used, moments_zeroed_step = 0;
	SceneSphere scene;
	bool probes;

	~TrainingStorage() { currentStream().waitIdle(); }
};

std::shared_ptr<TrainingStorage> createTrainingStorage(const GaussianParameters& model, std::vector<AdamValues> adam,
		RetainedStatistics statistics, bool probes, int64_t initial_capacity);
void addInitialGaussians(TrainingStorage& storage, int degree, bool sample_bbox_faces);
void growStorage(TrainingStorage& storage, int64_t need);
void rebindGaussians(TrainingStorage& storage);
void releaseParameterScratch(TrainingStorage& storage);
void reserveParameterScratch(TrainingStorage& storage);
void ZeroTensorsCUDA(VkCommandBuffer cmd, const TrainingStorage& storage, const std::vector<StorageTensor>& slots);
void ZeroTensorsCUDA(const TrainingStorage& storage, const std::vector<StorageTensor>& slots);
void compactProbeTensors(TrainingStorage& storage);

}
