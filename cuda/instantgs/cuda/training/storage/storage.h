#pragma once
#include <ATen/core/Tensor.h>
#include <array>
#include <cstdint>
#include <memory>
#include <vector>
#include "scene.h"
#include "training/densification/densification_kernels.h"
#include "training/schedule.h"
#include "training/storage/scene_sphere.h"
#include "training/storage/storage_kernels.h"
#include "training/storage/tensors.h"

constexpr at::ScalarType kParamDtype = c10::CppTypeToScalarType<STORAGE::Parameter>::value;
constexpr at::ScalarType kShRestValueDtype = c10::CppTypeToScalarType<STORAGE::ShRestValue>::value;
constexpr at::ScalarType kAdamMomentDtype = c10::CppTypeToScalarType<STORAGE::AdamMomentWord>::value;
constexpr at::ScalarType kAdamExponentDtype = c10::CppTypeToScalarType<STORAGE::AdamExponent>::value;

template <typename T>
T* dataOrNull(const at::Tensor& tensor)
{
	return tensor.defined() ? static_cast<T*>(tensor.data_ptr()) : nullptr;
}

namespace instantgs { struct TrainingStorage; }

namespace STORAGE
{
void ZeroTensorsCUDA(const std::vector<at::Tensor>& tensors);
void ZeroTensorsCUDA(const instantgs::TrainingStorage& storage, const std::vector<StorageTensor>& slots);

using StorageTensors = std::array<at::Tensor, kStorageTensorCount>;

GaussianTensors gaussianTensors(const StorageTensors& tensors);
StorageTensors prepareGather(const instantgs::TrainingStorage& storage, const EventBlock& event);
void gatherGaussians(const EventBlock& event, const StorageTensors& gather, const uint64_t* indices);
void bindGathered(instantgs::TrainingStorage& storage, StorageTensors gather);
void compactProbeTensors(instantgs::TrainingStorage& storage);

}

namespace instantgs {

struct TrainingStorage {
	GaussianParameters parameters;
	STORAGE::StorageTensors tensors;
	at::Tensor event_memory;  // In a training the room of the gradients, which rest during an event.
	std::vector<AdamValues> adam;
	int64_t gaussian_count, capacity, probe_slots_used, moments_zeroed_step = 0;
	SceneSphere scene;
	bool probes;
};

std::shared_ptr<TrainingStorage> createTrainingStorage(const GaussianParameters& model, std::vector<AdamValues> adam,
		RetainedStatistics statistics, bool probes, int64_t initial_capacity);
void addInitialGaussians(TrainingStorage& storage, int degree, bool sample_bbox_faces);
void growStorage(TrainingStorage& storage, int64_t need);
void rebindGaussians(TrainingStorage& storage);

}
