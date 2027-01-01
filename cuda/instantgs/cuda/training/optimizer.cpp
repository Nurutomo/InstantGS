#include <ATen/ops/empty.h>
#include <c10/cuda/CUDAStream.h>
#include "training/training.h"

void startEma(instantgs::TrainingState& state)
{
	at::Tensor& ema_residual = state.buffers.ema_residual;
	ema_residual = at::empty({state.storage.gaussian_count, 4},
		state.storage.parameters.pos_opacity.options().dtype(at::kHalf));
	STORAGE::ZeroTensorsCUDA({ema_residual});
}

void rebaseEma(instantgs::TrainingState& state)
{
	ADAM::rescaleEma(static_cast<EmaResidual*>(state.buffers.ema_residual.data_ptr()), state.storage.gaussian_count,
		state.tail.rebase_weight, c10::cuda::getCurrentCUDAStream());
}

void finishEma(instantgs::TrainingState& state)
{
	const auto& parameters = state.storage.parameters;
	ADAM::commitEma(static_cast<float4*>(parameters.pos_opacity.data_ptr()),
		parameters.scaling.data_ptr<STORAGE::Parameter>(),
		static_cast<const EmaResidual*>(state.buffers.ema_residual.data_ptr()),
		state.storage.gaussian_count, state.tail.commit_weight, c10::cuda::getCurrentCUDAStream());
}
