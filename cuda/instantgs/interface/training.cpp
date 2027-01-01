#include "training/training.h"
#include "tensors.h"
#include <cmath>
#include <map>
#include <torch/csrc/utils/pybind.h>
#include <pybind11/stl.h>

namespace instantgs {

static float number(const py::object& owner, const char* name) { return owner.attr(name).cast<float>(); }

CompiledSchedule readSchedule(const py::object& opt, const py::object& schedule)
{
  const float shrink = number(opt, "densify_child_shrink"), dssim = number(opt, "lambda_dssim");
  const float freq_grad_threshold = number(schedule, "freq_grad_threshold");
  CompiledSchedule result{};
  result.ema_decay = opt.attr("ema_decay").cast<double>();
  result.density = {
      .selection = {
          .probe_split_ratio_threshold = number(opt, "probe_split_ratio_threshold"),
          .probe_loss_ratio_threshold = number(opt, "probe_loss_ratio_threshold"),
          .structure_child_opacity_scale = number(opt, "structure_child_opacity_scale"),
          .structure_child_scale_power = number(opt, "structure_child_scale_power"),
          .split_ratio_grad_threshold = number(opt, "split_ratio_grad_threshold"),
          .split_ratio_threshold = number(opt, "split_ratio_threshold"),
          .prune_ratio_threshold = number(opt, "prune_ratio_threshold"),
          .structure_grad_threshold = number(opt, "structure_grad_threshold"),
          .structure_grad_abs_threshold = number(opt, "structure_grad_abs_threshold"),
          .dense_extent_threshold = number(schedule, "dense_extent_threshold"),
          .importance_score_threshold = number(opt, "importance_score_threshold")},
      .optimizer_prune_fraction = opt.attr("optimizer_prune_fraction").cast<double>(),
      .long_axis = {
          .threshold = number(schedule, "densify_split_threshold"),
          .child_opacity_scale = number(opt, "densify_child_opacity_scale"),
          .child_offset = number(opt, "densify_child_offset"),
          .log_long_axis_scale = std::log(std::fmax(1.0f - shrink, 1e-6f)),
          .log_other_axis_scale = 0.5f * std::log(std::fmax(std::fma(-shrink, shrink, 1.0f), 1e-6f))},
      .densify_prune_min_opacity = number(opt, "densify_prune_min_opacity"),
      .opacity_reset_decay = number(opt, "opacity_reset_decay"),
      .prune_min_opacity = number(opt, "prune_min_opacity"), .prune_max_scale = number(schedule, "prune_max_scale")};
  result.loss = {.ssim = dssim, .l1 = 1.0f - dssim, .l2 = number(opt, "lambda_l2")};
  result.freq = {
      .opacity_threshold = number(opt, "freq_opacity_threshold"),
      .grad_threshold2 = freq_grad_threshold * freq_grad_threshold,
      .eta_high_threshold = number(opt, "eta_high_threshold"), .eta_low_threshold = number(opt, "eta_low_threshold"),
      .probe_radius = number(opt, "probe_radius")};
  result.freq_transmittance_gate = freqTransmittanceGate(opt.attr("freq_transmittance_threshold").cast<double>());
  result.downscaled_release_iteration = schedule.attr("downscaled_release_iteration").cast<int64_t>();
  result.ema_start_iteration = schedule.attr("ema_start_iteration").cast<int64_t>();
  result.window_steps = schedule.attr("window_steps").cast<int64_t>();
  result.structure_stats_until_iter = schedule.attr("structure_stats_until_iter").cast<int64_t>();
  result.densification_stats_until_iter = schedule.attr("densification_stats_until_iter").cast<int64_t>();
  for (const auto& [iteration, step] : schedule.attr("density_iterations").cast<std::map<int64_t, py::object>>())
    result.density_iterations[iteration] = {.structure_densify = step.attr("structure_densify").cast<bool>(),
        .long_axis_split = step.attr("long_axis_split").cast<bool>(),
        .opacity_decay = step.attr("opacity_decay").cast<bool>(),
        .opacity_prune = step.attr("opacity_prune").cast<bool>()};
  const auto settings = schedule.attr("settings").cast<py::list>();
  result.settings.reserve(settings.size());
  for (auto setting : settings)
    result.settings.push_back({.collect_frequency_stats = setting.attr("collect_frequency_stats").cast<bool>(),
        .collect_densification_stats = setting.attr("collect_densification_stats").cast<bool>(),
        .entropy_weight = setting.attr("entropy_weight").cast<float>(),
        .use_sparse_adam = setting.attr("use_sparse_adam").cast<bool>(),
        .sh_degree = setting.attr("sh_degree").cast<int>(), .scale_reg = setting.attr("scale_reg").cast<float>()});
  return result;
}

std::shared_ptr<TrainingState> prepare(std::shared_ptr<TrainingStorage> storage,
    std::shared_ptr<ActiveShDegree> degree, const at::Tensor& background, double extent,
    const py::object& opt, const py::object& schedule, uint64_t seed,
    std::vector<std::pair<int64_t, std::vector<size_t>>> batches, std::vector<Camera> cameras,
    StackedCameraTransforms stacked)
{
  return prepareTrainingState({std::move(storage), std::move(degree),
      {background.cpu().contiguous(), number(opt, "compact_box_mult"), static_cast<float>(extent)},
      readSchedule(opt, schedule), seed, std::move(batches), std::move(cameras), std::move(stacked)});
}

void bindTraining(py::module_& raster, py::module_& gaussian_model)
{
  py::class_<TrainingStorage, std::shared_ptr<TrainingStorage>>(gaussian_model, "TrainingStorage")
    .def("add_initial_gaussians", &addInitialGaussians, py::arg("degree"), py::kw_only(),
         py::arg("sample_bbox_faces"));
  gaussian_model.def("create_training_storage", [](const GaussianParameters& model, const py::object& opt,
      bool structure, bool densification, int64_t capacity, const std::vector<double>& xyz_lr,
      const std::vector<double>& scaling_lr, const std::vector<double>& rotation_lr) {
    const auto option = [&](const char* name) { return opt.attr(name).cast<double>(); };
    auto adam = adamSchedule(option("adam_beta1"), option("adam_beta2"), option("adam_eps"), option("feature_lr"),
        option("feature_rest_lr"), option("opacity_lr"), xyz_lr, scaling_lr, rotation_lr);
    return createTrainingStorage(model, std::move(adam), {.structure = structure, .densification = densification},
                                 structure && option("probe_split_ratio_threshold") > 0.0, capacity);
  }, py::arg("model"), py::arg("opt"), py::kw_only(), py::arg("structure"), py::arg("densification"),
     py::arg("initial_capacity"), py::arg("xyz_lr"), py::arg("scaling_lr"), py::arg("rotation_lr"));
  py::class_<ActiveShDegree, std::shared_ptr<ActiveShDegree>>(raster, "ActiveShDegree")
    .def(py::init<int>())
    .def_readonly("value", &ActiveShDegree::value);
  py::class_<TrainingState, std::shared_ptr<TrainingState>>(raster, "TrainingState")
    .def_static("prepare", &prepare, py::kw_only(), py::arg("storage"), py::arg("sh_degree"), py::arg("background"),
                py::arg("extent"), py::arg("opt"), py::arg("schedule"), py::arg("seed"),
                py::arg("camera_batches"), py::arg("cameras"), py::arg("stacked_transforms"))
    .def_readonly("structure_tensor_time_sec", &TrainingState::structure_tensor_time_sec)
    .def("train_step", &TrainingState::train_step, py::arg("iteration"))
    .def("densify_and_prune", &TrainingState::densify_and_prune, py::arg("iteration"))
    .def("finalize_training", &TrainingState::finalize_training);
}

}
