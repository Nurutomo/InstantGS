import bisect
from typing import NamedTuple


class DensityStep(NamedTuple):
    structure_densify: bool
    long_axis_split: bool
    opacity_decay: bool
    opacity_prune: bool


class IterationSettings(NamedTuple):
    collect_frequency_stats: bool
    collect_densification_stats: bool
    entropy_weight: float
    use_sparse_adam: bool
    sh_degree: int
    scale_reg: float


class CompiledSchedule(NamedTuple):
    density_iterations: dict[int, DensityStep]
    settings: list[IterationSettings]
    downscaled_release_iteration: int
    ema_start_iteration: int
    window_steps: int
    dense_extent_threshold: float
    prune_max_scale: float
    densify_split_threshold: float
    freq_grad_threshold: float
    structure_stats_until_iter: int
    densification_stats_until_iter: int


class TrainingSchedule(NamedTuple):
    sh_degrees: dict[int, int]
    density_iterations: dict[int, DensityStep]
    iteration_plan: list[tuple[int, float]]

    def compile(self, opt, extent):
        events = self.density_iterations
        structure_until = max((i for i, event in events.items() if event.structure_densify), default=-1)
        densification_until = max(
            (i for i, event in events.items() if event.structure_densify or event.long_axis_split), default=-1)
        tail = max(1, opt.densify_until_iter, *opt.prune_iterations)
        ema_start = tail + 1 if opt.ema_decay > 0 and tail < opt.iterations else -1
        window_steps = opt.iterations - ema_start if ema_start >= 0 else 0
        entropy_weight = [0.0] * opt.iterations
        if opt.lambda_opacity_entropy > 0:
            for i, event in events.items():
                if event.structure_densify:
                    for j in range(i + 1, min(opt.iterations, i + opt.opacity_entropy_window + 1),
                                   opt.opacity_entropy_stride):
                        entropy_weight[j] = opt.lambda_opacity_entropy

        downscaled_until = max((i for i, (_, scale) in enumerate(self.iteration_plan) if scale > 1),
                               default=opt.iterations)
        downscaled_release_iteration = min((i for i in events if i > downscaled_until), default=0)
        settings = []
        degree = 0
        for i in range(opt.iterations):
            degree = self.sh_degrees.get(i, degree)
            settings.append(IterationSettings(
                i <= structure_until and i % opt.freq_stats_interval == 0, i <= densification_until,
                entropy_weight[i], i >= opt.sparse_adam_from_iter, degree,
                opt.lambda_scale_reg if i < opt.densify_until_iter else 0.0))
        return CompiledSchedule(
            density_iterations=events, settings=settings, downscaled_release_iteration=downscaled_release_iteration,
            ema_start_iteration=ema_start, window_steps=window_steps,
            dense_extent_threshold=opt.percent_dense * extent, prune_max_scale=opt.prune_max_scale * extent,
            densify_split_threshold=opt.densify_grad_abs_threshold * opt.densify_grad_consistency_threshold_mult,
            freq_grad_threshold=0.1 * opt.structure_grad_threshold,
            structure_stats_until_iter=structure_until, densification_stats_until_iter=densification_until)


def densification_range(opt, interval):
    first = max(1, opt.densify_from_iter // interval + 1) * interval
    return range(first, min(opt.densify_until_iter, opt.iterations), interval)


def training_schedule(opt):
    scales = [*opt.res_downscales, 1]
    degrees = {step: degree for degree, step in enumerate(opt.sh_degree_iterations[:opt.sh_degree], 1)}
    structure = densification_range(opt, opt.structure_densification_interval)
    structure_densify = set(structure)
    long_axis_split = set(densification_range(opt, opt.densification_interval)) - structure_densify
    delay = opt.opacity_reset_after_structure_densify
    resets = {i + delay for i in structure_densify if delay and i + delay < structure.stop}
    prune = set(opt.prune_iterations)
    # A structure event prunes by opacity itself: again only where a decay follows it.
    density = {i: DensityStep(structure_densify=i in structure_densify, long_axis_split=i in long_axis_split,
                              opacity_decay=i in resets,
                              opacity_prune=i in prune and (i in resets or i not in structure_densify))
               for i in structure_densify | long_axis_split | resets | prune}

    iteration_plan = [(opt.batch_sizes[bisect.bisect_right(opt.batch_size_until_iter, i)],
                       scales[bisect.bisect_right(opt.res_downscale_until_iter, i)]) for i in range(opt.iterations)]
    return TrainingSchedule(degrees, density, iteration_plan)
