#include "../../src/train/schedule.hpp"

#include "../../src/full_eval.hpp"
#include <cassert>
#include <stdexcept>

using namespace instantgs;

int main() {
    const auto standard = benchmark_scenes(false);
    const auto quality = benchmark_scenes(true);
    assert(standard.size() == 13 && quality.size() == 13);
    assert(standard[0].images == "images_4" && standard[5].images == "images_2");
    assert(standard[9].compact == 0.7f && standard[9].options.lambda_dssim == 1);
    assert(standard[12].options.iterations == 1000 && standard[12].options.lambda_l2 == 6);
    assert(quality[8].options.lambda_l2 == 50 && quality[9].options.lambda_l2 == 15);
    for (const auto &scene : quality) {
        const auto &opt = scene.options;
        assert(opt.iterations == 1600 && opt.prune_iterations.size() == 13);
        const auto compiled = training_schedule(opt).compile(opt, 1.0);
        assert(compiled.settings.size() == 1601 && compiled.density_plan.tail_start == 1000);
    }
    ScheduleOptions defaults;
    const TrainingSchedule schedule = training_schedule(defaults);
    assert(schedule.iteration_plan.size() == 1001);
    assert(schedule.iteration_plan[0].batch_size == 4);
    assert(schedule.iteration_plan[800].batch_size == 2);
    assert(schedule.iteration_plan[1000].resolution_index == 0);
    assert(schedule.resolution_schedule.size() == 2);
    assert(schedule.sh_degrees.at(150) == 1);
    assert(schedule.sh_degrees.at(350) == 2);
    assert(schedule.sh_degrees.at(550) == 3);
    assert(schedule.density_iterations.at(200).structure_densify);
    assert(schedule.density_iterations.at(500).prune);

    ScheduleOptions boundaries;
    boundaries.iterations = 8;
    boundaries.batch_sizes = {2, 4};
    boundaries.batch_size_until_iter = {3};
    boundaries.res_downscales = {2.0};
    boundaries.res_downscale_until_iter = {4};
    boundaries.sh_degree_iterations = {2, 5, 7};
    boundaries.prune_iterations.clear();
    boundaries.structure_densification_interval = 2;
    boundaries.densification_interval = 3;
    boundaries.densify_from_iter = 1;
    boundaries.densify_until_iter = 7;
    const TrainingSchedule planned = training_schedule(boundaries);
    assert(planned.resolution_schedule.size() == 1);
    assert(planned.iteration_plan.size() == 9);
    assert(planned.iteration_plan[0].batch_size == 2);
    assert(planned.iteration_plan[3].batch_size == 4);
    assert(planned.iteration_plan[1].resolution_index == 1);
    assert(planned.iteration_plan[4].resolution_index == 0);
    assert(planned.sh_degrees.at(2) == 1);
    assert(planned.sh_degrees.at(5) == 2);
    assert(planned.sh_degrees.at(7) == 3);
    assert(planned.density_iterations.at(2).structure_densify);
    assert(planned.density_iterations.at(3).long_axis_split);
    assert(planned.density_iterations.at(4).structure_densify);

    ScheduleOptions merged;
    merged.iterations = 8;
    merged.res_downscales.clear();
    merged.res_downscale_until_iter.clear();
    merged.sh_degree_iterations = {1, 2, 3};
    merged.densify_from_iter = 1;
    merged.densify_until_iter = 8;
    merged.structure_densification_interval = 2;
    merged.densification_interval = 2;
    merged.opacity_reset_after_structure_densify = 2;
    merged.prune_iterations = {4, 6};
    const TrainingSchedule events = training_schedule(merged);
    assert(events.density_iterations.at(4).structure_densify);
    assert(events.density_iterations.at(4).reset);
    assert(events.density_iterations.at(4).prune);
    assert(events.density_iterations.at(6).structure_densify);
    assert(events.density_iterations.at(6).reset);
    assert(events.density_iterations.at(6).prune);
    assert(events.density_iterations.at(2).structure_densify);

    ScheduleOptions short_run;
    short_run.iterations = 4;
    const auto short_plan = training_schedule(short_run).compile(short_run, 1.0);
    assert(short_plan.settings.size() == 5);

    ScheduleOptions invalid;
    invalid.batch_sizes = {1, 2};
    invalid.batch_size_until_iter.clear();
    bool rejected = false;
    try {
        (void)training_schedule(invalid);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    assert(rejected);
}
