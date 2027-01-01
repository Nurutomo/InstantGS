import os
import sys
from contextlib import nullcontext
from argparse import ArgumentParser
from time import perf_counter
from arguments import add_scene_arguments, check_option, check_resolution, get_combined_args, parse_scene_jobs
from utils.result_utils import report_test_scores, update_results_json
from utils.scene_manager import SceneManager
from utils.system_utils import exit_process


def render_set(model_path, name, method, views, render_state, *, quiet, metrics=None, export=True):
    from utils.image_utils import view_batches
    from utils.image_writer import ImageWriter

    render_times = []
    with (ImageWriter(os.path.join(model_path, name, method), len(views)) if export else nullcontext()) as writer:
        for start, chunk in view_batches(views, quiet=quiet):
            render_batch(chunk, render_state, start, render_times, writer, metrics)
    report_fps(model_path, method, name, render_times)


def render_batch(views, render_state, offset, render_times, writer, metrics):
    import torch
    from instantgs import device

    dtype = render_state.image_dtype
    renderings = [device.empty_like(view.original_image, dtype=dtype) for view in views]
    device.synchronize()
    for camera, rendering in zip(views, renderings):
        start_time = perf_counter()
        render_state.render(camera, out=rendering)
        device.synchronize()
        render_times.append(perf_counter() - start_time)
    device.download(renderings)  # Vulkan's tensors lie on the host.
    if writer is not None:
        writer.save_frames(offset, renderings, views)
    if metrics is not None:
        metrics.add((rendering, view.original_image) for rendering, view in zip(renderings, views))
        if metrics.device == "cuda":
            torch.cuda.synchronize()  # Vulkan would time the next frames beside the scoring.
    if writer is not None:
        writer.wait()


def render_sets(args, scene_manager):
    import torch
    from scene import GaussianModel, Scene
    from instantgs import device, prepare_render_state
    from utils.image_utils import ImageMetrics, load_lpips, preload_lpips
    from utils.image_writer import frame_filename

    print("Rendering " + args.model_path)
    lpips = preload_lpips() if args.eval and not (args.skip_test or args.skip_metrics or args.skip_lpips) else None
    with torch.no_grad():
        scene = Scene(args, GaussianModel(), load_iteration=args.iteration, prefetch=scene_manager.prefetch)
        scene_manager.prefetch.close()
        render_state = prepare_render_state(scene, args.compact_box_mult, fp16_image=args.fp16_image)
        method = f"ours_{scene.loaded_iter}"
        if args.render_train:
            if lpips:
                lpips.result()  # Not beside the timed frames.
            render_set(scene.model_path, "train", method, scene.get_train_cameras(), render_state, quiet=args.quiet)
        if not args.skip_test:
            views = scene.get_test_cameras()
            device.empty_cache()
            metrics = None if args.skip_metrics or not views else ImageMetrics(None if args.skip_lpips else load_lpips())
            render_set(scene.model_path, "test", method, views, render_state, quiet=args.quiet, metrics=metrics,
                       export=not args.scores_only)
            report_test_scores(scene.model_path, method, [frame_filename(i) for i in range(len(views))],
                               metrics.per_view_scores() if metrics is not None else None)


def report_fps(model_path, method, name, render_times):
    frame_count = len(render_times)
    fps_skip_first = 5
    timed_render_times = render_times[fps_skip_first:]
    fps_key = name + "_fps"
    result = {fps_key: len(timed_render_times) / sum(timed_render_times)} if timed_render_times else {}
    update_results_json(model_path, method, result, clear_keys=(fps_key,))
    if not frame_count:
        print(f"[{name}] Rendered 0 frames. No FPS: no views selected.")
    elif not timed_render_times:
        print(f"[{name}] Rendered {frame_count} frames. No FPS: it needs more than {fps_skip_first} views")
    else:
        print(f"[{name}] Rendered {frame_count} frames. Average FPS: {result[fps_key]:.2f}")


def check_render_arguments(jobs):
    for args in jobs:
        check_resolution(args)
        check_option(args.iteration >= -1, "--iteration", "at least -1", args.iteration)
        check_option(args.render_train or not args.skip_test, "--skip_test", "used with --render_train",
                     "no --render_train")


if __name__ == "__main__":
    parser = ArgumentParser(description="Render the views of a trained model", allow_abbrev=False,
        epilog="Repeat --scene before each complete set of render arguments, including the first.")
    add_scene_arguments(parser, training=False)
    parser.add_argument("--iteration", default=-1, type=int, help="iteration of the PLY to load; -1 = the latest")
    parser.add_argument("--render_train", action="store_true")
    parser.add_argument("--skip_test", action="store_true")
    parser.add_argument("--skip_lpips", action="store_true", help="compute only PSNR and SSIM")
    parser.add_argument("--scores_only", action="store_true", help="do not export test PNGs")
    parser.add_argument("--skip_metrics", action="store_true")
    parser.add_argument("--fp16_image", action="store_true", help="score FP16 images before PNG rounding")
    parser.add_argument("--quiet", action="store_true", help="suppress stdout and progress bars")
    jobs = parse_scene_jobs(parser, sys.argv[1:], parse=get_combined_args, check=check_render_arguments)
    scene_manager = SceneManager(jobs, training=False)
    for args in scene_manager:
        render_sets(args, scene_manager)
    exit_process()
