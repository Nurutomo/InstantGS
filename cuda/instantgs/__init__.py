import torch
from _instantgs import (ActiveShDegree, Camera, GaussianParameters, RenderState, TrainingState,
                        camera_upload, device, gaussian_model, image_ops)

__all__ = ["ActiveShDegree", "Camera", "GaussianParameters", "RenderState", "TrainingState",
           "camera_upload", "device", "gaussian_model", "image_ops", "prepare_training_state", "prepare_render_state"]


def prepare_training_state(scene, opt, schedule):
    gaussians = scene.gaussians
    plan = schedule.compile(opt, scene.cameras_extent)
    camera_batches, cameras, stacked_transforms = scene.train_cameras.sample_camera_batches(schedule, opt.iterations)
    return TrainingState.prepare(
        storage=gaussians.training_storage, sh_degree=gaussians.active_sh_degree_ref, background=scene.background,
        extent=scene.cameras_extent, opt=opt, schedule=plan, seed=torch.initial_seed(),
        camera_batches=camera_batches, cameras=cameras, stacked_transforms=stacked_transforms)


def prepare_render_state(scene, compact_box_mult, *, fp16_image=False):
    gaussians = scene.gaussians
    return RenderState(gaussians.gaussian_parameters, background=scene.background, compact_box_mult=compact_box_mult,
                       sh_degree=gaussians.active_sh_degree, extent=scene.cameras_extent, fp16_image=fp16_image)
