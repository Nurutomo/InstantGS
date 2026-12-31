import json
import os
import random
import numpy as np
import torch
from scene import dataset_readers
from scene.gaussian_model import GaussianModel
from utils.system_utils import point_cloud_path, search_for_max_iteration


class Scene:
    gaussians : GaussianModel

    def __init__(self, args, gaussians : GaussianModel, load_iteration=None, *, prefetch, schedule=None):
        self.model_path = args.model_path
        self.gaussians = gaussians
        training = load_iteration is None
        if not training:
            if load_iteration == -1:
                load_iteration = search_for_max_iteration(self.model_path)
            self.loaded_iter = load_iteration
            print(f"Loading trained model at iteration {load_iteration}")
        scene_info = dataset_readers.read_colmap_scene_info(
            args.source_path, args.images, args.eval, require_point_cloud=training,
            cam_extrinsics=prefetch.cam_extrinsics, cameras_extent=None if training else args.cameras_extent)
        self.train_cameras, self.test_cameras = train, test = scene_info.train_cameras, scene_info.test_cameras
        self.cameras_extent = scene_info.radius
        if training:
            input_cameras = test.indices + train.indices  # As in 3DGS: the test cameras first, unshuffled.
            random.shuffle(train.indices)
            random.shuffle(test.indices)
            gaussians.create_from_pcd(scene_info.point_cloud, self.cameras_extent, args.pcd_init_opacity)
            gaussians.setup_training(args, schedule)
            print("Loading Training Cameras")
            train.load_images(prefetch)
            if args.metrics_only:
                print("Loading Test Cameras")
                test.load_cameras(prefetch)
            else:
                input_ply = os.path.join(self.model_path, "input.ply")
                points, colors = scene_info.point_cloud
                dataset_readers.store_ply(input_ply, points, np.rint(colors * 255.0))
                with open(os.path.join(self.model_path, "cameras.json"), "w") as f:
                    f.write(json.dumps(train.camera_to_json(input_cameras)))
        else:
            splits = [split for split, load in ((train, args.render_train), (test, not args.skip_test)) if load]
            names = [os.path.basename(meta.image_path) for split in splits for meta in split.metadata()]
            prefetch.decode(os.path.join(args.source_path, args.images), names)
            gaussians.load_ply(point_cloud_path(self.model_path, load_iteration))
            for split in splits:
                split.load_cameras(prefetch)
        self.background = torch.full((3,), float(args.white_background), device=gaussians.gaussian_parameters.device)

    def save(self, iteration):
        self.gaussians.save_ply(point_cloud_path(self.model_path, iteration))

    def get_train_cameras(self):
        return self.train_cameras.cameras

    def get_test_cameras(self):
        return self.test_cameras.cameras
