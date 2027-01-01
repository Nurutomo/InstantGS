import random
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from typing import NamedTuple
import numpy as np
import torch
from PIL import Image
from instantgs import Camera as NativeCamera, camera_upload
from utils.graphics_utils import camera_to_world
from utils.image_prefetch import decode_rgb, image_shape
from utils.system_utils import worker_count


class CameraMetadata(NamedTuple):
    fx: float
    fy: float
    image_path: str
    image_name: str
    width: int
    height: int


def decode_images(cam_infos, *, prefetch):
    images = [prefetch.take(cam_info.image_path) for cam_info in cam_infos]
    others = [cam_info for cam_info, image in zip(cam_infos, images) if image is None]
    with ThreadPoolExecutor(max_workers=worker_count(len(others))) as pool:
        decoded = pool.map(partial(load_image_cpu, prefetch=prefetch), others)
        return [next(decoded) if image is None else torch.from_numpy(image) for image in images]


def load_image_cpu(cam_info, *, prefetch):
    with Image.open(cam_info.image_path) as image:
        array = np.empty(image_shape(image.size, prefetch.resolution), np.uint8)
        decode_rgb(image, array)
    return torch.from_numpy(array)


class Camera(NativeCamera):
    def __init__(self, uid, image_name, transforms, tanfovx, tanfovy, full_image, image):
        view, center = transforms
        _, height, width = image.shape
        super().__init__(uid=uid, height=height, width=width, world_view_transform=view, camera_center=center,
                         tanfovx=tanfovx, tanfovy=tanfovy, full_image=full_image, original_image=image)
        self.image_name = image_name
        self.resolution_key = (height, width)


def shuffled_stack(rows):
    indices = rows.copy()
    random.shuffle(indices)
    indices.reverse()
    return indices


class CameraSet:
    def __init__(self, rotations, translations, info, indices):
        self.rotations, self.translations = rotations, translations
        self.info, self.indices = info, indices
        self.cameras = []

    def metadata(self):
        return [self.info[i] for i in self.indices]

    def camera_to_json(self, indices):
        poses = camera_to_world(self.rotations[indices], self.translations[indices])
        result = []
        for uid, (i, pose) in enumerate(zip(indices, poses)):
            m = self.info[i]
            result.append({"id": uid, "img_name": m.image_name, "width": m.width, "height": m.height,
                           "position": pose[:3, 3].tolist(), "rotation": pose[:3, :3].tolist(),
                           "fy": m.fy, "fx": m.fx})
        return result

    def load_images(self, prefetch):
        self.images = decode_images(self.metadata(), prefetch=prefetch)
        rotations, translations = self.rotations[self.indices], self.translations[self.indices]
        self.stacked_transforms, self.transforms = camera_upload.upload_camera_transforms(rotations, translations)

    def load_cameras(self, prefetch):
        self.load_images(prefetch)
        self.cameras = self.upload_cameras([(uid, 1) for uid in range(len(self.images))])

    def upload_cameras(self, drawn):
        images = camera_upload.upload_camera_images(self.images, drawn)
        self.images = []
        cameras = []
        for (uid, _), image in zip(drawn, images):
            m = self.info[self.indices[uid]]
            cameras.append(Camera(uid, m.image_name, self.transforms[uid], m.width / (2 * m.fx),
                                  m.height / (2 * m.fy), *image))
        return cameras

    def sample_camera_batches(self, schedule, iterations):
        rows = list(range(len(self.images)))
        stack = rows[::-1]
        ids = {}
        shapes = [ids.setdefault(image.shape, len(ids)) for image in self.images]
        counts = Counter(shapes)
        used = {1: set()}
        batches = []
        iteration_plan = schedule.iteration_plan
        for iteration in range(1, iterations):
            size, scale = iteration_plan[iteration]
            if not stack:
                stack = shuffled_stack(rows)
            batch = [stack.pop()]
            shape = shapes[batch[0]]
            while len(batch) < min(size, counts[shape]):
                for j in range(len(stack) - 1, -1, -1):
                    row = stack[j]
                    if shapes[row] == shape and row not in batch:
                        break
                else:
                    stack[:0] = shuffled_stack(rows)
                    continue
                batch.append(row)
                stack[j] = stack[-1]
                stack.pop()
            used.setdefault(scale, set()).update(batch)
            batches.append((iteration, batch))
        selected = [(row, scale) for scale, drawn in used.items() for row in sorted(drawn)]
        index = {camera: i for i, camera in enumerate(selected)}
        camera_batches = [(iteration, [index[row, iteration_plan[iteration][1]] for row in batch])
                          for iteration, batch in batches]
        return camera_batches, self.upload_cameras(selected), self.stacked_transforms
