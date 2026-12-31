from concurrent.futures import ThreadPoolExecutor
import os
from PIL import Image
from instantgs import image_ops
from utils.system_utils import worker_count


def frame_filename(index):
    return f"{index:05d}.png"


def remove_frames(directory):
    for filename in os.listdir(directory):
        stem, extension = os.path.splitext(filename)
        if extension == ".png" and stem.isdecimal():
            os.unlink(os.path.join(directory, filename))


class ImageWriter:
    folders = ("renders", "gt")

    def __init__(self, set_dir, frame_count):
        for folder in self.folders:
            directory = os.path.join(set_dir, folder)
            os.makedirs(directory, exist_ok=True)
            remove_frames(directory)
        self.executor = ThreadPoolExecutor(max_workers=worker_count(len(self.folders) * frame_count))
        self.set_dir = set_dir
        self.futures = []

    def __enter__(self):
        return self

    def __exit__(self, exception_type, *_):
        self.executor.shutdown()
        if exception_type is not None:
            for folder in self.folders:
                remove_frames(os.path.join(self.set_dir, folder))

    def save_frames(self, offset, renderings, views):
        for index, (rendering, view) in enumerate(zip(renderings, views), offset):
            for folder, image in zip(self.folders, (rendering, view.original_image)):
                path = os.path.join(self.set_dir, folder, frame_filename(index))
                self.futures.append(self.executor.submit(self.write_png, image, path))

    def wait(self):
        for future in self.futures:
            future.result()
        self.futures.clear()

    def write_png(self, image, path):
        Image.fromarray(image_ops.png_pixels(image).numpy()).save(path)
