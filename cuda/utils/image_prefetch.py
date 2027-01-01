import atexit
import errno
import math
import mmap
import multiprocessing
import os
import shutil
import signal
import sys
import tempfile
import threading
from concurrent.futures import ProcessPoolExecutor, wait
import numpy as np
from PIL import Image
from instantgs_image_loader import decode_image
from utils.colmap import read_complete, read_extrinsics_binary, sparse_directory, train_test_split
from utils.system_utils import usable_cpu_count


def decode_pool():
    pool = ProcessPoolExecutor(max_workers=usable_cpu_count(), initializer=decode_worker_init)
    atexit.register(stop_pool, pool)
    pool.submit(int)  # Starts the processes now, before torch has threads.
    return pool


def stop_pool(pool):
    # An interrupt can end Python's own wait for the pool too early, and its processes then never end.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    for process in list(pool._processes.values()):
        process.terminate()
    pool.shutdown()


def decode_worker_init():
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    threading.Thread(target=exit_with_parent, daemon=True).start()


def exit_with_parent():
    multiprocessing.parent_process().join()
    os._exit(0)


def image_shape(size, resolution):
    width, height = size
    if resolution in (1, 2, 4, 8):
        return 3, max(1, round(height / resolution)), max(1, round(width / resolution))
    scale = width / resolution if resolution != -1 else max(1, width / 1600)
    return 3, max(1, int(height / scale)), int(width / scale)


def decode_rgb(image, output):
    if not decode_image(np.fromfile(image.filename, np.uint8), output):
        try:
            pixels = image.convert("RGB")
        except OSError as error:
            raise ValueError(f"{image.filename}: {error}") from None
        output[:] = np.asarray(pixels.resize(output.shape[:0:-1])).transpose(2, 0, 1)


def create_block(size, total_size):
    if sys.platform == "win32":
        file = tempfile.TemporaryFile()  # Only its unique name is used.
        name = os.path.basename(file.name)
        return file, (name, size), mmap.mmap(-1, size, tagname=name)
    folder = "/dev/shm"
    free = shutil.disk_usage(folder).free
    if total_size > free:
        raise OSError(errno.ENOSPC, f"Free space must be at least {total_size} bytes, got {free}", folder)
    file = tempfile.TemporaryFile(dir=folder)
    file.truncate(size)
    number = file.fileno()
    return file, (f"/proc/{os.getpid()}/fd/{number}", os.fstat(number)), mmap.mmap(number, 0)


def open_block(name, size_or_stat):
    if sys.platform == "win32":
        return mmap.mmap(-1, size_or_stat, tagname=name)
    with open(name, "r+b") as file:
        if not os.path.samestat(os.fstat(file.fileno()), size_or_stat):  # Closed, and its number names another file.
            raise FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT), name)
        return mmap.mmap(file.fileno(), 0)


def decode_worker(block_id, index, path, size, resolution):
    with Image.open(path) as image:
        if image.size != size:
            return False  # Does not fit its place: load_image_cpu decodes it.
        shape = image_shape(size, resolution)
        decode_rgb(image, np.ndarray(shape, np.uint8, buffer=open_block(*block_id), offset=index * math.prod(shape)))
    return True


class ImagePrefetch:
    def __init__(self, pool, resolution):
        self.pool = pool
        self.resolution = resolution
        self.pending = {}
        self.files = []
        self.cam_extrinsics = None

    def start(self, source, images, *, eval, load_test_cameras):
        self.cam_extrinsics = read_complete(read_extrinsics_binary,
                                            os.path.join(sparse_directory(source), "images.bin"))
        names = [extr.name for extr in self.cam_extrinsics.values()]
        splits = [[names[row] for row in rows] for rows in train_test_split(names, eval=eval)]
        self.decode(os.path.join(source, images), *(splits if load_test_cameras else splits[:1]))

    def decode(self, folder, *splits):
        splits = [sorted({os.path.join(folder, name) for name in names}) for names in splits if names]
        if not splits:
            return
        with Image.open(splits[0][0]) as image:
            size = image.size
        shape = image_shape(size, self.resolution)
        needed = [len(paths) * math.prod(shape) for paths in splits]
        blocks = [create_block(split_size, sum(needed)) for split_size in needed]  # All before the first decode.
        for paths, (file, block_id, block) in zip(splits, blocks):
            self.files.append(file)
            output = np.ndarray((len(paths), *shape), np.uint8, buffer=block)
            for index, path in enumerate(paths):
                decoded = self.pool.submit(decode_worker, block_id, index, path, size, self.resolution)
                self.pending[path] = output[index], decoded

    def take(self, path):
        image, future = self.pending.pop(path)
        return image if future.result() else None

    def close(self):
        wait([future for _, future in self.pending.values()])
        self.pending.clear()
        for file in self.files:
            threading.Thread(target=file.close, daemon=True).start()  # Frees the images that no tensor holds.
