import ctypes
import errno
import os
import sys
from pathlib import Path
from uuid import uuid4


CFG_ARGS_FILENAME = "config.json"
POINT_CLOUD_DIR = "point_cloud"

# Read once, when NumPy loads: OpenBLAS threads stall while the decode processes fill the cores.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")


def point_cloud_path(model_path, iteration):
    return os.path.join(model_path, POINT_CLOUD_DIR, f"iteration_{iteration}", "point_cloud.ply")


def search_for_max_iteration(model_path):
    root = os.path.join(model_path, POINT_CLOUD_DIR)
    prefix = "iteration_"
    names = os.listdir(root) if os.path.isdir(root) else []
    iterations = [int(suffix) for name in names if name.startswith(prefix)
                  and (suffix := name.removeprefix(prefix)).isdecimal()
                  and os.path.isfile(point_cloud_path(model_path, int(suffix)))]
    if not iterations:
        raise FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT), point_cloud_path(model_path, "*"))
    return max(iterations)


def replace_file(path, parts, *, create_only=False):
    directory, name = os.path.split(path)
    staged = os.path.join(directory, f".{name}-{uuid4().hex}.tmp")
    try:
        with open(staged, "xb") as file:
            file.writelines(parts)
        if create_only:
            os.link(staged, path)
        else:
            os.replace(staged, path)
    finally:
        Path(staged).unlink(missing_ok=True)


def usable_cpu_count():
    # Windows lets a process pool wait for at most 61 processes.
    return min(os.cpu_count(), 61) if sys.platform == "win32" else len(os.sched_getaffinity(0))


def worker_count(jobs):
    return max(1, min(usable_cpu_count(), jobs))


def exit_process():
    sys.stdout.flush()
    if sys.platform != "win32":
        # omp_pause_hard: the OpenMP library removes its file in /dev/shm.
        ctypes.CDLL(None).omp_pause_resource_all(2)
    os._exit(0)
