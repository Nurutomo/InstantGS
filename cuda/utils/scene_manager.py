import atexit
import gc
import os
import sys
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import suppress
from utils.image_prefetch import ImagePrefetch, decode_pool


class SceneManager:
    def __init__(self, jobs, training):
        self.jobs = jobs
        self.training = training
        self.pool = decode_pool()
        self.prefetched = {0: self.start_prefetch(jobs[0])}

    def start_prefetch(self, job):
        prefetch = ImagePrefetch(self.pool, job.resolution)
        if self.training:
            prefetch.start(os.path.abspath(job.source_path), job.images, eval=job.eval,
                           load_test_cameras=job.metrics_only)
        return prefetch

    def __iter__(self):
        if sys.platform != "win32":
            os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
        gc.disable()  # The import of torch leaves nothing to collect.
        with ThreadPoolExecutor(max_workers=1) as pool:
            ready = pool.submit(open_device)
            prewarmed = pool.submit(prewarm_kernels, ready, self.jobs[0], self.training)
            atexit.register(wait, [prewarmed])  # Interrupts can end the wait below; Python must outlive both calls.
            from utils.general_utils import safe_state
            ready.result()
        gc.freeze()
        gc.enable()

        for index, job in enumerate(self.jobs):
            if index:
                from instantgs import device

                device.synchronize()
                device.reset_rasterizer_state()
            self.index = index
            self.prefetch = self.prefetched.pop(index, None) or self.start_prefetch(job)
            safe_state(job.quiet)
            yield job

    def prefetch_next(self):
        if self.index + 1 < len(self.jobs):
            with suppress(Exception):
                self.prefetched[self.index + 1] = self.start_prefetch(self.jobs[self.index + 1])


def open_device():
    import instantgs_context

    instantgs_context.open_device()


def prewarm_kernels(ready, args, training):
    """Vulkan's driver compiles its kernels here; CUDA's come compiled. An error comes again at their use."""
    ready.result()
    import instantgs_context

    if instantgs_context.TENSOR_DEVICE == "cuda":
        return
    if training:
        instantgs_context.prewarm_training(args.batch_sizes)
    if not training or args.metrics_only:
        instantgs_context.prewarm_render()
