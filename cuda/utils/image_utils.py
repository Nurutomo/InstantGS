from concurrent.futures import ThreadPoolExecutor
from functools import cache
import instantgs_context
import torch
from utils.general_utils import ProgressBar
from instantgs import device, image_ops
from lpipsPyTorch import LPIPS
from utils.loss_utils import ssim


def view_batches(views, *, quiet):
    chunk_size = 8
    progress_bar = ProgressBar(len(views), "Rendering progress", quiet=quiet)
    for start in range(0, len(views), chunk_size):
        chunk = views[start:start + chunk_size]
        yield start, chunk
        progress_bar.update(len(chunk))
    progress_bar.close()


lpips_loader = ThreadPoolExecutor(max_workers=1)


@cache
def preload_lpips():
    return lpips_loader.submit(LPIPS)


def metric_device():
    return "cuda" if torch.cuda.is_available() else "cpu"


def metric_kernels():
    vulkan = instantgs_context.TENSOR_DEVICE == "cpu"
    return device.metrics if vulkan and not torch.cuda.is_available() else None


def prewarm_convolution():
    # Loads cuDNN while LPIPS loads.
    image, filters = (torch.zeros(shape, device=metric_device()) for shape in ((1, 3, 64, 64), (64, 3, 3, 3)))
    torch.conv2d(image, filters, padding=1).cpu()


@cache
def load_lpips():
    if kernels := metric_kernels():
        return kernels.LPIPS(list(preload_lpips().result().parameters()))
    with ThreadPoolExecutor(max_workers=1) as pool:
        prewarm = pool.submit(prewarm_convolution)
        lpips = preload_lpips().result().to(metric_device())
        prewarm.result()
    return lpips


def psnr(img1, img2):
    # Per leading index (channel of a [C, H, W] image, image of a batch), peak value 1
    mse = (img1 - img2).square().flatten(1).mean(1, keepdim=True)
    return 20 * torch.log10(1.0 / mse.sqrt())


class ImageMetrics:
    def __init__(self, lpips):
        self.device = metric_device()
        kernels = metric_kernels()
        self.image_pair = (kernels or image_ops).metric_image_pair
        self.metrics = {"SSIM": kernels.ssim if kernels else ssim, "PSNR": kernels.psnr if kernels else psnr}
        if lpips is not None:
            self.metrics["LPIPS"] = lpips
        self.scores = {name: [] for name in self.metrics}

    @torch.no_grad()
    def add(self, images):
        for prediction, target in images:
            image, gt_image = self.image_pair(image=prediction.to(self.device), target=target.to(self.device))
            height, width = target.shape[-2:]
            if "LPIPS" in self.metrics and min(width, height) < 16:
                raise ValueError(f"image sides must be at least 16, got {width}x{height}")
            for name, metric in self.metrics.items():
                self.scores[name].append(metric(image, gt_image))

    def per_view_scores(self):
        return {metric: torch.stack(values).reshape(-1).cpu() for metric, values in self.scores.items()}
