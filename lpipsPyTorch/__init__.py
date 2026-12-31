import os
from uuid import uuid4
import torch
import torch.nn as nn


class LPIPS(nn.Module):
    """LPIPS v0.1 for two RGB images in [0, 1] shaped [1, 3, H, W]."""
    # Images beyond the free memory are scored in bands; the margin covers the rows that a feature sees.
    pixel_bytes = 2048
    band_margin = 128

    def __init__(self):
        super().__init__()
        self.net = VGG16()
        with torch.device("meta"):
            self.lin = nn.ModuleList(nn.Conv2d(block[-1], 1, kernel_size=1, bias=False) for block in self.net.blocks)
        weights = vgg_linear_weights()
        self.lin.load_state_dict({f"{i}.weight": weights[f"lin{i}.model.1.weight"] for i in range(len(self.lin))},
                                 assign=True)
        self.requires_grad_(False)

    def forward(self, x, y):
        height, band_rows = x.shape[2], self.band_rows(x)
        scores, first = [], 0
        while first < height:
            begin = max(first - self.band_margin, 0)
            end = min(begin + band_rows, height)
            last = end - self.band_margin if end < height else end
            scores += self.score_band(x[:, :, begin:end], y[:, :, begin:end], first - begin, last - begin, height)
            first = last
        return torch.cat(scores, 0).sum(0, True)

    def band_rows(self, x):
        height, width = x.shape[2:]
        if not x.is_cuda:
            return height
        free = torch.cuda.mem_get_info()[0] + torch.cuda.memory_reserved() - torch.cuda.memory_allocated()
        return max(free // self.pixel_bytes // width // self.band_margin, 3) * self.band_margin

    def score_band(self, x, y, first, last, height):
        scores = []
        for level, (lin, fx, fy) in enumerate(zip(self.lin, self.net(x), self.net(y))):
            distance = lin(nn.functional.mse_loss(fx, fy, reduction="none"))[:, :, first >> level:last >> level]
            scores.append(distance.mean((2, 3), True) * (distance.shape[2] / (height >> level)))
        return scores


class VGG16(nn.Module):
    blocks = ((64, 64), (128, 128), (256, 256, 256), (512, 512, 512), (512, 512, 512))

    def __init__(self):
        super().__init__()
        self.register_buffer("shift", torch.tensor([-.030, -.088, -.188])[None, :, None, None])
        self.register_buffer("scale", torch.tensor([.458, .448, .450])[None, :, None, None])
        self.layers, self.taps = vgg16_features()

    def forward(self, x):
        x = (x - self.shift) / self.scale
        activations = []
        for index, layer in enumerate(self.layers):
            x = layer(x)
            if index in self.taps:
                activations.append(x / (torch.sqrt(torch.sum(x ** 2, dim=1, keepdim=True)) + 1e-10))
        return activations


def vgg16_features():
    layers, taps, in_channels = [], [], 3
    with torch.device("meta"):
        for block in VGG16.blocks:
            if layers:
                layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
            for channels in block:
                layers += [nn.Conv2d(in_channels, channels, kernel_size=3, padding=1), nn.ReLU(inplace=True)]
                in_channels = channels
            taps.append(len(layers) - 1)
        features = nn.Sequential(*layers)
    path = os.path.join(torch.hub.get_dir(), "checkpoints", "vgg16_features-397923af.pth")
    if not os.path.isfile(path):
        save_vgg16_features(path)
    features.load_state_dict(torch.load(path, mmap=True, weights_only=True), assign=True)
    return features, tuple(taps)


def save_vgg16_features(path):
    state_dict = torch.hub.load_state_dict_from_url("https://download.pytorch.org/models/vgg16-397923af.pth",
                                               progress=False, check_hash=True)
    prefix = "features."
    temp = f"{path}.{uuid4().hex}.tmp"
    torch.save({key[len(prefix):]: value for key, value in state_dict.items() if key.startswith(prefix)}, temp)
    os.replace(temp, path)


def vgg_linear_weights():
    url = "https://raw.githubusercontent.com/richzhang/PerceptualSimilarity/master/lpips/weights/v0.1/vgg.pth"
    return torch.hub.load_state_dict_from_url(url, progress=False, map_location="cpu", weights_only=True)
