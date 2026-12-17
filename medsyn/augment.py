"""A plain augmentation of real images, used as a control in the value experiment: if perturbed copies
of real images help as much as synthetic images do, the synthetic images acted as an augmentation."""
import math

import torch
import torch.nn.functional as F

_RGB_TO_YIQ = torch.tensor([[0.299, 0.587, 0.114], [0.596, -0.274, -0.322], [0.211, -0.523, 0.312]])


def colour_blur(x, seed, brightness=0.2, contrast=0.2, saturation=0.3, hue=0.05, max_sigma=1.0):
    """Random brightness, contrast, saturation and hue (what another stain or scanner changes) followed by a
    Gaussian blur of random width (diffusion samples are slightly soft). Every image gets its own draw.
    x: float images (N, 3, H, W) in [-1, 1]; returns the same format. Deterministic for a given seed."""
    g = torch.Generator().manual_seed(int(seed))       # draws are made on the CPU, so they do not depend on the device
    n, dev = len(x), x.device
    u = lambda lo, hi: (torch.rand(n, 1, 1, 1, generator=g) * (hi - lo) + lo).to(dev)
    y = (x.float() + 1) / 2
    y = y * u(1 - brightness, 1 + brightness)
    mean = y.mean(dim=(1, 2, 3), keepdim=True)
    y = (y - mean) * u(1 - contrast, 1 + contrast) + mean
    if y.shape[1] == 3:
        gray = (0.299 * y[:, 0] + 0.587 * y[:, 1] + 0.114 * y[:, 2]).unsqueeze(1)
        y = gray + (y - gray) * u(1 - saturation, 1 + saturation)
        theta = u(-hue, hue).view(n) * 2 * math.pi           # rotate the two colour axes of YIQ
        rot = torch.zeros(n, 3, 3, device=dev)
        rot[:, 0, 0] = 1
        rot[:, 1, 1] = rot[:, 2, 2] = torch.cos(theta)
        rot[:, 1, 2] = -torch.sin(theta)
        rot[:, 2, 1] = torch.sin(theta)
        m = _RGB_TO_YIQ.to(dev)
        y = torch.einsum("nij,njhw->nihw", torch.linalg.inv(m) @ rot @ m, y)
    sigma = (torch.rand(n, generator=g) * max_sigma).clamp_min(1e-3).to(dev)
    d = torch.arange(-2, 3, device=dev).float()
    kernel = torch.exp(-d[None] ** 2 / (2 * sigma[:, None] ** 2))
    kernel = (kernel / kernel.sum(1, keepdim=True)).repeat_interleave(y.shape[1], 0)     # one kernel per image and channel
    c, h, w = y.shape[1:]
    y = F.pad(y.reshape(1, n * c, h, w), (2, 2, 2, 2), mode="reflect")
    y = F.conv2d(y, kernel[:, None, None, :], groups=n * c)
    y = F.conv2d(y, kernel[:, None, :, None], groups=n * c).reshape(n, c, h, w)
    return y.clamp(0, 1) * 2 - 1
