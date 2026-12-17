"""Does an imagined future depend on its actions? Scores for a group of K branches from one state (K action chunks,
each executed for real and imagined): a distance matrix ``D[i, j] = d(imagined_i, real_j)``.

* ``own_closer``: over ordered pairs (i, j != i), the share with ``D[i, i] < D[i, j]`` (ties half): chance 0.5,
  a faithful action-conditioned model ~1;
* ``top1``: the share of rows whose nearest real outcome is their own (chance 1 / K);
* ``spread``: how far apart the imagined futures are vs how far apart the real ones are.

Image distances: ``mae`` (mean absolute pixel difference), ``neg_psnr``; DINOv2 / LPIPS in ``FeatureDistance``
(torch, lazily loaded).
"""
from __future__ import annotations

from itertools import combinations
from typing import Callable, Sequence

import numpy as np


def mae(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.abs(np.asarray(a, np.float32) - np.asarray(b, np.float32)).mean())


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(((np.asarray(a, np.float32) - np.asarray(b, np.float32)) ** 2).mean())
    return 99.0 if mse <= 1e-10 else float(10 * np.log10(255.0 ** 2 / mse))


def neg_psnr(a: np.ndarray, b: np.ndarray) -> float:
    return -psnr(a, b)


def matrix(imagined: Sequence, real: Sequence, dist: Callable) -> np.ndarray:
    """``D[i, j] = dist(imagined[i], real[j])``."""
    return np.array([[dist(a, b) for b in real] for a in imagined], np.float64)


def own_closer(D: np.ndarray, rows: Sequence[int] | None = None) -> tuple[float, int]:
    """(share of pairs (i in ``rows``, j != i) with ``D[i, i] < D[i, j]``, ties half; number of pairs)."""
    K = len(D)
    rows = range(K) if rows is None else rows
    s, n = 0.0, 0
    for i in rows:
        for j in range(K):
            if j != i and np.isfinite(D[i, j]) and np.isfinite(D[i, i]):
                s += 1.0 if D[i, i] < D[i, j] else 0.5 if D[i, i] == D[i, j] else 0.0
                n += 1
    return (s / n if n else float("nan")), n


def top1(D: np.ndarray, rows: Sequence[int] | None = None) -> tuple[float, int]:
    rows = list(range(len(D)) if rows is None else rows)
    hits = [float(np.argmin(D[i]) == i) for i in rows]
    return (float(np.mean(hits)) if hits else float("nan")), len(hits)


def spread(imagined: Sequence, real: Sequence, dist: Callable = mae) -> tuple[float, float]:
    """(mean ``dist`` between the imagined futures of different branches, the same between their real futures)."""
    pairs = list(combinations(range(len(real)), 2))
    if not pairs:
        return float("nan"), float("nan")
    return (float(np.mean([dist(imagined[i], imagined[j]) for i, j in pairs])),
            float(np.mean([dist(real[i], real[j]) for i, j in pairs])))


def point_matrix(imagined_pts: np.ndarray, real_pts: np.ndarray) -> np.ndarray:
    """(K, d) imagined and real readouts (hand or object positions) -> ``D[i, j] = |imagined_i - real_j|``."""
    a, b = np.asarray(imagined_pts, np.float64), np.asarray(real_pts, np.float64)
    return np.linalg.norm(a[:, None] - b[None], axis=-1)


class FeatureDistance:
    """``1 - cos`` of DINOv2 ViT-S/14 patch features (mean over patches of per-patch cosine; images resized to 224)
    and LPIPS (AlexNet). Needs torch; weights from torch.hub / the ``lpips`` package."""

    def __init__(self, device: str = "cuda", lpips_net: str | None = "alex"):
        import torch
        self.torch, self.device = torch, device
        self.dino = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14").to(device).eval()
        self.lp = None
        if lpips_net:
            import lpips
            self.lp = lpips.LPIPS(net=lpips_net, verbose=False).to(device).eval()
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    def _t(self, ims):
        x = self.torch.as_tensor(np.stack([np.asarray(i) for i in ims])).to(self.device).permute(0, 3, 1, 2).float()
        return x / 255.0

    def dino_tokens(self, ims):
        import torch.nn.functional as F
        with self.torch.no_grad():
            x = F.interpolate(self._t(ims), size=(224, 224), mode="bilinear", align_corners=False)
            f = self.dino.forward_features((x - self.mean) / self.std)["x_norm_patchtokens"]
            return F.normalize(f, dim=-1)                                    # (N, 256, 384)

    def dino_matrix(self, imagined, real) -> np.ndarray:
        a, b = self.dino_tokens(imagined), self.dino_tokens(real)
        return (1.0 - self.torch.einsum("ipc,jpc->ijp", a, b).mean(-1)).cpu().numpy().astype(np.float64)

    def lpips_matrix(self, imagined, real) -> np.ndarray:
        if self.lp is None:
            return np.full((len(imagined), len(real)), np.nan)
        with self.torch.no_grad():
            a, b = self._t(imagined) * 2 - 1, self._t(real) * 2 - 1
            K, L = len(a), len(b)
            d = self.lp(a.repeat_interleave(L, 0), b.repeat(K, 1, 1, 1)).view(K, L)
        return d.cpu().numpy().astype(np.float64)
