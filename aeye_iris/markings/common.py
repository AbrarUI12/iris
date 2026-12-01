"""Shared helpers for marking-candidate detectors on the normalised (polar) iris.

All detectors return ``Candidate`` objects in polar coordinates. A candidate is a
*visual* finding ("a region darker than its surroundings"), never an anatomical or
health classification; see docs in each module.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property

import cv2
import numpy as np
from scipy.ndimage import median_filter

from ..types import NormalizedIris


@dataclass
class Candidate:
    kind: str
    mask: np.ndarray  # polar bool mask (n_r x n_t)
    score: float
    attrs: dict = field(default_factory=dict)

    @cached_property
    def angular_bounds(self) -> tuple[int, int, int]:
        return angular_bounds(self.mask)

    @cached_property
    def bbox(self) -> list[int]:
        rows = np.flatnonzero(self.mask.any(axis=1))
        start, end, _ = self.angular_bounds
        return [int(rows[0]), start, int(rows[-1]), end]

    @cached_property
    def centroid(self) -> tuple[float, float]:
        ys, xs = np.nonzero(self.mask)
        # circular mean for theta
        n_t = self.mask.shape[1]
        ang = xs / n_t * 2 * np.pi
        sn, cs = np.sin(ang).mean(), np.cos(ang).mean()
        if np.hypot(sn, cs) < 1e-12:
            start, _, extent = self.angular_bounds
            col = (start + (extent - 1) / 2) % n_t
        else:
            col = (np.arctan2(sn, cs) * n_t / (2 * np.pi)) % n_t
        return float(ys.mean()), float(col % n_t)


def angular_bounds(mask: np.ndarray) -> tuple[int, int, int]:
    """Shortest enclosing inclusive arc. A wrapped arc has start > end."""
    width = mask.shape[1]
    columns = np.flatnonzero(mask.any(axis=0))
    if len(columns) == width:
        return 0, width - 1, width
    gaps = np.diff(columns, append=columns[0] + width)
    cut = int(gaps.argmax())
    return int(columns[(cut + 1) % len(columns)]), int(columns[cut]), width - int(gaps[cut]) + 1


def polar_lab(norm: NormalizedIris) -> np.ndarray:
    cache = norm._lab_cache
    if cache is not None and cache[0] is norm.image:
        return cache[1]
    lab = cv2.cvtColor(norm.image, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab[..., 0] *= 100 / 255
    lab[..., 1:] -= 128
    norm._lab_cache = (norm.image, lab)
    return lab


def wrap_pad(a: np.ndarray, p: int) -> np.ndarray:
    """Pad along theta (axis 1) circularly and along r (axis 0) by reflection."""
    extra = ((0, 0),) * (a.ndim - 2)
    a = np.pad(a, ((0, 0), (p, p)) + extra, mode="wrap")
    return np.pad(a, ((p, p), (0, 0)) + extra, mode="reflect")


def unpad(a: np.ndarray, p: int) -> np.ndarray:
    return a[p:-p, p:-p] if p else a


def polar_morphology(mask: np.ndarray, op: int, kernel: np.ndarray) -> np.ndarray:
    """Apply the existing radial border rule and a periodic angular border."""
    pad = 2 * (kernel.shape[1] // 2)
    if not pad:
        return cv2.morphologyEx(mask, op, kernel)
    padded = np.pad(mask, ((0, 0), (pad, pad)), mode="wrap")
    return cv2.morphologyEx(padded, op, kernel)[:, pad:-pad]


def masked_background(x: np.ndarray, valid: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Robust local background (median) that ignores invalid pixels by filling them with
    the row median first. size = (rows, cols) window."""
    x = x.copy()
    for i in range(x.shape[0]):
        v = valid[i]
        x[i, ~v] = np.median(x[i, v]) if v.any() else np.median(x[valid]) if valid.any() else 0
    # median on a theta-downsampled grid (4x), then upsample: ~10x faster, same scale
    f = 4
    n_r, n_t = x.shape
    xs = x.reshape(n_r, n_t // f, f).mean(axis=2) if n_t % f == 0 else cv2.resize(x, (n_t // f, n_r), interpolation=cv2.INTER_AREA)
    sz = (size[0], max(3, size[1] // f | 1))
    p = max(sz)
    bg = unpad(median_filter(wrap_pad(xs, p), size=sz, mode="nearest"), p)
    return cv2.resize(bg.astype(np.float32), (n_t, n_r), interpolation=cv2.INTER_LINEAR)


def robust_sigma(x: np.ndarray) -> float:
    med = np.median(x)
    return float(np.median(np.abs(x - med)) * 1.4826 + 1e-6)


def components(mask: np.ndarray, valid: np.ndarray, min_area: int, max_area: int,
               kind: str, score_map: np.ndarray, extra=None) -> list[Candidate]:
    """Connected components -> candidates; merges components across the 0/360 seam."""
    m = (mask & valid).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    parents = list(range(n))

    def root(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    # Join the two borders, including diagonal neighbours for 8-connectivity.
    height = m.shape[0]
    for row in np.flatnonzero(m[:, 0]):
        left = int(labels[row, 0])
        for right in labels[max(0, row - 1):min(height, row + 2), -1]:
            if right:
                a, b = root(left), root(int(right))
                parents[max(a, b)] = min(a, b)

    groups = {}
    for i in range(1, n):
        groups.setdefault(root(i), []).append(i)
    out = []
    for group in groups.values():
        area = sum(int(stats[i, cv2.CC_STAT_AREA]) for i in group)
        if area < min_area or area > max_area:
            continue
        cm = labels == group[0] if len(group) == 1 else np.isin(labels, group)
        sc = float(score_map[cm].mean())
        attrs = extra(cm) if extra else {}
        out.append(Candidate(kind, cm, sc, attrs))
    return out


def shape_attrs(cm: np.ndarray) -> dict:
    ys = np.flatnonzero(cm.any(axis=1))
    h = ys.max() - ys.min() + 1
    _, _, w = angular_bounds(cm)
    return {"area_px": int(cm.sum()), "radial_extent": int(h), "angular_extent": int(w),
            "elongation_radial": float(h / max(w, 1))}
