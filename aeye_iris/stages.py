"""Shared measurements and runtime resources for the selected and comparison stages."""
from __future__ import annotations

import hashlib
import inspect
import json
from collections import OrderedDict
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from .color import LearnedColor, classify_thresholds_details, iris_pixels_lab
from .geometry import annulus_mask
from .markings.detectors import DETECTORS, collarette, fibre_orientation, strict_filter
from .segment import build
from .types import ColorOut, EllipseOut, MarkingOut, SegmentationOut, Status

ROOT = Path(__file__).resolve().parents[1]
EYE_SIDES = ("left", "right")
MARKING_TYPES = (*DETECTORS, "collarette", "fibre_type")
MARKING_METHODS = {kind: methods for kind, (_, methods) in DETECTORS.items()} | {
    "collarette": ("gradient", "texture"),
    "fibre_type": ("structure_tensor", "gabor"),
}
EXTRA_IMAGES = ("iris_mask", "pupil_mask", "normalized", "polar_valid")
STRICT_FILTER_DEFAULTS = {"score_gain": 1.25, "min_solidity": 0.6, "max_per_eye": 3}


def canonical(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def resolve_artifact(name) -> Path:
    path = Path(name)
    return (path if path.is_file() else ROOT / path).resolve()


@lru_cache(maxsize=32)
def _artifact_hash(path: Path, mtime_ns: int, size: int) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def artifact(path: Path) -> dict:
    try:
        label = path.relative_to(ROOT).as_posix()
    except ValueError:
        label = path.name
    try:
        stat = path.stat()
        return {"path": label, "sha256": _artifact_hash(path, stat.st_mtime_ns, stat.st_size)}
    except OSError:
        return {"path": label, "sha256": None}


def effective_parameters(cls, supplied: dict) -> dict:
    """Include inherited keyword defaults for the existing segmenter constructors."""
    defaults = {}
    for base in reversed(cls.__mro__[:-1]):
        for name, param in inspect.signature(base.__init__).parameters.items():
            if param.default is not inspect.Parameter.empty:
                defaults[name] = param.default
    return defaults | supplied


class BoundedCache(OrderedDict):
    """Bound retained images and masks when an experiment grid has many variants."""

    def __init__(self):
        super().__init__()
        self.pinned = set()

    def __getitem__(self, key):
        value = super().__getitem__(key)
        self.move_to_end(key)
        return value

    def __setitem__(self, key, value):
        super().__setitem__(key, value)
        self.move_to_end(key)
        if len(self) > 8 + len(self.pinned):
            oldest = next(k for k in self if k not in self.pinned)
            del self[oldest]


class Resources:
    """Share model instances across eyes, batch pairs and identical configurations."""

    def __init__(self):
        self.segmenters = {}
        self.models = {}

    def segmenter(self, spec):
        key = canonical(spec)
        if key not in self.segmenters:
            self.segmenters[key] = build(spec["name"], **spec.get("params", {}))
        return self.segmenters[key]

    def model(self, model_class, path):
        resolved = resolve_artifact(path)
        key = model_class, resolved
        if key not in self.models:
            self.models[key] = model_class.load(resolved)
        return self.models[key]


def segmentation_output(seg, visible_fraction):
    def ellipse(value):
        return EllipseOut(**value.to_dict()) if value is not None else None

    return SegmentationOut(method_version=seg.method, pupil=ellipse(seg.pupil),
                           iris=ellipse(seg.iris), visible_iris_fraction=round(visible_fraction, 4))


def segmentation_details(seg, quality, geometry_review: bool) -> dict:
    if seg is None:
        return {"status": "not_evaluated"}
    output = segmentation_output(seg, quality.get("visible_frac", 0.0)).model_dump()
    if "visible_frac" not in quality:
        output["visible_iris_fraction"] = None
    extra = seg.extra
    return {
        **output, "status": "evaluated" if seg.ok else "failed",
        "model_name": extra.get("model_name"), "model_version": extra.get("model_name"),
        "routing": extra.get("routing"), "unusual_geometry": geometry_review,
        "review_required": geometry_review or bool(extra.get("pupil_estimated")),
        "boundary_confidence": extra.get("boundary_confidence"),
        "diagnostics": extra,
    }


def color_pixels(bgr, seg, trim):
    mask = seg.iris_mask
    if mask is None:
        mask = annulus_mask(bgr.shape[:2], seg.pupil, seg.iris)
    return iris_pixels_lab(bgr, mask, seg.pupil, seg.iris, trim=trim)


def measure_color(lab, model: LearnedColor | None, margin: float):
    if len(lab) < 200:
        return None, {"status": "unassessable", "pixel_count": len(lab)}
    if model is not None:
        category, confidence, probabilities = model.predict_details(lab, margin)
        method = f"color_{model.p['model']}_{model.kind}"
    else:
        category, confidence, probabilities = classify_thresholds_details(lab, margin)
        method = "color_thresholds_v1"
    color = ColorOut(category=category, confidence=round(confidence, 3),
                     lab_median=[round(float(x), 2) for x in np.median(lab, 0)], method_version=method)
    return color, {"status": "evaluated", **color.model_dump(),
                   "class_probabilities": probabilities, "pixel_count": len(lab)}


def marking_settings(kind, settings):
    supplied = dict(settings)
    supplied.setdefault("method", MARKING_METHODS[kind][0])
    if kind in DETECTORS:
        defaults = {"k": 3.0, "strict": False, "strict_filter": dict(STRICT_FILTER_DEFAULTS)}
        if kind == "lacuna":
            defaults["min_elong"] = 1.2
        if kind == "contraction_furrow":
            defaults.update(min_arc_deg=25.0, rho_min=0.35)
    elif kind == "collarette":
        defaults = {"search": (0.15, 0.6)}
    else:
        defaults = {"threshold": 0.2}
    allowed = set(defaults) | {"method"}
    if kind in DETECTORS:
        allowed.add("max_per_eye")
        limit = supplied.get("max_per_eye")
        if limit is not None and (not isinstance(limit, int) or limit < 1):
            raise ValueError(f"{kind} max_per_eye must be a positive integer")
        if "strict_filter" in supplied:
            filter_settings = supplied["strict_filter"]
            if set(filter_settings) - set(STRICT_FILTER_DEFAULTS):
                raise ValueError(f"unknown {kind} strict-filter parameters")
            supplied["strict_filter"] = STRICT_FILTER_DEFAULTS | filter_settings
    if set(supplied) - allowed:
        raise ValueError(f"unknown {kind} parameters: {', '.join(sorted(set(supplied) - allowed))}")
    return defaults | supplied


def marking_method(kind, settings):
    method = settings["method"]
    if kind in DETECTORS:
        k = settings["k"]
        suffix = "_strict" if settings["strict"] else ""
        return f"{kind}_{method}_k{k}{suffix}"
    if kind == "fibre_type":
        return f"fibre_{method}"
    return f"{kind}_{method}"


def measure_marking(norm, zones, kind, settings, *, cache=None):
    """Return records and matching masks. An unavailable measurement stays unassessable."""
    params = dict(settings)
    method = params.pop("method")
    version = marking_method(kind, settings)
    if method not in MARKING_METHODS[kind]:
        raise ValueError(f"unknown {kind} method: {method}")
    if kind in DETECTORS:
        limit = params.pop("max_per_eye", None)
        strict = params.pop("strict")
        filter_settings = params.pop("strict_filter")
        detect = DETECTORS[kind][0]
        if cache is None:
            raw = detect(norm, method, **params)
        else:
            key = ("marking", id(norm), kind, method, canonical(params))
            if key not in cache:
                cache[key] = norm, detect(norm, method, **params)
            raw = cache[key][1]
        candidates = sorted(strict_filter(raw, params["k"], **filter_settings) if strict else raw,
                            key=lambda c: -c.score)
        records = []
        for i, candidate in enumerate(candidates, 1):
            bbox = candidate.bbox
            _, _, extent = candidate.angular_bounds
            n_r, n_t = candidate.mask.shape
            sector, ring = zones.zone_of_polar(*candidate.centroid, n_r, n_t)
            if extent == n_t:
                sector = None
            records.append(MarkingOut(
                marking_type=kind, status=Status.present_candidate, region_id=f"{kind}_{i}",
                sector=sector, ring=ring, polar_bbox=bbox, score=round(candidate.score, 3),
                attributes=candidate.attrs, method_version=version,
            ))
        if not records:
            records.append(MarkingOut(marking_type=kind, status=Status.not_detected, method_version=version))
        return records, dict(zip((r.region_id for r in records if r.region_id), candidates)), limit
    if kind == "collarette":
        values = collarette(norm, method, **params)
        region = "collarette"
    else:
        threshold = params.pop("threshold")
        values = fibre_orientation(norm, method, **params)
        if values:
            index = values["radial_index"]
            values["label"] = "radial" if index > threshold else "transverse" if index < -threshold else "mixed"
        region = "fibre"
    if not values:
        return [MarkingOut(marking_type=kind, status=Status.unassessable, method_version=version)], {}, None
    if "rho_curve" in values:
        values["rho_curve"] = values["rho_curve"].tolist()
    return [MarkingOut(marking_type=kind, status=Status.present_candidate, region_id=region,
                       attributes=values, method_version=version)], {}, None


def write_png(path: Path, pixels: np.ndarray):
    _, encoded = cv2.imencode(".png", pixels)
    path.write_bytes(encoded.tobytes())
