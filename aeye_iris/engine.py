"""Run the selected pipeline and retain stage data for optional comparisons."""
from __future__ import annotations

import hashlib
import time
from dataclasses import asdict
from functools import cached_property
from pathlib import Path

import cv2
import numpy as np
import yaml

from . import __version__
from .color import LearnedColor
from .normalize import normalize, polar_mask_to_image
from .quality import QualityModel, QualityThresholds, assess, image_metrics, iris_metrics, precheck, unusual_geometry
from .schema_v2 import candidate_id, method_record
from .segment.base import run_segmenter
from .stages import (
    EYE_SIDES, EXTRA_IMAGES, MARKING_TYPES, BoundedCache, Resources, artifact, canonical,
    color_pixels, effective_parameters, marking_method, marking_settings, measure_color,
    measure_marking, resolve_artifact, segmentation_details, segmentation_output, write_png,
)
from .types import EyeObservation, MarkingOut, ScanObservation, SegResult, Status
from .zones import ZoneMap

DEFAULT_CONFIG = Path(__file__).with_name("pipeline.yaml")


def elapsed(start):
    return (time.perf_counter() - start) * 1000


class EyeWork:
    """Inputs and bounded intermediates scoped to one input photo."""

    def __init__(self, image, side, comparisons=False):
        self.image = image
        self.side = side
        self.resolution = [image.shape[1], image.shape[0]]
        self.cache = BoundedCache()
        self.preprocessing = BoundedCache() if comparisons else None

    @cached_property
    def metrics(self):
        return image_metrics(self.image)

    def segment(self, spec, segmenter):
        key = "seg", canonical(spec)
        if key not in self.cache:
            self.cache[key] = run_segmenter(segmenter, self.image, self.preprocessing)
        return self.cache[key]

    def iris_metrics(self, seg):
        key = "iris_metrics", id(seg)
        if key not in self.cache:
            self.cache[key] = seg, iris_metrics(self.image, seg)
        return self.cache[key][1]

    def lab(self, seg, trim):
        key = "lab", id(seg), trim
        if key not in self.cache:
            self.cache[key] = seg, color_pixels(self.image, seg, trim)
        return self.cache[key][1]

    def normalize(self, seg, parameters):
        key = "norm", id(seg), canonical(parameters)
        if key not in self.cache:
            self.cache[key] = seg, normalize(self.image, seg, eye_side=self.side, **parameters)
        return self.cache[key][1]


def segment_metadata(spec, segmenter):
    name = spec["name"]
    supplied = spec.get("params", {})
    params = effective_parameters(type(segmenter), supplied) if segmenter is not None else supplied
    engine = getattr(segmenter, "learned", segmenter)
    model_path = getattr(engine, "model_path", None)
    if model_path is None and name in ("auto", "onnx", "hybrid"):
        from .segment.learned import onnx_path
        model_path = onnx_path(params.get("model", "seg_small_160.onnx" if name == "auto" else "seg_small_224.onnx"))
    if name == "mediapipe":
        model_path = resolve_artifact("models/pretrained/iris_landmark.tflite")
    key_names = ("channel", "clahe", "inpaint", "work_size", "occl", "occl_k")
    prep = {key: params[key] for key in key_names if key in params}
    if name == "auto" and segmenter is not None:
        classical = effective_parameters(type(segmenter.classical), {
            "channel": "red", "clahe": True, "inpaint": True, "rmax_frac": segmenter.classical.rmax_frac,
        })
        prep["classical"] = {key: classical[key] for key in key_names}
    if name in ("auto", "onnx", "hybrid"):
        prep["learned"] = {"channel_order": "RGB", "scale": "uint8 / 255", "provider": "CPUExecutionProvider",
                           "resolution": [engine.size, engine.size] if hasattr(engine, "size") else None}
    return params, prep, artifact(model_path) if model_path is not None else None


class Pipeline:
    def __init__(self, config: dict | str | Path | None = None, *, mode=None, experiments_config=None,
                 stages=None, save_intermediates=None, resources=None):
        t0 = time.perf_counter()
        config = DEFAULT_CONFIG if config is None else config
        if not isinstance(config, dict):
            config = yaml.safe_load(Path(config).read_text(encoding="utf-8"))
        self.cfg = config
        execution = config.get("execution", {})
        self.mode = mode or execution.get("mode", "production")
        if self.mode not in ("production", "debug", "research"):
            raise ValueError(f"unknown execution mode: {self.mode}")
        self.save_intermediates = self.mode != "production" and (
            save_intermediates if save_intermediates is not None else execution.get("save_intermediates", False)
        )
        self.resources = resources if resources is not None else Resources()
        self.load_warnings = []
        self.model_loading_ms = 0.0
        self.seg_spec = config["segmentation"]
        self.seg = self._load("segmentation_model", self.resources.segmenter, self.seg_spec)
        self.seg_params, self.seg_preprocess, self.seg_artifact = segment_metadata(self.seg_spec, self.seg)
        if getattr(self.seg, "model_error", None):
            self.load_warnings.append(("segmentation_model", self.seg.model_error))
        qcfg = dict(config.get("quality", {}))
        qm_path = qcfg.pop("model_path", None)
        self.qt = QualityThresholds(**qcfg)
        self.qmodel = self._load("quality_model", self.resources.model, QualityModel, qm_path) if qm_path else None
        self.q_artifact = artifact(resolve_artifact(qm_path)) if qm_path else None
        n = config.get("normalization", {})
        self.norm_params = {"n_r": n.get("n_r", 64), "n_t": n.get("n_t", 512),
                            "mirror_left": n.get("mirror_left", False)}
        self.n_r, self.n_t, self.mirror_left = self.norm_params.values()
        c = config.get("color", {})
        cm_path = c.get("model_path")
        self.color_model = self._load("color_model", self.resources.model, LearnedColor, cm_path) if cm_path else None
        self.color_artifact = artifact(resolve_artifact(cm_path)) if cm_path else None
        self.color_margin = c.get("uncertain_margin", 0.15)
        self.color_trim = c.get("trim", 0.12)
        self.zones = ZoneMap.load(config["zone_map"]) if config.get("zone_map") else ZoneMap()
        self.mk = {kind: marking_settings(kind, config.get("markings", {}).get(kind, {})) for kind in MARKING_TYPES}
        self.experiments = None
        if self.mode != "production":
            from .experiments import Experiments
            self.experiments = Experiments(self, experiments_config, stages)
        self.initialization_ms = round(elapsed(t0), 3)

    def _load(self, name, loader, *args):
        t0 = time.perf_counter()
        try:
            return loader(*args)
        except Exception as exc:
            self.load_warnings.append((name, f"{type(exc).__name__}: {exc}"))
            return None
        finally:
            self.model_loading_ms += elapsed(t0)

    def configuration(self):
        return {
            "execution_mode": self.mode,
            "configuration_id": hashlib.sha256(canonical(self.cfg).encode()).hexdigest(),
            "effective": {
                "segmentation": {"name": self.seg_spec["name"], "parameters": self.seg_params,
                                 "preprocessing": self.seg_preprocess, "artifact": self.seg_artifact},
                "quality": {"method": "logistic" if self.qmodel else "rules", "thresholds": asdict(self.qt),
                            "risk_threshold": self.qmodel.thr if self.qmodel else None, "artifact": self.q_artifact},
                "normalization": self.norm_params,
                "color": {"method": self.color_model.p["model"] if self.color_model else "thresholds",
                          "uncertain_margin": self.color_margin, "trim": self.color_trim, "artifact": self.color_artifact},
                "markings": self.mk, "zone_map": asdict(self.zones),
                "orientation": {"column_zero": "12_o_clock", "right_eye": "clockwise_in_photo",
                                "left_eye": "counterclockwise_in_photo" if self.mirror_left else "clockwise_in_photo"},
            },
            "experiments": self.experiments.configuration() if self.experiments is not None else None,
            "save_intermediates": self.save_intermediates,
        }

    def _selected_methods(self, work, t, seg_data, norm_data, quality_steps):
        photo = work.resolution
        mark_input = [self.n_t, self.n_r]
        seg_dependency = {"segmentation": "selected"}
        norm_dependency = {**seg_dependency, "normalization": "selected"}
        quality_algorithm = quality_steps[-1]
        color_algorithm = self.color_model.p["model"] if self.color_model else "thresholds"
        stage = {
            "quality": method_record(
                quality_algorithm, {"thresholds": asdict(self.qt), "risk_threshold": self.qmodel.thr if self.qmodel else None},
                resolution=photo, dependencies=seg_dependency if "segmentation" in t else {},
                preprocessing={"global_working_max_side_px": 320, "local_iris_radius_cap_px": 100},
                selected=True, status="evaluated", runtime_ms=t["precheck"] + t.get("quality", 0),
                model=self.q_artifact if quality_algorithm == "logistic" else None,
            ),
            "segmentation": method_record(
                self.seg_spec["name"], self.seg_params, resolution=photo, dependencies={},
                preprocessing=self.seg_preprocess, status=seg_data["status"], selected=True,
                runtime_ms=t.get("segmentation"), model=self.seg_artifact, error=seg_data.get("diagnostics", {}).get("error"),
            ),
            "color": method_record(
                color_algorithm, {"uncertain_margin": self.color_margin, "trim": self.color_trim},
                resolution=photo, dependencies=seg_dependency, preprocessing={"space": "CIELAB", "specular_mask": True},
                status="evaluated" if "color" in t else "not_evaluated", selected=True, runtime_ms=t.get("color"),
                model=self.color_artifact,
            ),
            "normalization": method_record(
                "rubber_sheet", self.norm_params, resolution=photo, dependencies=seg_dependency, selected=True,
                status=norm_data["status"], runtime_ms=t.get("normalization"),
            ),
        }
        for kind, params in self.mk.items():
            stage[kind] = {
                "method_version": marking_method(kind, params),
                "record": method_record(params["method"], params, resolution=mark_input, dependencies=norm_dependency,
                                        preprocessing={"space": "CIELAB"}, selected=True,
                                        status="evaluated" if kind in t else "not_evaluated", runtime_ms=t.get(kind)),
            }
        return stage

    def analyze_eye(self, bgr, eye_side, image_id, overlay_dir=None, *, work=None) -> EyeObservation:
        start = time.perf_counter()
        work = work if work is not None else EyeWork(bgr, eye_side, self.experiments is not None)
        t = {}
        warnings = []
        t0 = time.perf_counter()
        pre = precheck(bgr, self.qt, metrics=work.metrics)
        t["precheck"] = elapsed(t0)
        seg, norm = None, None
        q = pre
        geometry_review = False
        seg_data = {"status": "not_evaluated"}
        if pre.status != "retake":
            t0 = time.perf_counter()
            if self.seg is None:
                seg = SegResult(None, None, method=self.seg_spec["name"],
                                extra={"error": next(message for code, message in self.load_warnings
                                                     if code == "segmentation_model")})
            else:
                try:
                    seg = work.segment(self.seg_spec, self.seg)
                except Exception as exc:
                    seg = SegResult(None, None, method=self.seg_spec["name"],
                                    extra={"error": f"{type(exc).__name__}: {exc}"})
            t["segmentation"] = elapsed(t0)
            t0 = time.perf_counter()
            local_metrics = work.iris_metrics(seg)
            q = assess(bgr, seg, self.qt, self.qmodel, pre=pre, local_metrics=local_metrics)
            geometry_review = unusual_geometry(local_metrics, self.qt)
            seg_data = segmentation_details(seg, q.metrics, geometry_review)
            if geometry_review:
                warnings.append(("unusual_geometry", "Unusual geometry: segmentation needs human review."))
            if seg.extra.get("pupil_estimated"):
                warnings.append(("estimated_pupil", "The segmenter estimated the pupil boundary."))
            if not seg.ok:
                warnings.append(("segmentation_failed", seg.extra.get("error", "Iris or pupil boundary not found.")))
            if seg.extra.get("routing", "").endswith("_fallback"):
                warnings.append(("segmentation_fallback", seg.extra["routing"]))
            t["quality"] = elapsed(t0)
        obs = EyeObservation(image_id=image_id, eye_side=eye_side, quality=q)
        quality_steps = ["precheck_rules"]
        if "quality" in t:
            quality_steps.append("rules")
        if "quality_risk" in q.metrics:
            quality_steps.append("logistic")
        for reason in q.reasons:
            if "unusual geometry" not in reason:
                warnings.append(("quality_" + q.status, reason))
        color_data = {"status": "unassessable"}
        norm_data = {"status": "not_evaluated"}
        masks = {}
        selection_limits = {}
        overlay_links = {}
        if seg is not None and seg.ok:
            obs.segmentation = segmentation_output(seg, q.metrics.get("visible_frac", 0.0))
            if q.color_assessable:
                t0 = time.perf_counter()
                obs.color, color_data = measure_color(work.lab(seg, self.color_trim), self.color_model, self.color_margin)
                t["color"] = elapsed(t0)
            if q.fine_markings_assessable or (self.save_intermediates and overlay_dir is not None):
                t0 = time.perf_counter()
                norm = work.normalize(seg, self.norm_params)
                norm_data = {"status": "evaluated", "resolution": [self.n_t, self.n_r],
                             "valid_fraction": float(norm.valid.mean())}
                t["normalization"] = elapsed(t0)
            if q.fine_markings_assessable:
                t0 = time.perf_counter()
                for kind, settings in self.mk.items():
                    started = time.perf_counter()
                    cache = work.cache if work.preprocessing is not None else None
                    records, localized, limit = measure_marking(norm, self.zones, kind, settings, cache=cache)
                    obs.markings.extend(records)
                    masks.update(localized)
                    selection_limits[kind] = limit
                    t[kind] = elapsed(started)
                t["markings"] = elapsed(t0)
            if overlay_dir is not None:
                t0 = time.perf_counter()
                overlay_links = self._overlay(obs, bgr, seg, norm, masks, overlay_dir)
                t["overlay"] = elapsed(t0)
        if not q.fine_markings_assessable or seg is None or not seg.ok:
            obs.markings.extend(MarkingOut(marking_type=kind, status=Status.unassessable,
                                           method_version=marking_method(kind, settings))
                                for kind, settings in self.mk.items())
        details = obs._details
        details.update(input_resolution=work.resolution, warnings=warnings, segmentation=seg_data,
                       color=color_data, normalization=norm_data, angular_samples=self.n_t,
                       selection_limits=selection_limits, overlay_links=overlay_links,
                       quality_steps=quality_steps,
                       methods=self._selected_methods(work, t, seg_data, norm_data, quality_steps))
        if self.mode != "production":
            details["diagnostics"] = {"precheck": pre.model_dump(),
                                      "quality_gate_model": self.qmodel.d.get("model") if self.qmodel else None}
        if self.save_intermediates and overlay_dir is not None and seg is not None and seg.ok:
            t0 = time.perf_counter()
            details["diagnostics"]["intermediate_images"] = self._intermediate_images(obs, seg, norm, overlay_dir)
            t["diagnostic_images"] = elapsed(t0)
        if self.experiments is not None:
            work.cache.pinned.update(work.cache)
            details["comparisons"], details["alternative_timings"] = self.experiments.run(work, obs, seg)
        obs.timings_ms = {k: round(v, 3) for k, v in t.items()}
        details["total_ms"] = round(elapsed(start), 3)
        return obs

    def _intermediate_images(self, obs, seg, norm, directory):
        images = (seg.iris_mask, seg.pupil_mask, norm.image if norm is not None else None,
                  norm.valid if norm is not None else None)
        paths = {}
        for name, pixels in zip(EXTRA_IMAGES, images):
            if pixels is None:
                continue
            output = f"{obs.image_id}_{name}.png"
            write_png(directory / output, pixels if name == "normalized" else (pixels > 0).astype(np.uint8) * 255)
            paths[name] = output
        return paths

    def _overlay(self, obs, image, seg, norm, masks, directory):
        overlay = self.zones.draw(image, seg.pupil, seg.iris, mirror=self.mirror_left and obs.eye_side == "left")
        filename = f"{obs.image_id}_overlay.png"
        colors = {"dark_pigmentation": (0, 0, 255), "white_marking": (255, 255, 255),
                  "lacuna": (255, 0, 255), "contraction_furrow": (255, 128, 0)}
        links = {}
        footer = 0
        for marking in obs.markings:
            region = marking.region_id
            if region is None:
                continue
            kind = marking.marking_type
            label = candidate_id(obs.eye_side, region)
            color = colors.get(kind, (0, 255, 0))
            if region in masks:
                candidate = masks[region]
                mask = polar_mask_to_image(candidate.mask, norm, image.shape)
                contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(overlay, contours, -1, color, 1)
                row, col = candidate.centroid
                anchor = (round(float(norm.map_x[int(row), int(col)])), round(float(norm.map_y[int(row), int(col)])))
            else:
                footer += 1
                anchor = (4, 14 * footer)
                if kind == "collarette":
                    rho = np.asarray(marking.attributes["rho_curve"])
                    cols = np.arange(self.n_t)
                    rows = np.clip(np.rint(rho * self.n_r - 0.5).astype(int), 0, self.n_r - 1)
                    points = np.rint(np.column_stack((norm.map_x[rows, cols], norm.map_y[rows, cols]))).astype(np.int32)
                    cv2.polylines(overlay, [points], True, color, 1, cv2.LINE_AA)
            # Every outlined region is labeled, including detailed candidates beyond an explicit summary limit.
            y = min(max(anchor[1], 11), image.shape[0] - 1)
            width = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.32, 1)[0][0]
            x = max(0, min(anchor[0], image.shape[1] - width - 1))
            cv2.putText(overlay, label, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (0, 0, 0), 2, cv2.LINE_AA)
            cv2.putText(overlay, label, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.32, color, 1, cv2.LINE_AA)
            links[region] = {"file": filename, "label": label, "anchor_xy": list(anchor), "label_xy": [x, y]}
        write_png(directory / filename, overlay)
        return links

    def analyze(self, images: dict[str, np.ndarray], scan_id: str | None = None,
                overlay_dir: str | Path | None = None) -> ScanObservation:
        start = time.perf_counter()
        directory = Path(overlay_dir) if overlay_dir else None
        if directory:
            directory.mkdir(parents=True, exist_ok=True)
        eyes = [self.analyze_eye(images[side], side, f"{side}_iris", directory)
                for side in EYE_SIDES if side in images]
        if scan_id:
            sid = scan_id
        else:
            digest = hashlib.sha1()
            for side in sorted(images):
                pixels = memoryview(np.ascontiguousarray(images[side])).cast("B")
                digest.update(pixels[:4096])
            sid = digest.hexdigest()[:12]
        scan = ScanObservation(scan_id=sid, pipeline_version=__version__, zone_map_version=self.zones.version,
                               config=self.cfg, eyes=eyes)
        scan._metadata.update(configuration=self.configuration(), model_loading_ms=round(self.model_loading_ms, 3),
                              pipeline_initialization_ms=self.initialization_ms,
                              warnings=[{"eye_side": None, "code": code, "message": message}
                                        for code, message in self.load_warnings],
                              total_processing_ms=round(elapsed(start), 3))
        return scan
