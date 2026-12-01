"""Opt-in, stage-level comparisons and explicitly configured full pipeline variants."""
from __future__ import annotations

import hashlib
import time
from itertools import product
from pathlib import Path

import yaml

from .color import LearnedColor
from .engine import Pipeline, elapsed, segment_metadata
from .quality import QualityModel, QualityThresholds, assess, precheck, thresholds_dict, unusual_geometry
from .schema_v2 import eye_reliability, marking_result, method_record, project_eye
from .stages import (
    MARKING_TYPES, artifact, canonical, marking_settings, measure_color, measure_marking,
    resolve_artifact, segmentation_details,
)

DEFAULT_EXPERIMENTS = Path(__file__).with_name("experiments.yaml")
STAGES = ("segmentation", "quality", "color", "normalization", *MARKING_TYPES, "end_to_end")


class UnavailableInput(Exception):
    """A required upstream measurement is unavailable for this photo."""


def expand(entries):
    for i, entry in enumerate(entries, 1):
        stage, algorithm = entry["stage"], entry["name"]
        if stage not in STAGES:
            raise ValueError(f"unknown experiment stage: {stage}")
        grid = entry.get("grid", {})
        if any(not isinstance(values, list) or not values for values in grid.values()):
            raise ValueError(f"experiment {i} grid axes must be nonempty lists")
        for j, values in enumerate(product(*grid.values()), 1):
            params = entry.get("params", {}) | dict(zip(grid, values))
            yield f"case_{i:02}_{j:02}", stage, algorithm, params


def merge_config(default, overrides):
    merged = dict(default)
    for key, value in overrides.items():
        prior = merged.get(key)
        if key == "segmentation" and value.get("name", prior["name"]) != prior["name"]:
            merged[key] = value
            continue
        merged[key] = merge_config(prior, value) if isinstance(prior, dict) and isinstance(value, dict) else value
    return merged


class Experiments:
    def __init__(self, pipeline, config, stages):
        execution = pipeline.cfg.get("execution", {})
        config = config if config is not None else execution.get("experiments", DEFAULT_EXPERIMENTS)
        self.source = None
        if not isinstance(config, dict):
            path = resolve_artifact(config)
            config = yaml.safe_load(path.read_text(encoding="utf-8"))
            self.source = artifact(path)
        self.pipe = pipeline
        stages = stages if stages is not None else execution.get("stages", [])
        if set(stages) - set(STAGES):
            raise ValueError(f"unknown comparison stage(s): {', '.join(sorted(set(stages) - set(STAGES)))}")
        self.cases = [case for case in expand(config.get("experiments", config.get(pipeline.mode, [])))
                      if not stages or case[1] in stages]
        selection = [{"id": id_, "stage": stage, "algorithm": name, "parameters": params}
                     for id_, stage, name, params in self.cases]
        self.metadata = {"source": self.source, "stages": list(stages),
                         "configuration_id": hashlib.sha256(canonical(selection).encode()).hexdigest(),
                         "cases": selection}
        self.variants = {}

    def configuration(self):
        return self.metadata

    def run(self, work, observation, seg):
        groups, timings = {}, {}
        reliability = eye_reliability(observation)
        for id_, stage, name, params in self.cases:
            start = time.perf_counter()
            record = method_record(name, params, resolution=work.resolution, dependencies={})
            try:
                self.evaluate(id_, stage, name, params, work, observation, seg, reliability, record)
                if record["status"] == "not_evaluated":
                    record["status"] = "evaluated"
            except UnavailableInput as exc:
                record.update(status="not_evaluated", error=str(exc))
            except Exception as exc:
                record.update(status="error", error=f"{type(exc).__name__}: {exc}")
            if record["status"] != "not_evaluated":
                record["runtime_ms"] = round(elapsed(start), 3)
            groups.setdefault(stage, {})[id_] = record
            timings[f"{stage}/{id_}"] = record["runtime_ms"]
        return groups, timings

    def evaluate(self, id_, stage, name, params, work, obs, seg, reliability, record):
        pipe = self.pipe
        if stage == "segmentation":
            spec = {"name": name, "params": params}
            record["parameters"], record["preprocessing"], record["model"] = segment_metadata(spec, None)
            segmenter = pipe.resources.segmenter(spec)
            record["parameters"], record["preprocessing"], record["model"] = segment_metadata(spec, segmenter)
            result = work.segment(spec, segmenter)
            metrics = work.iris_metrics(result)
            record["output"] = segmentation_details(result, metrics, unusual_geometry(metrics, pipe.qt))
            if not result.ok:
                record.update(status="failed", error=result.extra.get("error", "Iris or pupil boundary not found."))
            return
        if stage == "end_to_end":
            if id_ not in self.variants:
                self.variants[id_] = Pipeline(merge_config(pipe.cfg, params), mode="production", resources=pipe.resources)
            variant = self.variants[id_]
            eye = variant.analyze_eye(work.image, work.side, obs.image_id, work=work)
            summary, detail = project_eye(eye, scope=id_)
            record["output"] = {"selected_results": summary, "detailed_analysis": detail,
                                "stages_ms": eye.timings_ms, "warnings": variant.load_warnings + eye._details["warnings"]}
            record["model"] = variant.seg_artifact
            record["parameters"] = variant.configuration()["effective"]
            record["preprocessing"] = variant.seg_preprocess
            counts = [result["candidate_count"] for result in summary["markings"].values()]
            record["candidate_count"] = sum(c or 0 for c in counts) if any(c is not None for c in counts) else None
            if detail["segmentation"]["status"] == "failed":
                record.update(status="failed", error="Variant segmentation failed.")
            return
        record["dependencies"] = {"segmentation": "selected"}
        if stage == "quality":
            self.quality(name, params, work, seg, record)
            return
        if stage == "color":
            self.color(name, params, work, obs, seg, reliability, record)
            return
        normalization = pipe.norm_params | (params if stage == "normalization" else params.get("normalization", {}))
        if stage != "normalization":
            record["dependencies"]["normalization"] = normalization
            record["preprocessing"] = {"space": "CIELAB"}
            record["input_resolution"] = [normalization["n_t"], normalization["n_r"]]
            settings = marking_settings(stage, pipe.mk[stage] | {k: v for k, v in params.items() if k != "normalization"}
                                        | {"method": name})
            record["parameters"] = settings
            if not obs.quality.fine_markings_assessable:
                raise UnavailableInput("Fine markings are unassessable for the selected input.")
        elif name != "rubber_sheet":
            raise ValueError(f"unknown normalization method: {name}")
        if seg is None or not seg.ok:
            raise UnavailableInput("Selected segmentation is unavailable.")
        norm = work.normalize(seg, normalization)
        if stage == "normalization":
            record["parameters"] = normalization
            record["output"] = {"resolution": [normalization["n_t"], normalization["n_r"]],
                                "valid_fraction": float(norm.valid.mean())}
            return
        marks, _, _ = measure_marking(norm, pipe.zones, stage, settings, cache=work.cache)
        output = marking_result(work.side, marks, normalization["n_t"], scope=id_, reliability=reliability)
        record.update(output=output, candidate_count=output["candidate_count"])

    def quality(self, name, params, work, seg, record):
        thresholds = {}
        if name == "calibrated_rules":
            import json
            path = resolve_artifact(params.get("thresholds_path", "results/quality/calibrated_thresholds.json"))
            record["model"] = artifact(path)
            thresholds = json.loads(path.read_text(encoding="utf-8"))
        elif name not in ("rules", "logistic"):
            raise ValueError(f"unknown quality method: {name}")
        settings = QualityThresholds(**(thresholds | params.get("thresholds", {})))
        model = None
        if name == "logistic":
            path = params.get("model_path", "models/quality_model.json")
            record["model"] = artifact(resolve_artifact(path))
            model = self.pipe.resources.model(QualityModel, path)
        record["parameters"] = {"thresholds": thresholds_dict(settings), "risk_threshold": model.thr if model else None}
        record["preprocessing"] = {"global_working_max_side_px": 320, "local_iris_radius_cap_px": 100}
        pre = precheck(work.image, settings, metrics=work.metrics)
        if pre.status == "retake":
            record["dependencies"] = {}
            record["output"] = {**pre.model_dump(), "evaluated_steps": ["precheck_rules"]}
        elif seg is None:
            raise UnavailableInput("Selected segmentation was not evaluated.")
        else:
            result = assess(work.image, seg, settings, model, pre=pre, local_metrics=work.iris_metrics(seg))
            steps = ["precheck_rules", "rules"]
            if "quality_risk" in result.metrics:
                steps.append("logistic")
            record["output"] = {**result.model_dump(), "evaluated_steps": steps}

    def color(self, name, params, work, obs, seg, reliability, record):
        trim = params.get("trim", self.pipe.color_trim)
        margin = params.get("uncertain_margin", self.pipe.color_margin)
        record["parameters"] = {"trim": trim, "uncertain_margin": margin}
        record["preprocessing"] = {"space": "CIELAB", "specular_mask": True}
        model = None
        if name != "thresholds":
            if name not in ("logistic", "knn"):
                raise ValueError(f"unknown color method: {name}")
            path = params.get("model_path", f"models/{'color' if name == 'logistic' else 'color_knn'}_model.json")
            record["model"] = artifact(resolve_artifact(path))
            model = self.pipe.resources.model(LearnedColor, path)
            if model.p["model"] != name:
                raise ValueError(f"artifact model is {model.p['model']}, expected {name}")
        if seg is None or not seg.ok or not obs.quality.color_assessable:
            raise UnavailableInput("Color is unassessable for the selected input.")
        _, output = measure_color(work.lab(seg, trim), model, margin)
        record["output"] = {**output, "reliability": reliability}
