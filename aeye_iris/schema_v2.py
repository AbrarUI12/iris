"""Schema V2 projection. Internal observations and the legacy CLI format stay separate."""
from __future__ import annotations

import json
import math
import time
from typing import Literal

import numpy as np
from pydantic import BaseModel

from .stages import EYE_SIDES, MARKING_TYPES
from .types import EyeObservation, MarkingOut, ScanObservation, Status

MarkingStatus = Literal["present_candidate", "not_detected_in_assessable_image", "unassessable", "not_evaluated"]
Mode = Literal["production", "debug", "research"]


class CandidateLink(BaseModel):
    id: str
    sector: int | None
    ring: Literal["inner", "middle", "outer"] | None
    review_status: str


class MarkingSummary(BaseModel):
    status: MarkingStatus
    candidate_count: int | None
    candidates: list[CandidateLink]


class CollaretteSummary(MarkingSummary):
    radius_fraction: float | None = None


class FibreSummary(MarkingSummary):
    label: str | None = None


class MarkingSummaries(BaseModel):
    dark_pigmentation: MarkingSummary
    white_marking: MarkingSummary
    lacuna: MarkingSummary
    contraction_furrow: MarkingSummary
    collarette: CollaretteSummary
    fibre_type: FibreSummary


class ColorSummary(BaseModel):
    category: Literal["blue", "brown", "green_mixed", "uncertain"]
    confidence: float | None
    review_status: str


class EyeSummary(BaseModel):
    quality: Literal["accepted", "retake", "review"]
    quality_reasons: list[str]
    color_assessable: bool
    fine_markings_assessable: bool
    color: ColorSummary | None
    segmentation_method: str | None
    unusual_geometry: bool
    reliability: Literal["provisional", "unassessable", "assessable"]
    markings: MarkingSummaries
    review_status: str


class SelectedResults(BaseModel):
    status: Literal["accepted", "retake", "needs_review", "not_evaluated"]
    left_eye: EyeSummary | None
    right_eye: EyeSummary | None


class MethodDetails(BaseModel):
    selected: bool = True
    status: Literal["evaluated", "failed", "error", "not_evaluated"] = "not_evaluated"
    algorithm: str | None = None
    model: dict | None = None
    parameters: dict = {}
    preprocessing: dict = {}
    input_resolution: list[int] | None = None
    dependencies: dict = {}
    runtime_ms: float | None = None
    candidate_count: int | None = None
    output: dict | None = None
    error: str | None = None


class DetailedCandidate(CandidateLink):
    region_id: str
    marking_type: str
    status: Literal["present_candidate"]
    polar_bbox: tuple[int, int, int, int] | None
    score: float | None
    attributes: dict
    method_version: str
    wraps_angular_seam: bool | None
    full_circle: bool | None
    overlay: dict | None
    reliability: str | None


class MarkingResult(BaseModel):
    result_status: MarkingStatus
    candidate_count: int | None
    candidates: list[DetailedCandidate]


class MarkingMethodDetails(MethodDetails):
    output: MarkingResult | None = None


class MarkingDetails(BaseModel):
    status: MarkingStatus
    selected_method: str | None
    selected_candidate_ids: list[str]
    methods: dict[str, MarkingMethodDetails]


class DetailedMarkings(BaseModel):
    dark_pigmentation: MarkingDetails
    white_marking: MarkingDetails
    lacuna: MarkingDetails
    contraction_furrow: MarkingDetails
    collarette: MarkingDetails
    fibre_type: MarkingDetails


class DetailedEye(BaseModel):
    image_id: str
    eye_side: Literal["left", "right"]
    input_resolution: list[int] | None
    quality: dict
    segmentation: dict
    normalization: dict
    color: dict
    markings: DetailedMarkings
    diagnostics: dict
    end_to_end: dict[str, MethodDetails]


class DetailedAnalysis(BaseModel):
    left_eye: DetailedEye | None
    right_eye: DetailedEye | None


class AnalysisWarning(BaseModel):
    eye_side: Literal["left", "right"] | None
    code: str
    message: str


class ObservationV2(BaseModel):
    scan_id: str
    schema_version: Literal["2.0"]
    pipeline_version: str
    zone_map_version: str
    selected_results: SelectedResults
    detailed_analysis: DetailedAnalysis
    configuration: dict
    performance: dict
    warnings: list[AnalysisWarning]
    disclaimer: str


def safe_value(value):
    """Project unavailable or non-finite measurements to JSON null."""
    if isinstance(value, dict):
        return {str(k): safe_value(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [safe_value(v) for v in value]
    if isinstance(value, np.ndarray):
        return safe_value(value.tolist())
    if isinstance(value, np.generic):
        return safe_value(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def candidate_id(side: str, region: str, scope: str | None = None) -> str:
    return f"{side}_{scope}_{region}" if scope else f"{side}_{region}"


def candidate_record(eye_side: str, marking: MarkingOut, n_t: int, *,
                     scope: str | None = None, overlay: dict | None = None,
                     reliability: str | None = None) -> dict:
    row = marking.model_dump(mode="python")
    bbox = marking.polar_bbox
    row.update({
        "id": candidate_id(eye_side, marking.region_id, scope),
        "wraps_angular_seam": bbox[1] > bbox[3] if bbox else None,
        "full_circle": marking.attributes.get("angular_extent") == n_t if bbox else None,
        "overlay": overlay,
        "reliability": reliability,
    })
    return row


def marking_result(eye_side, records, n_t, *, scope=None, overlays=None, reliability=None):
    observed = [record for record in records if record.status == Status.present_candidate and record.region_id]
    candidates = [
        candidate_record(eye_side, marking, n_t, scope=scope,
                         overlay=(overlays or {}).get(marking.region_id), reliability=reliability)
        for marking in observed
    ]
    status = (Status.present_candidate if candidates else records[0].status) if records else "not_evaluated"
    count = len(candidates) if status in (Status.present_candidate, Status.not_detected) else None
    return {"result_status": status, "candidate_count": count, "candidates": candidates}


def method_record(algorithm, parameters, *, resolution, dependencies, preprocessing=None,
                  selected=False, status="not_evaluated", runtime_ms=None, output=None,
                  error=None, model=None, candidate_count=None):
    return {
        "selected": selected, "status": status, "algorithm": algorithm, "model": model,
        "parameters": parameters, "preprocessing": preprocessing or {},
        "input_resolution": resolution, "dependencies": dependencies,
        "runtime_ms": runtime_ms, "candidate_count": candidate_count,
        "output": output, "error": error,
    }


def eye_reliability(eye: EyeObservation) -> str:
    if eye.quality.status == "retake":
        return "unassessable"
    if eye.quality.status == "review" or eye._details.get("segmentation", {}).get("review_required"):
        return "provisional"
    return "assessable"


def project_eye(eye: EyeObservation, *, scope: str | None = None) -> tuple[dict, dict]:
    data = eye._details
    methods = data.get("methods", {})
    comparisons = data.get("comparisons", {})
    reliability = eye_reliability(eye)
    present = {}
    groups = {}
    for kind in MARKING_TYPES:
        records = [marking for marking in eye.markings if marking.marking_type == kind]
        all_results = marking_result(eye.eye_side, records, data.get("angular_samples", 0), scope=scope,
                                     overlays=data.get("overlay_links"), reliability=reliability)
        candidates = all_results["candidates"]
        status = all_results["result_status"]
        selected = candidates[:data.get("selection_limits", {}).get(kind)]
        first = selected[0]["attributes"] if selected else {}
        summary = {
            "status": status, "candidate_count": len(selected) if candidates else all_results["candidate_count"],
            "candidates": [{k: row[k] for k in ("id", "sector", "ring", "review_status")} for row in selected],
        }
        if kind == "collarette":
            summary["radius_fraction"] = first.get("radius_frac_median")
        if kind == "fibre_type":
            summary["label"] = first.get("label")
        present[kind] = summary
        chosen = methods.get(kind, {})
        groups[kind] = {
            "status": status, "selected_method": chosen.get("method_version"),
            "selected_candidate_ids": [row["id"] for row in selected],
            "methods": {"selected": {**chosen.get("record", {}), "output": all_results,
                                     "candidate_count": all_results["candidate_count"]},
                        **comparisons.get(kind, {})},
        }

    segmentation = data.get("segmentation")
    if segmentation is None:
        segmentation = ({"status": "evaluated", **eye.segmentation.model_dump()}
                        if eye.segmentation else {"status": "not_evaluated"})
    color = data.get("color")
    if color is None:
        color = {"status": "evaluated" if eye.color else "unassessable"}
    if eye.color is not None:
        color = {**color, **eye.color.model_dump()}
    quality = {**eye.quality.model_dump(), "evaluated_steps": data.get("quality_steps", [])}
    def stage(name, output):
        return {**output, "methods": {"selected": methods.get(name, {}), **comparisons.get(name, {})}}

    color_summary = None
    if eye.color:
        color_summary = {k: getattr(eye.color, k) for k in ("category", "confidence", "review_status")}
    review_values = {m.review_status for m in eye.markings if m.region_id}
    if eye.color and eye.color.review_status != "unreviewed":
        review_values.add(eye.color.review_status)
    review_values.discard("candidate_needs_review")
    if any(m.review_status == "candidate_needs_review" for m in eye.markings if m.region_id) and review_values:
        review_status = "partially_reviewed"
    else:
        review_status = next(iter(review_values)) if len(review_values) == 1 else (
            "mixed" if review_values else "unreviewed"
        )
    summary = {
        "quality": eye.quality.status, "quality_reasons": eye.quality.reasons,
        "color_assessable": eye.quality.color_assessable and eye.color is not None,
        "fine_markings_assessable": eye.quality.fine_markings_assessable,
        "color": color_summary, "segmentation_method": segmentation.get("method_version"),
        "unusual_geometry": segmentation.get("unusual_geometry", False),
        "reliability": reliability, "markings": present, "review_status": review_status,
    }
    detail = {
        "image_id": eye.image_id, "eye_side": eye.eye_side, "input_resolution": data.get("input_resolution"),
        "quality": stage("quality", quality), "segmentation": stage("segmentation", segmentation),
        "normalization": stage("normalization", data.get("normalization", {"status": "not_evaluated"})),
        "color": stage("color", {**color, "reliability": reliability}),
        "markings": groups, "diagnostics": data.get("diagnostics", {}),
        "end_to_end": comparisons.get("end_to_end", {}),
    }
    return summary, detail


def build_document(scan: ScanObservation) -> ObservationV2:
    metadata = scan._metadata
    eyes = {eye.eye_side: eye for eye in scan.eyes}
    selected, detailed = {}, {}
    warnings = list(metadata.get("warnings", []))
    per_eye = {}
    for side in EYE_SIDES:
        eye = eyes.get(side)
        name = f"{side}_eye"
        if eye is None:
            selected[name] = detailed[name] = None
            continue
        selected[name], detailed[name] = project_eye(eye)
        data = eye._details
        for code, message in data.get("warnings", []):
            warnings.append({"eye_side": side, "code": code, "message": message})
        per_eye[name] = {"total_ms": data.get("total_ms"), "stages_ms": eye.timings_ms,
                         "alternatives_ms": data.get("alternative_timings", {})}
    statuses = {entry["quality"] for entry in selected.values() if entry is not None}
    if "retake" in statuses:
        status = "retake"
    elif "review" in statuses or any(entry and entry["reliability"] == "provisional" for entry in selected.values()):
        status = "needs_review"
    else:
        status = "accepted" if statuses else "not_evaluated"
    return ObservationV2(**safe_value({
        "scan_id": scan.scan_id, "schema_version": "2.0", "pipeline_version": scan.pipeline_version,
        "zone_map_version": scan.zone_map_version, "selected_results": {"status": status, **selected},
        "detailed_analysis": detailed,
        "configuration": {"execution_mode": "production", "requested": scan.config, **metadata.get("configuration", {})},
        "performance": {"total_processing_ms": metadata.get("total_processing_ms"), "per_eye": per_eye,
                        "model_loading_ms": metadata.get("model_loading_ms"),
                        "pipeline_initialization_ms": metadata.get("pipeline_initialization_ms"),
                        "peak_process_memory_bytes": None, "json_serialization_ms": None,
                        "output_file_size_bytes": {}},
        "warnings": warnings, "disclaimer": scan.disclaimer,
    }))


def serialize(scan: ScanObservation, schema_version: str = "2", *, image_sizes: dict | None = None) -> bytes:
    if schema_version == "1":
        legacy = scan.model_dump()
        for eye in legacy["eyes"]:
            for marking in eye["markings"]:
                marking["attributes"].pop("rho_curve", None)
                if marking["polar_bbox"] and marking["polar_bbox"][1] > marking["polar_bbox"][3]:
                    marking["polar_bbox"][1] = 0
                    marking["polar_bbox"][3] = scan.config.get("normalization", {}).get("n_t", 512) - 1
        return json.dumps(safe_value(legacy), indent=1, ensure_ascii=False, allow_nan=False).encode("utf-8")
    if schema_version != "2":
        raise ValueError(f"unsupported schema version: {schema_version}")
    output = build_document(scan).model_dump(mode="json")
    performance = output["performance"]
    sizes = performance["output_file_size_bytes"] = {**(image_sizes or {}), "observation.json": 0}
    def encode():
        return json.dumps(output, indent=2, ensure_ascii=False, allow_nan=False).encode("utf-8")
    start = time.perf_counter()
    payload = encode()
    performance["json_serialization_ms"] = round((time.perf_counter() - start) * 1000, 3)
    sizes["observation.json"] = len(payload)
    payload = encode()
    while sizes["observation.json"] != len(payload):
        sizes["observation.json"] = len(payload)
        payload = encode()
    return payload
