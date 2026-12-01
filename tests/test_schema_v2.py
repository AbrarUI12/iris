import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from aeye_iris.experiments import Experiments, expand
from aeye_iris.geometry import Ellipse
from aeye_iris.markings.common import components, shape_attrs
from aeye_iris.markings.detectors import furrows
from aeye_iris.pipeline import Pipeline, main, write_scan
from aeye_iris.schema_v2 import ObservationV2, serialize
from aeye_iris.stages import MARKING_TYPES, write_png
from aeye_iris.types import NormalizedIris, SegResult
from aeye_iris.zones import ZoneMap
from synth.eye import render_eye


TOP_LEVEL = [
    "scan_id", "schema_version", "pipeline_version", "zone_map_version", "selected_results",
    "detailed_analysis", "configuration", "performance", "warnings", "disclaimer",
]


@pytest.fixture(scope="module")
def photos():
    return {side: render_eye(h=420, w=560, seed=seed, color=color)[0]
            for side, seed, color in (("left", 4, "brown"), ("right", 7, "blue"))}


def test_v2_selected_results_match_details_and_overlays(photos, tmp_path):
    write_scan(Pipeline(), photos, tmp_path)
    path = tmp_path / "observation.json"
    payload = path.read_bytes()
    data = json.loads(payload)
    assert list(data) == TOP_LEVEL
    assert data["schema_version"] == "2.0"
    assert data["configuration"]["execution_mode"] == "production"
    assert data["configuration"]["effective"]["segmentation"]["artifact"]["sha256"]
    assert data["performance"]["output_file_size_bytes"]["observation.json"] == len(payload)
    assert data["performance"]["peak_process_memory_bytes"] is None
    ids = set()
    statuses = set()
    for side in ("left", "right"):
        summary = data["selected_results"][f"{side}_eye"]
        detail = data["detailed_analysis"][f"{side}_eye"]
        assert detail["eye_side"] == side
        assert summary["quality"] == detail["quality"]["status"] == "accepted"
        assert summary["color"]["category"] == detail["color"]["category"]
        assert summary["color"]["confidence"] == detail["color"]["confidence"]
        assert sum(detail["color"]["class_probabilities"].values()) == pytest.approx(1.0)
        assert summary["segmentation_method"] == detail["segmentation"]["method_version"]
        assert set(summary["markings"]) == set(detail["markings"]) == set(MARKING_TYPES)
        assert set(detail["quality"]["metrics"]) >= {
            "focus_lap_global", "tenengrad_iris", "clip_high", "blockiness", "pupil_ratio",
            "iris_radius_px", "visible_frac", "concentricity", "quality_risk",
        }
        for kind, marking in summary["markings"].items():
            group = detail["markings"][kind]
            candidates = group["methods"]["selected"]["output"]["candidates"]
            assert marking["status"] == group["status"]
            statuses.add(marking["status"])
            assert marking["candidate_count"] == len(marking["candidates"]) == len(candidates)
            assert group["selected_candidate_ids"] == [c["id"] for c in candidates]
            for summary_candidate, candidate in zip(marking["candidates"], candidates):
                id_ = candidate["id"]
                assert summary_candidate == {k: candidate[k] for k in summary_candidate}
                assert id_.startswith(side + "_") and id_ not in ids
                ids.add(id_)
                assert candidate["overlay"]["label"] == id_
                assert candidate["review_status"] == "candidate_needs_review"
                overlay = tmp_path / candidate["overlay"]["file"]
                assert cv2.imread(str(overlay)) is not None
        curve = detail["markings"]["collarette"]["methods"]["selected"]["output"]["candidates"][0]
        assert len(curve["attributes"]["rho_curve"]) == 512
    assert statuses == {"not_detected_in_assessable_image", "present_candidate"}


def test_single_eye_retake_legacy_and_finite_json():
    scan = Pipeline().analyze({"right": np.zeros((25, 30, 3), np.uint8)})
    scan.eyes[0].quality.metrics.update(unavailable=float("nan"), overflow=float("inf"))
    data = json.loads(serialize(scan), parse_constant=lambda value: pytest.fail(value))
    assert data["selected_results"]["left_eye"] is None
    assert data["detailed_analysis"]["left_eye"] is None
    right = data["selected_results"]["right_eye"]
    assert data["selected_results"]["status"] == right["quality"] == "retake"
    assert not right["color_assessable"] and not right["fine_markings_assessable"]
    assert right["segmentation_method"] is None
    assert all(m["status"] == "unassessable" and m["candidate_count"] is None for m in right["markings"].values())
    technical = data["detailed_analysis"]["right_eye"]
    assert technical["segmentation"]["status"] == "not_evaluated"
    assert technical["quality"]["metrics"]["unavailable"] is None
    assert technical["quality"]["metrics"]["overflow"] is None
    legacy = json.loads(serialize(scan, "1"), parse_constant=lambda value: pytest.fail(value))
    assert list(legacy) == ["scan_id", "pipeline_version", "zone_map_version", "config", "eyes", "disclaimer"]
    assert [eye["eye_side"] for eye in legacy["eyes"]] == ["right"]
    assert isinstance(legacy["eyes"][0]["markings"], list)


def test_reviewed_candidates_keep_their_individual_decisions(photos):
    scan = Pipeline().analyze({"left": photos["left"]})
    candidates = [m for m in scan.eyes[0].markings if m.region_id]
    candidates[0].review_status = "confirmed"
    candidates[1].review_status = "rejected"
    scan.eyes[0].color.review_status = "corrected"
    result = json.loads(serialize(scan))
    summary = result["selected_results"]["left_eye"]
    decisions = {c["review_status"] for group in summary["markings"].values() for c in group["candidates"]}
    assert {"confirmed", "rejected"} <= decisions
    assert summary["review_status"] in ("mixed", "partially_reviewed")
    assert summary["color"]["review_status"] == "corrected"
    assert result["detailed_analysis"]["left_eye"]["color"]["review_status"] == "corrected"


def test_geometry_review_and_failed_segmentation(photos):
    image = photos["left"]
    pipeline = Pipeline()
    original = pipeline.seg
    def unusual(image):
        seg = original(image)
        iris = seg.iris
        seg.pupil = Ellipse.circle(iris.cx + 0.35 * iris.r, iris.cy, 0.25 * iris.r)
        return seg
    pipeline.seg = unusual
    geometry = json.loads(serialize(pipeline.analyze({"left": image})))
    selected = geometry["selected_results"]["left_eye"]
    assert selected["quality"] == "review"
    assert selected["unusual_geometry"] is True
    assert selected["reliability"] == "provisional"
    assert geometry["selected_results"]["status"] == "needs_review"
    assert any(warning["code"] == "unusual_geometry" for warning in geometry["warnings"])
    assert geometry["detailed_analysis"]["left_eye"]["color"]["reliability"] == "provisional"

    pipeline.seg = lambda _: SegResult(None, None, method="test_failed", extra={"error": "detail"})
    failed = json.loads(serialize(pipeline.analyze({"left": image})))
    seg = failed["detailed_analysis"]["left_eye"]["segmentation"]
    assert seg["status"] == "failed" and seg["diagnostics"]["error"] == "detail"
    assert seg["pupil"] is None and seg["iris"] is None
    assert failed["selected_results"]["left_eye"]["quality"] == "retake"
    assert any(warning["code"] == "segmentation_failed" for warning in failed["warnings"])


def test_production_does_not_run_comparisons(photos, monkeypatch):
    def unexpected(*args):
        pytest.fail("production constructed an experiment runner")
    monkeypatch.setattr(Experiments, "__init__", unexpected)
    pipe = Pipeline(mode="production", experiments_config=Path("nonexistent.yaml"))
    result = json.loads(serialize(pipe.analyze({"left": photos["left"]})))
    assert set(result["detailed_analysis"]["left_eye"]["color"]["methods"]) == {"selected"}
    assert result["configuration"]["experiments"] is None


def test_debug_is_filtered_and_keeps_selected_output(photos, tmp_path):
    entries = {"experiments": [
        {"stage": "color", "name": "thresholds", "grid": {"uncertain_margin": [0.0, 0.15]}},
        {"stage": "segmentation", "name": "onnx", "params": {"model": "missing.onnx"}},
    ]}
    pipe = Pipeline(mode="debug", experiments_config=entries, stages=["color"], save_intermediates=True)
    out = tmp_path / "debug"
    write_scan(pipe, {"right": photos["right"]}, out)
    result = json.loads((out / "observation.json").read_bytes())
    details = result["detailed_analysis"]["right_eye"]
    methods = details["color"]["methods"]
    assert set(methods) == {"selected", "case_01_01", "case_01_02"}
    assert set(details["segmentation"]["methods"]) == {"selected"}
    assert all(methods[key]["status"] == "evaluated" and methods[key]["runtime_ms"] >= 0
               for key in ("case_01_01", "case_01_02"))
    baseline = Pipeline().analyze({"right": photos["right"]}).eyes[0].color
    assert details["color"]["category"] == baseline.category
    assert details["color"]["confidence"] == baseline.confidence
    assert all((out / file).is_file() for file in details["diagnostics"]["intermediate_images"].values())


def test_research_grid_records_success_errors_and_experimental_ids(photos):
    entries = [
        {"stage": "segmentation", "name": "onnx", "params": {"model": "missing.onnx"}},
        {"stage": "segmentation", "name": "daugman", "params": {"channel": "red", "clahe": True}},
        {"stage": "fibre_type", "name": "gabor", "grid": {"threshold": [0.1, 0.2]}},
        {"stage": "end_to_end", "name": "variant", "params": {
            "color": {"model_path": None}, "segmentation": {"name": "daugman", "params": {"clahe": True}},
        }},
    ]
    pipe = Pipeline(mode="research", experiments_config={"experiments": entries})
    result = json.loads(serialize(pipe.analyze({"left": photos["left"]})))
    detail = result["detailed_analysis"]["left_eye"]
    assert len(result["configuration"]["experiments"]["cases"]) == len(list(expand(entries))) == 5
    missing = detail["segmentation"]["methods"]["case_01_01"]
    assert missing["status"] == "error" and missing["model"]["sha256"] is None
    assert detail["segmentation"]["methods"]["case_02_01"]["status"] == "evaluated"
    for key in ("case_03_01", "case_03_02"):
        row = detail["markings"]["fibre_type"]["methods"][key]
        assert not row["selected"] and row["status"] == "evaluated"
        assert row["output"]["candidates"][0]["id"] == f"left_{key}_fibre"
        assert row["dependencies"]["normalization"]["n_t"] == 512
    variant = detail["end_to_end"]["case_04_01"]
    assert variant["status"] == "evaluated" and not variant["selected"]
    assert variant["output"]["detailed_analysis"]["color"]["method_version"] == "color_thresholds_v1"
    assert detail["color"]["method_version"].startswith("color_logistic")
    assert set(result["performance"]["per_eye"]["left_eye"]["alternatives_ms"]) == {
        "segmentation/case_01_01", "segmentation/case_02_01", "fibre_type/case_03_01",
        "fibre_type/case_03_02", "end_to_end/case_04_01",
    }
    rejected_input = json.loads(serialize(pipe.analyze({"left": np.zeros((40, 40, 3), np.uint8)})))
    alternative = rejected_input["detailed_analysis"]["left_eye"]["markings"]["fibre_type"]["methods"]["case_03_01"]
    assert alternative["status"] == "not_evaluated"
    assert alternative["runtime_ms"] is None and alternative["output"] is None


def test_auto_missing_model_has_explicit_fallback(photos):
    pipe = Pipeline({"segmentation": {"name": "auto", "params": {"model": "absent.onnx"}}})
    scan = json.loads(serialize(pipe.analyze({"right": photos["right"]})))
    seg = scan["detailed_analysis"]["right_eye"]["segmentation"]
    assert seg["routing"] == "learned_unavailable_classical_fallback"
    assert any(warning["code"] == "segmentation_model" for warning in scan["warnings"])


@pytest.mark.parametrize("missing", [True, False])
def test_cli_reports_missing_or_unreadable_photo(monkeypatch, tmp_path, missing):
    path = tmp_path / "unreadable.jpg"
    if not missing:
        path.write_bytes(b"this is not a JPEG")
    monkeypatch.setattr("sys.argv", ["pipeline", "--left", str(path)])
    with pytest.raises(SystemExit, match="cannot read"):
        main()


def test_cli_keeps_other_batch_results_if_one_pair_is_incomplete(monkeypatch, photos, tmp_path):
    source, out = tmp_path / "photos", tmp_path / "results"
    for name in ("first", "bad", "last"):
        path = source / name
        path.mkdir(parents=True)
        write_png(path / "left.png", photos["left"])
        if name != "bad":
            write_png(path / "right.png", photos["right"])
    monkeypatch.setattr("sys.argv", ["pipeline", "--pairs", str(source), "--out", str(out)])
    with pytest.raises(SystemExit) as caught:
        main()
    assert caught.value.code == 1
    assert {item.name for item in out.iterdir()} == {"first", "last"}
    assert all(json.loads((folder / "observation.json").read_bytes())["schema_version"] == "2.0"
               for folder in out.iterdir())


def test_polar_seam_joins_diagonal_without_padding_duplicates():
    mask = np.zeros((8, 64), bool)
    mask[4, 61:] = True
    mask[5, :3] = True
    score = np.ones_like(mask, np.float32)
    candidates = components(mask, np.ones_like(mask), 1, 6, "contraction_furrow", score, shape_attrs)
    assert len(candidates) == 1
    candidate = candidates[0]
    assert candidate.bbox == [4, 61, 5, 2]
    assert candidate.attrs["angular_extent"] == 6
    assert candidate.attrs["radial_extent"] == 2
    assert candidate.attrs["area_px"] == 6
    assert ZoneMap().zone_of_polar(*candidate.centroid, *mask.shape)[0] == 12
    assert not components(mask, np.ones_like(mask), 1, 5, "contraction_furrow", score, shape_attrs)


@pytest.mark.parametrize("full_circle", [False, True])
def test_furrow_arc_degrees_and_full_circle(full_circle):
    image = np.full((64, 512, 3), 140, np.uint8)
    columns = np.arange(512) if full_circle else np.r_[0:40, 472:512]
    image[47:50, columns] = 70
    valid = np.ones(image.shape[:2], bool)
    coordinates = np.zeros(image.shape[:2], np.float32)
    norm = NormalizedIris(image, valid, coordinates, coordinates)
    candidates = furrows(norm, k=3.0)
    candidate = max(candidates, key=lambda c: c.attrs["angular_extent"])
    start, end, extent = candidate.angular_bounds
    assert candidate.attrs["arc_deg"] == round(extent / 512 * 360, 1)
    assert (extent == 512 and start == 0 and end == 511) if full_circle else (80 <= extent < 170 and start > end)
    assert len(candidates) == 1


def test_checked_in_json_schema_matches_serializer():
    schema = Path(__file__).resolve().parents[1] / "docs" / "observation-v2.schema.json"
    assert json.loads(schema.read_bytes()) == ObservationV2.model_json_schema()


@pytest.mark.parametrize("mode", ["production", "debug", "research"])
def test_checked_in_examples_match_schema_and_recorded_size(mode):
    example = Path(__file__).resolve().parents[1] / "docs" / "examples" / f"{mode}.json"
    payload = example.read_bytes()
    result = ObservationV2.model_validate_json(payload)
    assert result.configuration["execution_mode"] == mode
    assert result.performance["output_file_size_bytes"]["observation.json"] == len(payload)
