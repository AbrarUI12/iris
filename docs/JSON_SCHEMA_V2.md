# A-EYE iris JSON schema V2

The CLI writes `observation.json` as UTF-8 JSON. Version 2.0 presents the selected result first, then
the underlying measurements and provenance. All findings describe the photograph. Candidate
measurement and practitioner review are separate. The [machine-readable schema](observation-v2.schema.json)
describes the envelope, individual eye summaries, method records for markings, and candidate records.

## Running a scan

```bash
python -m aeye_iris.pipeline --left left.jpg --right right.jpg --out runs/scan1
python -m aeye_iris.pipeline --pairs runs/photos --out runs/results
python -m aeye_iris.pipeline --left left.jpg --out runs/debug --mode debug --stage color --save-intermediates
python -m aeye_iris.pipeline --left left.jpg --out runs/research --mode research --experiments docs/examples/experiment_grid.yaml
```

Either eye may be supplied in a single scan. Batch folders require exactly one `left` and one
`right` image per pair. Failed pairs report an error and return a nonzero exit code after the
remaining folders finish. See the generated [production example](examples/production.json),
[debug example](examples/debug.json), and [research example](examples/research.json).
These examples use a procedurally rendered eye.

## Envelope and selected results

| Field | Contents |
| --- | --- |
| `scan_id` | Supplied scan ID or the existing deterministic short identifier generated from the input pixels. |
| `schema_version` | The string `"2.0"`. |
| `pipeline_version`, `zone_map_version` | Software version and geometric zone-map version. |
| `selected_results` | Scan status plus `left_eye` and `right_eye`. An omitted eye is `null`. |
| `detailed_analysis` | Technical records grouped by processing stage for each supplied eye. |
| `configuration` | Requested and effective settings, resource provenance, mode and experiment configuration. |
| `performance` | Measured elapsed times and output sizes. |
| `warnings` | List of objects with `eye_side`, `code` and `message`. A null eye side indicates a scan-wide warning. |
| `disclaimer` | Existing statement about the limits of descriptive iris measurements. |

`selected_results.status` is `retake` if an eye needs a retake, `needs_review` if an eye has a
review flag or provisional segmentation, `accepted` after a scan with accepted eyes, or
`not_evaluated` when an internal caller supplies no eyes.

Each supplied eye has `quality` (`accepted`, `retake`, or `review`), `quality_reasons`,
`color_assessable`, `fine_markings_assessable`, and `color` when measured. Color contains
`category` (`blue`, `brown`, `green_mixed`, or `uncertain`), `confidence` and
`review_status`. The eye also has `segmentation_method`, `unusual_geometry`, `reliability`,
`markings`, and `review_status`. Reliability is `assessable`, `provisional` when segmentation
or quality needs review, or `unassessable` after a retake decision. Eye-level review begins
as `unreviewed`. Imported practitioner decisions can yield a shared review status, `mixed`,
or `partially_reviewed`. The CLI never adds practitioner decisions.

`markings` always includes `dark_pigmentation`, `white_marking`, `lacuna`, `contraction_furrow`,
`collarette`, and `fibre_type`. Each group has a `status`, `candidate_count`, and a
`candidates` list of `id`, `sector`, `ring`, and `review_status`. The collarette adds
`radius_fraction`. Fibre type adds the `label` (`radial`, `transverse`, or `mixed`).

| Result status | Meaning |
| --- | --- |
| `present_candidate` | A candidate was measured. Review begins as `candidate_needs_review` and can be `confirmed` or `rejected` by a practitioner. |
| `not_detected_in_assessable_image` | The applicable detector ran with usable inputs and returned zero candidates. |
| `unassessable` | A quality gate or the measurement algorithm found inadequate input. Count is `null`. |
| `not_evaluated` | No marking observation exists. Count is `null`. |

An explicitly configured `max_per_eye` limits only the selected summary. The detailed group and
the overlay still show all candidates returned by the detector. Strict detector filters apply
before this selection.

## Detailed analysis

Each eye has `image_id`, `eye_side`, and `input_resolution`. Resolutions always use
`[width, height]`; geometry uses pixel coordinates unless noted otherwise.

| Object | Fields |
| --- | --- |
| `quality` | `status`, `reasons`, `color_assessable`, `fine_markings_assessable`, `metrics`, `evaluated_steps` (`precheck_rules`, `rules`, and `logistic` as applicable), and `methods`. |
| `segmentation` | `status`, actual `method_version`, `model_name` and `model_version` when a model identifies itself, `pupil`, `iris`, `visible_iris_fraction`, `routing`, `unusual_geometry`, `review_required`, `boundary_confidence`, `diagnostics` and `methods`. A skipped stage has `status` and `methods` only. |
| `normalization` | `status`, output `resolution`, `valid_fraction` and `methods`. Output measurements are present when normalization ran. |
| `color` | `status`, `category`, `confidence`, `lab_median` in CIELAB L*, a*, b* order, `class_probabilities`, `pixel_count`, `method_version`, `review_status`, `reliability` and `methods`. Unavailable outputs contain only fields known for that eye. |
| `markings.<category>` | `status`, `selected_method` version label, `selected_candidate_ids`, and `methods`. |
| `diagnostics` | In debug or research, precheck output and quality-model identity when available. When requested, `intermediate_images` maps `iris_mask`, `pupil_mask`, `normalized`, and `polar_valid` to relative PNG filenames. |
| `end_to_end` | Opt-in variant method records keyed by case ID. Their `output` contains a nested `selected_results` and `detailed_analysis` for that variant, `stages_ms`, and warnings. |

Quality `metrics` include global and iris-local Laplacian variance (`focus_lap_global`,
`focus_lap_iris`) and Tenengrad (`tenengrad_global`, `tenengrad_iris`), brightness
(`mean_l`), clipped-pixel fractions (`clip_high`, `clip_low`), glare fractions
(`glare_global`, `glare_iris`), JPEG `blockiness`, `iris_radius_px`, `visible_frac`,
`pupil_ratio`, `concentricity` (center offset divided by iris radius), `iris_in_frame`,
`seg_ok`, and learned `quality_risk` when evaluated. Stages that did not run have no associated
metrics. A segmentation ellipse has center `cx`, `cy`, semiaxes `a`, `b`, and `theta`
in degrees. `diagnostics` can include `working_resolution`, `model_input_resolution`,
`closeup_frac`, `routing`, `pupil_estimated`, `model_error` and `error`. Available
model and routing fields depend on the segmenter. The current implementations expose no
calibrated boundary confidence. `null` denotes unavailable or non-finite numerical values.

### Method records

The `selected` key identifies the benchmark-selected method. Alternatives use stable keys
`case_<entry>_<grid_index>` for a given YAML list. Each record has `selected`, `status`,
`algorithm`, `model` (resource `path` and `sha256` when available), effective `parameters`,
`preprocessing`, `input_resolution`, `dependencies`, `runtime_ms`, `candidate_count`, `output`
and `error`. Selected quality, segmentation, color, and normalization put their measurement
fields directly in the containing stage. Marking method `output` contains `result_status`,
`candidate_count` and complete `candidates`. Comparison output is stored in the method record.

Execution `status` is `evaluated` when the algorithm ran, `failed` when segmentation found no
valid boundaries, `error` when setup or execution raised an exception, and `not_evaluated` when
an input prerequisite was unavailable. The `error` field can contain a reason for any of the latter
three states. A successfully executed method can yield a result that is unassessable. A method
that did not run has a null runtime. Per-image precision, recall, F1, Dice and IoU are only meaningful
with ground-truth annotations and are not included by this CLI.

### Candidates, polar coordinates, and overlays

Detailed candidates contain the four summary fields and `region_id`, `marking_type`, `status`,
`polar_bbox`, `score`, `attributes`, `method_version`, `wraps_angular_seam`, `full_circle`,
`overlay`, and `reliability`. IDs start with the eye side. Experiment candidate IDs also
contain a case key. `score` is the detector's raw relative score. Color `confidence` and
`class_probabilities` are classifier outputs.

A localized `polar_bbox` is the inclusive `[r0, t0, r1, t1]` on the normalized iris. Angular columns
are circular. If `t0 > t1`, the interval covers the end of the angular grid and continues from zero
through `t1`. A 512-column box with endpoints 508 and 3 therefore covers 8 columns, not 512.
For a genuinely full circle, `t0=0`, `t1=n_t-1`, `full_circle=true` and the sector is null.
Nonlocalized collarette and fibre rows have a null box and no sector or ring.

Localized `attributes` include `area_px` (number of polar pixels), `radial_extent`,
`angular_extent`, and `elongation_radial` (radial extent divided by angular extent). Furrows add
`arc_deg`, computed as `360 * angular_extent / n_t`. Collarette includes `rho_curve` (one
fractional radius per angular column), `radius_frac_median`, `radius_frac_iqr`, `contrast_L`,
`coverage`, and `method`. Fibre includes `radial_index`, `per_sector`, `method`, and `label`.
These are descriptive measurements.

`overlay` identifies the selected PNG by relative `file`, candidate `label`, projected
`anchor_xy`, and label position `label_xy`. The image contains the label and, where applicable,
the candidate contour or collarette curve. Comparisons and in-memory scans without an overlay
directory have null overlay links. Fine-marking candidates from a geometry-review scan remain
provisional.

## Configuration, experiments, and performance

`configuration` contains `execution_mode`, `requested` (loaded YAML), `effective`
(segmentation including parameters, preprocessing and artifact, quality, color, normalization,
markings, zone map and orientation), `configuration_id` (SHA-256 of canonical requested settings),
`experiments`, and `save_intermediates`. Orientation gives the angular zero and per-eye direction.
The default starts at 12 o'clock and increases clockwise in both photos. The `mirror_left`
setting reverses the left eye in both polar geometry and the overlay. Artifact hashes are
recorded where files are accessible.

Production loads no experiment grid and runs the selected pipeline. Debug runs the smaller
`debug` list and adds diagnostics. Research uses the `research` list. An external YAML can
provide either named list or one top-level `experiments` list. Each entry specifies `stage`,
`name`, optional fixed `params`, and optional `grid` mapping parameter names to nonempty
lists. The grid expands only within its entry. `--stage` can be repeated to filter the list.
Instead of CLI overrides, the pipeline YAML's `execution` section accepts `mode`,
`experiments` (YAML file or inline mapping), `stages`, and `save_intermediates`.
The result records the experiment `source`, stage filter, `configuration_id` and expanded
`cases` with an ID, stage, algorithm and parameters.

The bundled grid covers Daugman, Hough, ray-cast/RANSAC, ONNX including INT8, hybrid, auto,
and optional MediaPipe. It includes default and calibrated rules, the logistic quality score,
CIELAB thresholds, logistic color, optional KNN color, two rubber-sheet resolutions, and the
registered marking methods and benchmark thresholds. KNN requires an existing fitted JSON
artifact and may be configured with `params.model_path`. MediaPipe requires the landmark
artifact and the LiteRT or TFLite runtime. Missing optional artifacts appear as individual
errors. Normalization options can be set in a marking comparison's `params.normalization`.
Localized detectors accept `strict` and a `strict_filter` mapping with `score_gain`,
`min_solidity`, and `max_per_eye` for that filter.
Set `stage: end_to_end` explicitly to run a variant with pipeline YAML section overrides
under `params`. No full cross-stage grid runs by default.

`performance.total_processing_ms` measures analysis from decoded inputs. `per_eye` supplies
`total_ms`, `stages_ms` and `alternatives_ms`. The latter includes cache hits and resource
initialization when they occur within a case. `model_loading_ms` covers model and segmenter
setup on the shared pipeline instance. `pipeline_initialization_ms` includes other setup,
such as provenance hashes and optional experiment configuration. `overlay` in `stages_ms`
covers annotation and PNG generation. The `markings` stage includes its individual detector
times, so it overlaps their measurements. `json_serialization_ms` times the initial UTF-8
JSON encoding pass. `output_file_size_bytes` gives the exact bytes per output file.
`peak_process_memory_bytes` is null during inference. The [performance report](../results/JSON_V2_BENCHMARK.md)
records separately measured process peaks.

## Migration from V1

Use `--schema-version 1` to keep the old envelope, flat `eyes` array, and legacy box representation
while migrating a client. It omits V2 diagnostics and comparison data, and uses the same corrected
detection pipeline. The old linear interval spans all columns for a wrapped candidate. V2 clients
read `selected_results.left_eye` or `right_eye` for summaries and resolve IDs in the same eye's
detailed marking group. Python callers of `Pipeline.analyze()` still receive `ScanObservation`
with an `eyes` list.
