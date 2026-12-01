# JSON V2 production benchmark

Measured on the Windows laptop with Python 3.11, OpenCV 5.1.0.95 and ONNX Runtime 1.32.0.
The selected segmenter used ONNX Runtime's CPU provider. Inputs were identical lossless
560 × 420 PNG files of procedurally rendered eyes (seeds 4 and 7). The source baseline was
`c68db43`. No external images, models, or training datasets were needed.

Each revision ran twice in a fresh process in baseline, V2, V2, baseline order. Each process
loaded its pipeline once, warmed up with one scan, then timed eight scans that wrote the JSON
and both overlays. Image decoding was outside the timed interval for both revisions.

| Metric | Baseline | V2 |
| --- | ---: | ---: |
| Median warm two-eye scan, 16 timed scans per revision | 370.77 ms | 371.59 ms |
| Observed warm scan range | 354.87–467.56 ms | 364.88–476.53 ms |
| Maximum peak process working set across the two runs | 136.57 MiB | 137.95 MiB |
| Initialization elapsed time in the two fresh processes | 85.00 and 83.08 ms | 89.68 and 92.66 ms |
| JSON size from representative final outputs | 10,349–10,352 bytes | 87,638–87,643 bytes |

Median scan time increased by 0.82 ms (0.22%), within the run-to-run spread. The measured
peak working set increased by 1.38 MiB. The larger JSON includes a separate summary,
candidate IDs and overlay links, model provenance, stage metadata, classifier probabilities,
and the complete collarette curves. These measurements characterize this fixture pair and
laptop only.

## Selected output comparison

| Eye | Quality | Selected segmentation | Color and confidence | Candidates by category |
| --- | --- | --- | --- | --- |
| Left, both revisions | accepted | `auto->onnx[seg_small_160]` | brown, 0.688 | One furrow, one collarette, one fibre measurement |
| Right, both revisions | accepted | `auto->onnx[seg_small_160]` | uncertain, 0.505 | Two furrows, one collarette, one fibre measurement |

Both revisions placed the left furrow in sector 6 and the right furrows in sectors 4 and 9.
All three were in the outer ring. The spans were 279.1°, 73.8°, and 78.0° respectively.
Regression tests separately exercise seam-crossing and genuinely 360° masks to cover the
cases where the circular geometry correction changes measurements.

An additional one-eye research smoke run used the full bundled grid. It recorded 177 cases,
including 174 evaluated configurations and three optional-resource errors (two MediaPipe
cases and one KNN case). Analysis took about 4.16 s. Research was excluded from the
production measurements.

## Reproduction

Run the [benchmark harness](../bench/json_output.py) in a fresh process for each revision.
Generate the inputs once, then reuse those PNGs in each measurement.

```bash
python -m bench.json_output --fixtures runs/schema-v2-bench --generate-fixtures --out runs/schema-v2-bench/v2-a
python -m bench.json_output --fixtures runs/schema-v2-bench --out runs/schema-v2-bench/v2-b
```

For the baseline, extract or check out `c68db43` separately. Run the same harness by absolute
path with `PYTHONPATH` pointing to the baseline source. The harness records the Python source
path used in each `measurement.json` alongside individual samples, median, initialization,
peak resident memory, and exact JSON size. On Windows peak resident memory is the process
peak working set.
