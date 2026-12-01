"""Config-driven end-to-end iris pipeline.

python -m aeye_iris.pipeline --left L.jpg --right R.jpg --out out_dir [--config pipeline.yaml]
python -m aeye_iris.pipeline --pairs runs/photos --out runs/results

Stages: precheck -> segmentation -> quality assess -> normalise -> colour -> markings
-> ScanObservation JSON (+ overlay PNGs). Output is descriptive only.
"""
from __future__ import annotations

import argparse
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
from .engine import DEFAULT_CONFIG, Pipeline
from .schema_v2 import serialize
from .stages import EYE_SIDES, EXTRA_IMAGES, MARKING_TYPES

PHOTO_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


def read_photos(paths: dict[str, Path]) -> dict[str, np.ndarray]:
    images = {}
    for side, path in paths.items():
        try:
            data = np.frombuffer(path.read_bytes(), dtype=np.uint8)
            image = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
        except (OSError, cv2.error) as exc:
            raise ValueError(f"cannot read {path}") from exc
        if image is None:
            raise ValueError(f"cannot read {path}")
        images[side] = image
    return images


def pair_paths(folder: Path) -> dict[str, Path]:
    photos = [path for path in folder.iterdir() if path.is_file() and path.suffix.lower() in PHOTO_EXTENSIONS]
    paths = {}
    for side in EYE_SIDES:
        matches = [path for path in photos if path.stem.lower() == side]
        if len(matches) != 1:
            raise ValueError(f"expected one {side} photo, found {len(matches)}")
        paths[side] = matches[0]
    return paths


def write_scan(pipe: Pipeline, images: dict[str, np.ndarray], out: Path, schema_version: str = "2") -> None:
    t0 = time.perf_counter()
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        staging = Path(temp)
        obs = pipe.analyze(images, overlay_dir=staging)
        sizes = {path.name: path.stat().st_size for path in staging.glob("*.png")}
        (staging / "observation.json").write_bytes(serialize(obs, schema_version, image_sizes=sizes))
        out.mkdir(exist_ok=True)
        for side in EYE_SIDES:
            for image in ("overlay", *EXTRA_IMAGES):
                name = f"{side}_iris_{image}.png"
                path = staging / name
                if path.is_file():
                    path.replace(out / name)
                else:
                    (out / name).unlink(missing_ok=True)
        (staging / "observation.json").replace(out / "observation.json")
    print(f"wrote {out/'observation.json'} in {(time.perf_counter()-t0)*1000:.0f} ms")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--left", type=Path)
    ap.add_argument("--right", type=Path)
    ap.add_argument("--pairs", type=Path, help="folder containing one subfolder per left/right photo pair")
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--out", type=Path, default=Path("runs/scan"))
    ap.add_argument("--mode", choices=("production", "debug", "research"))
    ap.add_argument("--schema-version", choices=("1", "2"), default="2")
    ap.add_argument("--experiments", type=Path, help="YAML file with debug or research comparisons")
    ap.add_argument("--stage", action="append",
                    choices=("segmentation", "quality", "color", "normalization", *MARKING_TYPES, "end_to_end"),
                    help="run only this comparison stage (repeat to select multiple)")
    ap.add_argument("--save-intermediates", action="store_true", default=None,
                    help="save masks and normalized images in debug or research mode")
    a = ap.parse_args()
    paths = {side: getattr(a, side) for side in EYE_SIDES if getattr(a, side) is not None}
    options = dict(mode=a.mode, experiments_config=a.experiments, stages=a.stage,
                   save_intermediates=a.save_intermediates)
    if a.pairs is None:
        if not paths:
            ap.error("give --left and/or --right, or use --pairs")
        try:
            images = read_photos(paths)
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc
        write_scan(Pipeline(a.config, **options), images, a.out, a.schema_version)
        return

    if paths:
        ap.error("--pairs cannot be combined with --left or --right")
    if not a.pairs.is_dir():
        ap.error(f"pair folder does not exist: {a.pairs}")
    folders = sorted(folder for folder in a.pairs.iterdir() if folder.is_dir())
    if not folders:
        ap.error(f"no pair subfolders in {a.pairs}")
    pipe = Pipeline(a.config, **options)
    failed = False
    for folder in folders:
        try:
            images = read_photos(pair_paths(folder))
            write_scan(pipe, images, a.out / folder.name, a.schema_version)
        except (OSError, ValueError, cv2.error) as exc:
            print(f"Skipping {folder.name}: {exc}", file=sys.stderr)
            failed = True
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
