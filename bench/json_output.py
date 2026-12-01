"""Measure warm output latency, process peak RSS and size on fixed synthetic inputs."""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import cv2

from aeye_iris.pipeline import Pipeline, write_scan
from synth.eye import render_eye


def peak_rss_mib():
    if sys.platform != "win32":
        import resource
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return peak / (1024**2 if sys.platform == "darwin" else 1024)

    import ctypes
    from ctypes import wintypes

    class ProcessMemoryCounters(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [
            (name, ctypes.c_size_t) for name in (
                "PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage", "QuotaPagedPoolUsage",
                "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage",
            )
        ]

    counters = ProcessMemoryCounters()
    counters.cb = ctypes.sizeof(counters)
    kernel = ctypes.WinDLL("kernel32")
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    psapi = ctypes.WinDLL("psapi", use_last_error=True)
    fn = psapi.GetProcessMemoryInfo
    fn.argtypes = wintypes.HANDLE, ctypes.POINTER(ProcessMemoryCounters), wintypes.DWORD
    if not fn(kernel.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
        raise ctypes.WinError(ctypes.get_last_error())
    return counters.PeakWorkingSetSize / 1024**2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixtures", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--generate-fixtures", action="store_true")
    args = parser.parse_args()
    images = {}
    if args.generate_fixtures:
        args.fixtures.mkdir(parents=True, exist_ok=True)
    for side, seed, color in (("left", 4, "brown"), ("right", 7, "blue")):
        path = args.fixtures / f"{side}.png"
        if args.generate_fixtures:
            image, _ = render_eye(h=420, w=560, seed=seed, color=color)
            if not cv2.imwrite(str(path), image):
                parser.error(f"cannot write fixture {path}")
        images[side] = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if images[side] is None:
            parser.error(f"cannot read fixture {path}")

    start = time.perf_counter()
    pipe = Pipeline()
    init_ms = (time.perf_counter() - start) * 1000
    write_scan(pipe, images, args.out)  # warm up the model and codecs
    samples = []
    for _ in range(8):
        start = time.perf_counter()
        write_scan(pipe, images, args.out)
        samples.append((time.perf_counter() - start) * 1000)
    report = {
        "pipeline_source": str(Path(sys.modules[Pipeline.__module__].__file__).resolve()),
        "samples_ms": [round(sample, 2) for sample in samples],
        "median_ms": round(statistics.median(samples), 2),
        "peak_rss_mib": round(peak_rss_mib(), 2),
        "initialization_ms": round(init_ms, 2),
        "json_bytes": (args.out / "observation.json").stat().st_size,
    }
    (args.out / "measurement.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
