"""Generate four one-location 300 ms perturbation datasets without ASR evaluation."""

import importlib.util
import os
import sys
from pathlib import Path


ROOT = Path("/home/cfxu/yuyinfenxi")
SOURCE = ROOT / "0000.parquet"
JOBS = (
    ("random", 1.5, ROOT / "random_stretch_librispeech.py",
     ROOT / "derived/random_stretch_rate150_test_clean.parquet"),
    ("boundary", 1.5, ROOT / "boundary_stretch_librispeech.py",
     ROOT / "derived/boundary_stretch_rate150_test_clean.parquet"),
    ("random", 2.0, ROOT / "random_stretch_librispeech.py",
     ROOT / "derived/random_stretch_rate200_test_clean.parquet"),
    ("boundary", 2.0, ROOT / "boundary_stretch_librispeech.py",
     ROOT / "derived/boundary_stretch_rate200_test_clean.parquet"),
)


def load_module(script, name):
    spec = importlib.util.spec_from_file_location(name, script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run_job(mode, rate, script, output):
    if output.exists() or output.with_suffix(".partial.parquet").exists():
        raise FileExistsError(output)
    module = load_module(script, f"{mode}_{str(rate).replace('.', '_')}")
    module.RATE = rate
    original_argv = sys.argv
    try:
        sys.argv = [str(script), "--input", str(SOURCE), "--output", str(output)]
        print(f"START {mode} rate={rate} output={output}", flush=True)
        module.main()
    finally:
        sys.argv = original_argv


def main():
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("Set CUDA_VISIBLE_DEVICES='' for CPU-only generation")
    for job in JOBS:
        run_job(*job)


if __name__ == "__main__":
    main()
