"""Generate 3x300 ms Random and Boundary datasets for rates 1.5 and 2.0."""

import importlib.util
import os
from pathlib import Path


ROOT = Path("/home/cfxu/yuyinfenxi")
SOURCE_SCRIPT = ROOT / "create_3x300ms_rate110_datasets.py"
JOBS = (
    ("random", 1.5, ROOT / "derived/random_stretch_3x300ms_rate150_test_clean.parquet"),
    ("boundary", 1.5, ROOT / "derived/boundary_stretch_3x300ms_rate150_test_clean.parquet"),
    ("random", 2.0, ROOT / "derived/random_stretch_3x300ms_rate200_test_clean.parquet"),
    ("boundary", 2.0, ROOT / "derived/boundary_stretch_3x300ms_rate200_test_clean.parquet"),
)


def load_source():
    spec = importlib.util.spec_from_file_location("triple_stretch", SOURCE_SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("Set CUDA_VISIBLE_DEVICES='' for CPU-only generation")
    module = load_source()
    for mode, rate, output in JOBS:
        if output.exists() or output.with_suffix(".partial.parquet").exists():
            raise FileExistsError(output)
        module.RATE = rate
        print(f"START {mode} rate={rate} output={output}", flush=True)
        module.create(mode, output)


if __name__ == "__main__":
    main()
