"""Run the established batch-size-one Whisper evaluation for five-edit sets."""

import importlib.util
from pathlib import Path


ROOT = Path("/home/cfxu/yuyinfenxi")
BASE = ROOT / "whisper_rate150_rate200_eval.py"

spec = importlib.util.spec_from_file_location("whisper_eval", BASE)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
module.CONDITIONS = {
    "random_5x300ms_rate150": ROOT / "derived/random_stretch_5x300ms_rate150_test_clean.parquet",
    "boundary_5x300ms_rate150": ROOT / "derived/boundary_stretch_5x300ms_rate150_test_clean.parquet",
    "random_5x300ms_rate200": ROOT / "derived/random_stretch_5x300ms_rate200_test_clean.parquet",
    "boundary_5x300ms_rate200": ROOT / "derived/boundary_stretch_5x300ms_rate200_test_clean.parquet",
}

if __name__ == "__main__":
    module.main()
