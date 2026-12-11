"""Evaluate the clean LibriSpeech subset with the established Wav2Vec2 runner."""

import importlib.util
from pathlib import Path


ROOT = Path("/home/cfxu/yuyinfenxi")
BASE = ROOT / "wav2vec2_12_conditions_eval.py"

spec = importlib.util.spec_from_file_location("wav2vec_eval", BASE)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
module.CONDITIONS = {"clean": ROOT / "0000.parquet"}

if __name__ == "__main__":
    module.main()
