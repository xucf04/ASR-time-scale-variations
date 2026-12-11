"""HuBERT CTC evaluation for clean audio plus the 12 existing perturbation sets.

Set CUDA_VISIBLE_DEVICES explicitly only when you later choose a GPU to run it.
"""

import importlib.util
import json
import os
from pathlib import Path


ROOT = Path("/home/cfxu/yuyinfenxi")
BASE = ROOT / "wav2vec2_12_conditions_eval.py"

spec = importlib.util.spec_from_file_location("ctc_eval", BASE)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

# The base runner supplies identical 100-sample selection, decoding, CSV, and WER logic.
module.MODEL = ROOT / "model3"
module.RESULTS = ROOT / "results" / "hubert"
module.CONDITIONS = {"clean": ROOT / "0000.parquet", **module.CONDITIONS}
module.GPU_PHYSICAL = os.environ.get("CUDA_VISIBLE_DEVICES", "")
original_evaluate = module.evaluate


def evaluate(model, processor, condition, dataset):
    """Reuse evaluation logic and correct the persisted model identity."""
    summary = original_evaluate(model, processor, condition, dataset)
    summary["model"] = "facebook/hubert-large-ls960-ft"
    path = module.RESULTS / f"wav2vec2_{condition}_100_summary.json"
    path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


module.evaluate = evaluate

if __name__ == "__main__":
    if not module.GPU_PHYSICAL:
        raise RuntimeError("Choose a GPU at execution time, e.g. CUDA_VISIBLE_DEVICES=8")
    module.main()
