"""Generate five non-overlapping 300 ms edits per utterance, CPU only."""

import hashlib
import importlib.util
import os
from pathlib import Path

import numpy as np


ROOT = Path("/home/cfxu/yuyinfenxi")
SOURCE_SCRIPT = ROOT / "create_3x300ms_rate110_datasets.py"
JOBS = (
    ("random", 1.5, ROOT / "derived/random_stretch_5x300ms_rate150_test_clean.parquet"),
    ("boundary", 1.5, ROOT / "derived/boundary_stretch_5x300ms_rate150_test_clean.parquet"),
    ("random", 2.0, ROOT / "derived/random_stretch_5x300ms_rate200_test_clean.parquet"),
    ("boundary", 2.0, ROOT / "derived/boundary_stretch_5x300ms_rate200_test_clean.parquet"),
)
COUNT = 5


def load_source():
    spec = importlib.util.spec_from_file_location("five_stretch", SOURCE_SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def layout(audio, sr):
    length = round(0.300 * sr)
    margin = round(0.100 * sr)
    first, last = margin, len(audio) - margin - length
    if last < first:
        raise ValueError("Utterance is too short for one 300 ms edit")
    return length, np.arange(first, last + 1, round(0.010 * sr), dtype=np.int64)


def random_starts(module):
    def choose(audio, sr, sample_id):
        length, candidates = layout(audio, sr)
        rms, _ = module.features(audio, sr)
        hop = round(module.HOP_SECONDS * sr)
        frames = round(module.SEGMENT_SECONDS / module.HOP_SECONDS)
        ends = np.minimum(candidates // hop + frames, len(rms))
        starts = candidates // hop
        threshold = max(1e-4, 0.1 * float(np.percentile(rms, 90)))
        voice = np.pad(np.cumsum((rms > threshold).astype(np.int32)), (1, 0))
        valid = candidates[(voice[ends] - voice[starts]) / np.maximum(ends - starts, 1) >= 0.5]
        digest = hashlib.sha256(f"{module.SEED}:{sample_id}:5x300ms".encode()).digest()
        rng = np.random.default_rng(int.from_bytes(digest[:8], "little"))
        chosen = []
        for candidate in rng.permutation(valid):
            if all(abs(int(candidate) - old) >= length for old in chosen):
                chosen.append(int(candidate))
                if len(chosen) == COUNT:
                    return sorted(chosen), [], "five_voiced_random"
        # For clips shorter than 1.7 s, this deliberately permits overlap:
        # five 300 ms edits remain present instead of silently reducing their count.
        positions = np.linspace(int(candidates[0]), int(candidates[-1] - (COUNT - 1) * length), COUNT)
        chosen = [int(round(p / hop)) * hop + i * length for i, p in enumerate(positions)]
        return chosen, [], "five_grid_energy_fallback"
    return choose


def boundary_starts(module):
    def choose(audio, sr, sample_id):
        length, candidates = layout(audio, sr)
        rms, flux = module.features(audio, sr)
        hop = round(module.HOP_SECONDS * sr)
        ranked = np.argsort(flux)[::-1]
        chosen = []
        for frame in ranked:
            start = int(frame * hop - length // 2)
            if start < candidates[0] or start > candidates[-1]:
                continue
            if all(abs(start - old) >= length for old in chosen):
                chosen.append(start)
                if len(chosen) == COUNT:
                    return sorted(chosen), [x / sr for x in sorted(chosen)], "five_flux_peak_rms_valley"
        positions = np.linspace(int(candidates[0]), int(candidates[-1] - (COUNT - 1) * length), COUNT)
        chosen = [int(round(p / hop)) * hop + i * length for i, p in enumerate(positions)]
        return chosen, [x / sr for x in chosen], "five_grid_flux_fallback"
    return choose


def main():
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("Set CUDA_VISIBLE_DEVICES='' for CPU-only generation")
    module = load_source()
    module.COUNT = COUNT
    module.random_starts = random_starts(module)
    module.boundary_starts = boundary_starts(module)
    for mode, rate, output in JOBS:
        if output.exists() or output.with_suffix(".partial.parquet").exists():
            raise FileExistsError(output)
        module.RATE = rate
        print(f"START {mode} rate={rate} output={output}", flush=True)
        module.create(mode, output)


if __name__ == "__main__":
    main()
