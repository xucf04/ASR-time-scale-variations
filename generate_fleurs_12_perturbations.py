"""Create the 12 FLEURS en_us local time-stretch perturbation datasets on CPU."""

import hashlib
import importlib.util
import os
from pathlib import Path

import numpy as np


ROOT = Path("/home/cfxu/yuyinfenxi")
SOURCE = ROOT / "fleurs_en_us_test.parquet"
BASE_SCRIPT = ROOT / "create_3x300ms_rate110_datasets.py"
OUTPUT_DIR = ROOT / "derived" / "fleurs_en_us"
RATES = (("150", 1.5), ("200", 2.0))
COUNTS = (1, 3, 5)
MODES = ("random", "boundary")


def load_base():
    spec = importlib.util.spec_from_file_location("fleurs_stretch", BASE_SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.SOURCE = SOURCE
    return module


def configure_five_segment_selectors(module):
    """Install the five-edit selectors used for the existing LibriSpeech sets."""
    count = 5

    def layout(audio, sr):
        segment_len = round(module.SEGMENT_SECONDS * sr)
        margin = round(module.MARGIN_SECONDS * sr)
        first, last = margin, len(audio) - margin - segment_len
        if last < first:
            raise ValueError("Utterance is too short for one 300 ms edit")
        return segment_len, np.arange(first, last + 1, round(module.HOP_SECONDS * sr), dtype=np.int64)

    def random_starts(audio, sr, sample_id):
        segment_len, candidates = layout(audio, sr)
        rms, _ = module.features(audio, sr)
        hop = round(module.HOP_SECONDS * sr)
        frames = round(module.SEGMENT_SECONDS / module.HOP_SECONDS)
        starts = candidates // hop
        ends = np.minimum(starts + frames, len(rms))
        threshold = max(1e-4, 0.1 * float(np.percentile(rms, 90)))
        voiced = np.pad(np.cumsum((rms > threshold).astype(np.int32)), (1, 0))
        eligible = candidates[(voiced[ends] - voiced[starts]) / np.maximum(ends - starts, 1) >= 0.5]
        digest = hashlib.sha256(f"{module.SEED}:{sample_id}:5x300ms".encode()).digest()
        rng = np.random.default_rng(int.from_bytes(digest[:8], "little"))
        chosen = []
        for candidate in rng.permutation(eligible):
            candidate = int(candidate)
            if all(abs(candidate - old) >= segment_len for old in chosen):
                chosen.append(candidate)
                if len(chosen) == count:
                    return sorted(chosen), [], "five_voiced_random"
        positions = np.linspace(int(candidates[0]), int(candidates[-1] - (count - 1) * segment_len), count)
        chosen = [int(round(p / hop)) * hop + i * segment_len for i, p in enumerate(positions)]
        return chosen, [], "five_grid_overlap_fallback"

    def boundary_starts(audio, sr, sample_id):
        segment_len, candidates = layout(audio, sr)
        _, flux = module.features(audio, sr)
        hop = round(module.HOP_SECONDS * sr)
        chosen = []
        for frame in np.argsort(flux)[::-1]:
            start = int(frame * hop - segment_len // 2)
            if start < candidates[0] or start > candidates[-1]:
                continue
            if all(abs(start - old) >= segment_len for old in chosen):
                chosen.append(start)
                if len(chosen) == count:
                    chosen.sort()
                    return chosen, [x / sr for x in chosen], "five_flux_peak_rms_valley"
        positions = np.linspace(int(candidates[0]), int(candidates[-1] - (count - 1) * segment_len), count)
        chosen = [int(round(p / hop)) * hop + i * segment_len for i, p in enumerate(positions)]
        return chosen, [x / sr for x in chosen], "five_grid_overlap_fallback"

    module.random_starts = random_starts
    module.boundary_starts = boundary_starts


def output_path(mode, count, rate_label):
    return OUTPUT_DIR / f"{mode}_stretch_{count}x300ms_rate{rate_label}_fleurs_en_us_test.parquet"


def main():
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("Set CUDA_VISIBLE_DEVICES='' for CPU-only generation")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for count in COUNTS:
        for rate_label, rate in RATES:
            for mode in MODES:
                destination = output_path(mode, count, rate_label)
                if destination.exists() or destination.with_suffix(".partial.parquet").exists():
                    raise FileExistsError(destination)
                module = load_base()
                module.COUNT = count
                module.RATE = rate
                if count == 5:
                    configure_five_segment_selectors(module)
                print(f"START {mode} count={count} rate={rate} output={destination}", flush=True)
                module.create(mode, destination)


if __name__ == "__main__":
    main()
