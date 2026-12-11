"""Create Random and Boundary datasets with three 300 ms rate-1.10 edits."""

import hashlib
import io
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import librosa
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import soundfile as sf
from scipy.signal import find_peaks


ROOT = Path("/home/cfxu/yuyinfenxi")
SOURCE = ROOT / "0000.parquet"
OUTPUTS = {
    "random": ROOT / "derived/random_stretch_3x300ms_rate110_test_clean.parquet",
    "boundary": ROOT / "derived/boundary_stretch_3x300ms_rate110_test_clean.parquet",
}
SEED = 42
RATE = 1.10
COUNT = 3
SEGMENT_SECONDS = 0.300
HOP_SECONDS = 0.010
MARGIN_SECONDS = 0.100
FADE_SECONDS = 0.010


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def stable_rng(sample_id):
    digest = hashlib.sha256(f"{SEED}:{sample_id}:3x300ms".encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "little"))


def features(audio, sr):
    hop = round(HOP_SECONDS * sr)
    frame = round(0.025 * sr)
    rms = librosa.feature.rms(y=audio, frame_length=frame, hop_length=hop, center=False)[0]
    spectrum = np.abs(librosa.stft(audio, n_fft=frame, hop_length=hop, center=False))
    spectrum /= np.maximum(np.linalg.norm(spectrum, axis=0, keepdims=True), 1e-8)
    flux = np.concatenate(([0.0], np.maximum(np.diff(spectrum, axis=1), 0.0).sum(axis=0)))
    n = min(len(rms), len(flux))
    return rms[:n], flux[:n]


def non_overlapping(starts, segment_len):
    chosen = []
    for start in starts:
        start = int(start)
        if all(abs(start - old) >= segment_len for old in chosen):
            chosen.append(start)
            if len(chosen) == COUNT:
                return sorted(chosen)
    return []


def random_starts(audio, sr, sample_id):
    segment_len = round(SEGMENT_SECONDS * sr)
    hop = round(HOP_SECONDS * sr)
    margin = round(MARGIN_SECONDS * sr)
    rms, _ = features(audio, sr)
    frame_count = round(SEGMENT_SECONDS / HOP_SECONDS)
    first = int(np.ceil(margin / hop))
    last = int(np.floor((len(audio) - margin - segment_len) / hop))
    starts = np.arange(first, last + 1, dtype=np.int64)
    if len(starts) == 0:
        raise ValueError(f"No valid windows for {sample_id}")
    ends = np.minimum(starts + frame_count, len(rms))
    threshold = max(1e-4, 0.1 * float(np.percentile(rms, 90)))
    voiced = np.pad(np.cumsum((rms > threshold).astype(np.int32)), (1, 0))
    voiced_fraction = (voiced[ends] - voiced[starts]) / np.maximum(ends - starts, 1)
    eligible = starts[voiced_fraction >= 0.5]
    rng = stable_rng(sample_id)
    candidates = rng.permutation(eligible) if len(eligible) else np.array([], dtype=np.int64)
    chosen_frames = non_overlapping(candidates, frame_count)
    selection = "three_voiced_random"
    if not chosen_frames:
        energy = np.pad(np.cumsum(rms), (1, 0))
        scores = (energy[ends] - energy[starts]) / np.maximum(ends - starts, 1)
        # A score-sorted greedy pass can strand short clips. Select the best
        # exact three-window layout instead, which guarantees non-overlap.
        triple_count = len(starts) - 2 * frame_count
        if triple_count > 0:
            totals = (scores[:triple_count] + scores[frame_count:frame_count + triple_count]
                      + scores[2 * frame_count:2 * frame_count + triple_count])
            base = int(np.argmax(totals))
            chosen_frames = [int(starts[base]), int(starts[base + frame_count]),
                             int(starts[base + 2 * frame_count])]
        selection = "three_energy_layout_fallback"
    if not chosen_frames:
        raise ValueError(f"Cannot place three non-overlapping windows for {sample_id}")
    return [frame * hop for frame in chosen_frames], [], selection


def boundary_starts(audio, sr, sample_id):
    segment_len = round(SEGMENT_SECONDS * sr)
    hop = round(HOP_SECONDS * sr)
    margin = round(MARGIN_SECONDS * sr)
    rms, flux = features(audio, sr)
    peaks, _ = find_peaks(flux, prominence=0.5 * float(np.std(flux)), distance=12)
    max_rms = max(float(np.max(rms)), 1e-8)

    def make_candidate(p, require_speech):
        left = max(0, p - 8)
        boundary = left + int(np.argmin(rms[left:p + 1]))
        start = boundary * hop - segment_len // 2
        if start < margin or start + segment_len > len(audio) - margin:
            return None
        if require_speech:
            before = rms[max(0, boundary - 10):boundary + 1]
            after = rms[boundary:min(len(rms), boundary + 11)]
            if max(before) < 0.1 * max_rms or max(after) < 0.1 * max_rms:
                return None
        return start, boundary * hop / sr, float(flux[p])

    primary = [x for p in peaks if (x := make_candidate(int(p), True)) is not None]
    primary.sort(key=lambda x: x[2], reverse=True)
    chosen = []
    for item in primary:
        if all(abs(item[0] - old[0]) >= segment_len for old in chosen):
            chosen.append(item)
            if len(chosen) == COUNT:
                break
    selection = "three_flux_peak_rms_valley"
    if len(chosen) < COUNT:
        fallback = [x for p in np.argsort(flux)[::-1]
                    if (x := make_candidate(int(p), False)) is not None]
        for item in fallback:
            if all(abs(item[0] - old[0]) >= segment_len for old in chosen):
                chosen.append(item)
                if len(chosen) == COUNT:
                    break
        selection = "three_flux_with_fallback"
    if len(chosen) < COUNT:
        # Guaranteed short-clip fallback: choose the strongest layout of
        # three adjacent, non-overlapping 300 ms windows on the 10 ms grid.
        first_frame = int(np.ceil(margin / hop))
        last_frame = int(np.floor((len(audio) - margin - segment_len) / hop))
        window_frames = round(SEGMENT_SECONDS / HOP_SECONDS)
        bases = np.arange(first_frame, last_frame - 2 * window_frames + 1)
        if len(bases):
            centers = bases + window_frames // 2
            totals = flux[centers] + flux[centers + window_frames] + flux[centers + 2 * window_frames]
            base = int(bases[int(np.argmax(totals))])
            chosen = []
            for offset in (0, window_frames, 2 * window_frames):
                start_frame = base + offset
                center_frame = start_frame + window_frames // 2
                chosen.append((start_frame * hop, center_frame * hop / sr,
                               float(flux[center_frame])))
            selection = "three_grid_flux_fallback"
    if len(chosen) != COUNT:
        raise ValueError(f"Cannot place three boundary windows for {sample_id}")
    chosen.sort(key=lambda x: x[0])
    return [x[0] for x in chosen], [x[1] for x in chosen], selection


def stretch_segment(segment, sr):
    changed = librosa.effects.time_stretch(
        segment, rate=RATE, n_fft=512, hop_length=128
    ).astype(np.float32, copy=False)
    fade = min(round(FADE_SECONDS * sr), len(changed) // 2)
    if fade:
        ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
        changed[:fade] = (1 - ramp) * segment[:fade] + ramp * changed[:fade]
        reverse = ramp[::-1]
        changed[-fade:] = reverse * changed[-fade:] + (1 - reverse) * segment[-fade:]
    return changed


def perturb(audio, sr, starts):
    segment_len = round(SEGMENT_SECONDS * sr)
    output = audio.copy()
    for start in sorted(starts, reverse=True):
        end = start + segment_len
        output = np.concatenate((output[:start], stretch_segment(output[start:end], sr), output[end:]))
    np.clip(output, -1.0, 1.0, out=output)
    return output


def schema_for(input_schema):
    return input_schema.append(pa.field("attack_method", pa.string())) \
        .append(pa.field("attack_count", pa.int32())) \
        .append(pa.field("attack_seed", pa.int32())) \
        .append(pa.field("attack_rate", pa.float32())) \
        .append(pa.field("attack_segment_seconds", pa.float32())) \
        .append(pa.field("attack_starts_s", pa.list_(pa.float32()))) \
        .append(pa.field("attack_ends_s", pa.list_(pa.float32()))) \
        .append(pa.field("attack_boundaries_s", pa.list_(pa.float32()))) \
        .append(pa.field("attack_selection", pa.string())) \
        .append(pa.field("original_duration_s", pa.float32())) \
        .append(pa.field("modified_duration_s", pa.float32()))


def make_row(row, mode):
    audio, sr = sf.read(io.BytesIO(row["audio"]["bytes"]), dtype="float32")
    if sr != 16000 or audio.ndim != 1:
        raise ValueError(f"Unexpected audio format for {row['id']}")
    selector = random_starts if mode == "random" else boundary_starts
    starts, boundaries, selection = selector(audio, sr, row["id"])
    modified = perturb(audio, sr, starts)
    buffer = io.BytesIO()
    sf.write(buffer, modified, sr, format="FLAC", subtype="PCM_16")
    result = dict(row)
    filename = f"{row['id']}_{mode}_3x300ms_rate110.flac"
    result["file"] = filename
    result["audio"] = {"bytes": buffer.getvalue(), "path": filename}
    result.update({
        "attack_method": f"{mode}_local_time_stretch_3x",
        "attack_count": COUNT,
        "attack_seed": SEED,
        "attack_rate": RATE,
        "attack_segment_seconds": SEGMENT_SECONDS,
        "attack_starts_s": [x / sr for x in starts],
        "attack_ends_s": [(x + round(SEGMENT_SECONDS * sr)) / sr for x in starts],
        "attack_boundaries_s": boundaries,
        "attack_selection": selection,
        "original_duration_s": len(audio) / sr,
        "modified_duration_s": len(modified) / sr,
    })
    return result


def create(mode, destination):
    if destination.exists() or destination.with_suffix(".partial.parquet").exists():
        raise FileExistsError(destination)
    source = pq.ParquetFile(SOURCE)
    schema = schema_for(source.schema_arrow)
    partial = destination.with_suffix(".partial.parquet")
    writer = pq.ParquetWriter(partial, schema, compression="zstd")
    total = fallback = 0
    started = time.monotonic()
    try:
        for batch in source.iter_batches(batch_size=32):
            rows = [make_row(row, mode) for row in batch.to_pylist()]
            fallback += sum("fallback" in row["attack_selection"] for row in rows)
            writer.write_table(pa.Table.from_pylist(rows, schema=schema))
            total += len(rows)
            if total % 320 == 0 or total == source.metadata.num_rows:
                print(f"{mode} {total}/{source.metadata.num_rows}", flush=True)
    finally:
        writer.close()
    if total != source.metadata.num_rows:
        raise RuntimeError(f"Wrote {total} rows, expected {source.metadata.num_rows}")
    os.replace(partial, destination)
    summary = {
        "status": "completed", "mode": mode, "source_rows": total,
        "output": str(destination), "attack_count": COUNT,
        "segment_seconds": SEGMENT_SECONDS, "rate": RATE,
        "fallback_rows": fallback, "cpu_only": True,
        "elapsed_seconds": round(time.monotonic() - started, 2),
        "finished_utc": utc_now(), "output_bytes": destination.stat().st_size,
    }
    destination.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2))
    print("SUMMARY", json.dumps(summary), flush=True)


def main():
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("Set CUDA_VISIBLE_DEVICES='' for CPU-only generation")
    for mode, destination in OUTPUTS.items():
        create(mode, destination)


if __name__ == "__main__":
    main()
