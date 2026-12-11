"""Create a CPU-only, acoustic-boundary time-stretch LibriSpeech copy."""

import argparse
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


DEFAULT_INPUT = Path("/home/cfxu/yuyinfenxi/0000.parquet")
DEFAULT_OUTPUT = Path("/home/cfxu/yuyinfenxi/derived/boundary_stretch_50ms_rate110_test_clean.parquet")
RATE = 1.10
SEGMENT_SECONDS = 0.050
HOP_SECONDS = 0.010
MARGIN_SECONDS = 0.200
FADE_SECONDS = 0.010


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def choose_start(audio, sr, sample_id):
    segment_len = round(SEGMENT_SECONDS * sr)
    hop = round(HOP_SECONDS * sr)
    margin = round(MARGIN_SECONDS * sr)
    if len(audio) < segment_len + 2 * margin:
        raise ValueError(f"Audio too short for a 50 ms window: {sample_id}")

    # RMS and normalized spectral flux on 25 ms frames / 10 ms hops.
    frame_len = round(0.025 * sr)
    rms = librosa.feature.rms(
        y=audio, frame_length=frame_len, hop_length=hop, center=False
    )[0]
    spectrum = np.abs(librosa.stft(audio, n_fft=frame_len, hop_length=hop, center=False))
    spectrum /= np.maximum(np.linalg.norm(spectrum, axis=0, keepdims=True), 1e-8)
    flux = np.concatenate(([0.0], np.maximum(np.diff(spectrum, axis=1), 0.0).sum(axis=0)))
    n = min(len(rms), len(flux))
    rms, flux = rms[:n], flux[:n]
    peaks, _ = find_peaks(flux, prominence=0.5 * float(np.std(flux)), distance=12)
    max_rms = max(float(np.max(rms)), 1e-8)

    def candidate(p, require_speech):
        left = max(0, p - 8)  # Search the preceding 80 ms for the RMS valley.
        boundary = left + int(np.argmin(rms[left:p + 1]))
        start = boundary * hop - segment_len // 2
        if start < margin or start + segment_len > len(audio) - margin:
            return None
        if require_speech:
            before = rms[max(0, boundary - 10):boundary + 1]
            after = rms[boundary:min(n, boundary + 11)]
            if max(before) < 0.1 * max_rms or max(after) < 0.1 * max_rms:
                return None
        return start, boundary * hop / sr, float(flux[p])

    valid = [result for p in peaks if (result := candidate(int(p), True)) is not None]
    selection = "flux_peak_rms_valley"
    if not valid:
        # Deterministic acoustic fallback, recorded for later analysis.
        valid = [result for p in np.argsort(flux)[::-1]
                 if (result := candidate(int(p), False)) is not None]
        selection = "flux_fallback"
    if not valid:
        raise ValueError(f"No valid boundary-centered window: {sample_id}")
    start, boundary_s, score = max(valid, key=lambda item: item[2])
    return start, boundary_s, score, selection


def perturb(audio, sr, sample_id):
    if sr != 16000:
        raise ValueError(f"Expected 16 kHz, got {sr} for {sample_id}")
    if audio.ndim != 1:
        raise ValueError(f"Expected mono audio for {sample_id}")
    start, boundary_s, score, selection = choose_start(audio, sr, sample_id)
    segment_len = round(SEGMENT_SECONDS * sr)
    end = start + segment_len
    original_segment = audio[start:end]
    changed = librosa.effects.time_stretch(
        original_segment, rate=RATE, n_fft=512, hop_length=128
    ).astype(np.float32, copy=False)

    # Taper toward the original waveform at both joins without changing the
    # output length beyond the planned time stretch.
    fade = min(round(FADE_SECONDS * sr), len(changed) // 2)
    if fade:
        ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
        changed[:fade] = (1.0 - ramp) * original_segment[:fade] + ramp * changed[:fade]
        changed[-fade:] = ramp[::-1] * changed[-fade:] + (1.0 - ramp[::-1]) * original_segment[-fade:]

    output = np.concatenate((audio[:start], changed, audio[end:]))
    np.clip(output, -1.0, 1.0, out=output)
    return output, start, end, boundary_s, score, selection


def output_schema(input_schema):
    return input_schema.append(pa.field("attack_method", pa.string())) \
        .append(pa.field("attack_rate", pa.float32())) \
        .append(pa.field("attack_start_s", pa.float32())) \
        .append(pa.field("attack_end_s", pa.float32())) \
        .append(pa.field("attack_boundary_s", pa.float32())) \
        .append(pa.field("attack_boundary_score", pa.float32())) \
        .append(pa.field("attack_selection", pa.string())) \
        .append(pa.field("original_duration_s", pa.float32())) \
        .append(pa.field("modified_duration_s", pa.float32()))


def make_row(row):
    sample_id = row["id"]
    audio_bytes = row["audio"]["bytes"]
    if not audio_bytes:
        raise ValueError(f"Missing embedded audio for {sample_id}")
    audio, sr = sf.read(io.BytesIO(audio_bytes), dtype="float32")
    modified, start, end, boundary_s, score, selection = perturb(audio, sr, sample_id)
    buffer = io.BytesIO()
    sf.write(buffer, modified, sr, format="FLAC", subtype="PCM_16")
    result = dict(row)
    filename = f"{sample_id}_boundary_stretch_50ms.flac"
    result["file"] = filename
    result["audio"] = {"bytes": buffer.getvalue(), "path": filename}
    result.update({
        "attack_method": "boundary_local_time_stretch",
        "attack_rate": RATE,
        "attack_start_s": start / sr,
        "attack_end_s": end / sr,
        "attack_boundary_s": boundary_s,
        "attack_boundary_score": score,
        "attack_selection": selection,
        "original_duration_s": len(audio) / sr,
        "modified_duration_s": len(modified) / sr,
    })
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    # No GPU libraries are imported. Refuse an accidental visible CUDA device.
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("Set CUDA_VISIBLE_DEVICES='' for this CPU-only job")
    source = args.input.resolve(strict=True)
    destination = args.output.resolve(strict=False)
    if source == destination:
        raise RuntimeError("Refusing to overwrite the input dataset")
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(".partial.parquet")
    if partial.exists():
        raise FileExistsError(partial)

    started = utc_now()
    started_clock = time.monotonic()
    source_file = pq.ParquetFile(source)
    schema = output_schema(source_file.schema_arrow)
    total = 0
    fallback_count = 0
    duration_changes_ms = []
    writer = pq.ParquetWriter(partial, schema, compression="zstd")
    try:
        for batch in source_file.iter_batches(batch_size=32):
            changed_rows = []
            for row in batch.to_pylist():
                result = make_row(row)
                changed_rows.append(result)
                fallback_count += result["attack_selection"] == "flux_fallback"
                duration_changes_ms.append(
                    (result["modified_duration_s"] - result["original_duration_s"]) * 1000
                )
            writer.write_table(pa.Table.from_pylist(changed_rows, schema=schema))
            total += len(changed_rows)
            if total % 320 == 0 or total == source_file.metadata.num_rows:
                print(f"PROGRESS {total}/{source_file.metadata.num_rows}", flush=True)
    except Exception:
        writer.close()
        raise
    writer.close()
    if total != source_file.metadata.num_rows:
        raise RuntimeError(f"Wrote {total} rows, expected {source_file.metadata.num_rows}")
    os.replace(partial, destination)

    summary = {
        "status": "completed",
        "source": str(source),
        "output": str(destination),
        "source_rows": source_file.metadata.num_rows,
        "output_rows": total,
        "segment_seconds": SEGMENT_SECONDS,
        "rate": RATE,
        "fade_seconds": FADE_SECONDS,
        "selection": "strongest spectral-flux peak, preceding 80 ms RMS valley, boundary-centered 50 ms window",
        "flux_fallback_rows": fallback_count,
        "duration_change_ms_mean": float(np.mean(duration_changes_ms)),
        "duration_change_ms_min": float(np.min(duration_changes_ms)),
        "duration_change_ms_max": float(np.max(duration_changes_ms)),
        "cpu_only": True,
        "started_utc": started,
        "finished_utc": utc_now(),
        "elapsed_seconds": round(time.monotonic() - started_clock, 2),
        "output_bytes": destination.stat().st_size,
    }
    summary_path = destination.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("SUMMARY", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
