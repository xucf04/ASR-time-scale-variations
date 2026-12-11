"""Evaluate one-location 300 ms rate-1.5 and rate-2.0 sets on one GPU."""

import csv
import io
import json
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import torch
from jiwer import wer
from transformers import pipeline


ROOT = Path("/home/cfxu/yuyinfenxi")
RESULTS = ROOT / "results"
MANIFEST = RESULTS / "whisper_clean_100_manifest.json"
MODEL = ROOT
GPU_PHYSICAL = "7"
COUNT = 100
MEMORY_FRACTION = 0.12
CONDITIONS = {
    "random_rate150": ROOT / "derived/random_stretch_rate150_test_clean.parquet",
    "boundary_rate150": ROOT / "derived/boundary_stretch_rate150_test_clean.parquet",
    "random_rate200": ROOT / "derived/random_stretch_rate200_test_clean.parquet",
    "boundary_rate200": ROOT / "derived/boundary_stretch_rate200_test_clean.parquet",
}


def normalize(text):
    return " ".join(re.sub(r"[^a-z0-9\s]", "", text.lower()).split())


def selected_rows(path):
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    expected = {sample["index"]: sample["id"] for sample in manifest["samples"]}
    if len(expected) != COUNT:
        raise RuntimeError(f"Expected {COUNT} manifest samples, got {len(expected)}")
    rows = []
    index = 0
    parquet = pq.ParquetFile(path)
    for batch in parquet.iter_batches(batch_size=64, columns=["audio", "text", "id"]):
        for row in batch.to_pylist():
            if index in expected:
                if row["id"] != expected[index]:
                    raise RuntimeError(f"Manifest mismatch at row {index}")
                rows.append((index, row))
            index += 1
    if len(rows) != COUNT:
        raise RuntimeError(f"Found {len(rows)} of {COUNT} manifest samples")
    return rows


def evaluate(asr, condition, dataset):
    started = time.monotonic()
    output = []
    for number, (index, row) in enumerate(selected_rows(dataset), start=1):
        audio, sr = sf.read(io.BytesIO(row["audio"]["bytes"]), dtype="float32")
        if audio.ndim == 2:
            audio = audio.mean(axis=1)
        if sr != 16000:
            raise RuntimeError(f"Unexpected sample rate {sr} for {row['id']}")
        with torch.inference_mode():
            prediction = asr({"raw": np.asarray(audio), "sampling_rate": sr})["text"]
        output.append({
            "index": index,
            "id": row["id"],
            "reference": row["text"],
            "prediction": prediction,
            "reference_norm": normalize(row["text"]),
            "prediction_norm": normalize(prediction),
        })
        if number % 10 == 0:
            print(f"{condition} {number}/{COUNT}", flush=True)

    references = [row["reference_norm"] for row in output]
    predictions = [row["prediction_norm"] for row in output]
    with (RESULTS / f"whisper_{condition}_100.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(output[0]))
        writer.writeheader()
        writer.writerows(output)
    summary = {
        "status": "completed",
        "condition": condition,
        "dataset": str(dataset),
        "model": "openai/whisper-tiny.en",
        "samples": len(output),
        "batch_size": 1,
        "wer": wer(references, predictions),
        "exact_sentences": sum(a == b for a, b in zip(references, predictions)),
        "physical_gpu": int(GPU_PHYSICAL),
        "pytorch_memory_fraction_limit": MEMORY_FRACTION,
        "torch_peak_allocated_mib": round(torch.cuda.max_memory_allocated(0) / 2**20, 1),
        "torch_peak_reserved_mib": round(torch.cuda.max_memory_reserved(0) / 2**20, 1),
        "elapsed_seconds": round(time.monotonic() - started, 2),
        "finished_utc": datetime.now(timezone.utc).isoformat(),
    }
    (RESULTS / f"whisper_{condition}_100_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print("SUMMARY", json.dumps(summary), flush=True)
    return summary


def main():
    if os.environ.get("CUDA_VISIBLE_DEVICES") != GPU_PHYSICAL:
        raise RuntimeError("Refusing to run without CUDA_VISIBLE_DEVICES=7")
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expected exactly one visible GPU")
    torch.cuda.set_per_process_memory_fraction(MEMORY_FRACTION, device=0)
    RESULTS.mkdir(parents=True, exist_ok=True)
    asr = pipeline("automatic-speech-recognition", model=str(MODEL), device=0)
    summaries = []
    for condition, dataset in CONDITIONS.items():
        summaries.append(evaluate(asr, condition, dataset))
    print("ALL_RESULTS", json.dumps(summaries), flush=True)


if __name__ == "__main__":
    main()
