"""Evaluate Wav2Vec2 CTC on all 12 local time-stretch conditions."""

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
from transformers import AutoModelForCTC, AutoProcessor


ROOT = Path("/home/cfxu/yuyinfenxi")
RESULTS = ROOT / "results"
MANIFEST = RESULTS / "whisper_clean_100_manifest.json"
MODEL = ROOT / "model2"
GPU_PHYSICAL = "8"
COUNT = 100
MEMORY_FRACTION = 0.12
CONDITIONS = {
    "random_1x300ms_rate150": ROOT / "derived/random_stretch_rate150_test_clean.parquet",
    "boundary_1x300ms_rate150": ROOT / "derived/boundary_stretch_rate150_test_clean.parquet",
    "random_1x300ms_rate200": ROOT / "derived/random_stretch_rate200_test_clean.parquet",
    "boundary_1x300ms_rate200": ROOT / "derived/boundary_stretch_rate200_test_clean.parquet",
    "random_3x300ms_rate150": ROOT / "derived/random_stretch_3x300ms_rate150_test_clean.parquet",
    "boundary_3x300ms_rate150": ROOT / "derived/boundary_stretch_3x300ms_rate150_test_clean.parquet",
    "random_3x300ms_rate200": ROOT / "derived/random_stretch_3x300ms_rate200_test_clean.parquet",
    "boundary_3x300ms_rate200": ROOT / "derived/boundary_stretch_3x300ms_rate200_test_clean.parquet",
    "random_5x300ms_rate150": ROOT / "derived/random_stretch_5x300ms_rate150_test_clean.parquet",
    "boundary_5x300ms_rate150": ROOT / "derived/boundary_stretch_5x300ms_rate150_test_clean.parquet",
    "random_5x300ms_rate200": ROOT / "derived/random_stretch_5x300ms_rate200_test_clean.parquet",
    "boundary_5x300ms_rate200": ROOT / "derived/boundary_stretch_5x300ms_rate200_test_clean.parquet",
}


def normalize(text):
    return " ".join(re.sub(r"[^a-z0-9\s]", "", text.lower()).split())


def selected_rows(path):
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    expected = {sample["index"]: sample["id"] for sample in manifest["samples"]}
    if len(expected) != COUNT:
        raise RuntimeError(f"Expected {COUNT} manifest samples, got {len(expected)}")
    rows, index = [], 0
    for batch in pq.ParquetFile(path).iter_batches(batch_size=64, columns=["audio", "text", "id"]):
        for row in batch.to_pylist():
            if index in expected:
                if row["id"] != expected[index]:
                    raise RuntimeError(f"Manifest mismatch at row {index}")
                rows.append((index, row))
            index += 1
    if len(rows) != COUNT:
        raise RuntimeError(f"Found {len(rows)} of {COUNT} manifest samples")
    return rows


def transcribe(model, processor, audio, sr):
    inputs = processor(audio, sampling_rate=sr, return_tensors="pt")
    with torch.inference_mode():
        logits = model(inputs.input_values.to("cuda:0")).logits
    return processor.batch_decode(torch.argmax(logits, dim=-1))[0]


def evaluate(model, processor, condition, dataset):
    started, output = time.monotonic(), []
    for number, (index, row) in enumerate(selected_rows(dataset), start=1):
        audio, sr = sf.read(io.BytesIO(row["audio"]["bytes"]), dtype="float32")
        if audio.ndim == 2:
            audio = audio.mean(axis=1)
        if sr != 16000:
            raise RuntimeError(f"Unexpected sample rate {sr} for {row['id']}")
        prediction = transcribe(model, processor, np.asarray(audio), sr)
        output.append({"index": index, "id": row["id"], "reference": row["text"],
                       "prediction": prediction, "reference_norm": normalize(row["text"]),
                       "prediction_norm": normalize(prediction)})
        if number % 10 == 0:
            print(f"{condition} {number}/{COUNT}", flush=True)
    references = [x["reference_norm"] for x in output]
    predictions = [x["prediction_norm"] for x in output]
    with (RESULTS / f"wav2vec2_{condition}_100.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(output[0]))
        writer.writeheader()
        writer.writerows(output)
    summary = {"status": "completed", "condition": condition, "dataset": str(dataset),
               "model": "facebook/wav2vec2-base-960h", "samples": len(output), "batch_size": 1,
               "wer": wer(references, predictions), "exact_sentences": sum(a == b for a, b in zip(references, predictions)),
               "physical_gpu": int(GPU_PHYSICAL), "pytorch_memory_fraction_limit": MEMORY_FRACTION,
               "torch_peak_allocated_mib": round(torch.cuda.max_memory_allocated(0) / 2**20, 1),
               "torch_peak_reserved_mib": round(torch.cuda.max_memory_reserved(0) / 2**20, 1),
               "elapsed_seconds": round(time.monotonic() - started, 2), "finished_utc": datetime.now(timezone.utc).isoformat()}
    (RESULTS / f"wav2vec2_{condition}_100_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("SUMMARY", json.dumps(summary), flush=True)
    return summary


def main():
    if os.environ.get("CUDA_VISIBLE_DEVICES") != GPU_PHYSICAL:
        raise RuntimeError("Refusing to run without CUDA_VISIBLE_DEVICES=8")
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expected exactly one visible GPU")
    torch.cuda.set_per_process_memory_fraction(MEMORY_FRACTION, device=0)
    RESULTS.mkdir(parents=True, exist_ok=True)
    processor = AutoProcessor.from_pretrained(MODEL, local_files_only=True)
    model = AutoModelForCTC.from_pretrained(MODEL, local_files_only=True).to("cuda:0").eval()
    summaries = [evaluate(model, processor, condition, dataset) for condition, dataset in CONDITIONS.items()]
    print("ALL_RESULTS", json.dumps(summaries), flush=True)


if __name__ == "__main__":
    main()
