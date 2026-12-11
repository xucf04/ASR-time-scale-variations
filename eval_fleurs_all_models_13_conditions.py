"""Evaluate clean FLEURS plus 12 perturbation sets with three local ASR models.

Choose one GPU only at execution time through CUDA_VISIBLE_DEVICES.  The script
uses the same saved 100-example manifest for every model and condition.
"""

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
from transformers import AutoModelForCTC, AutoProcessor, pipeline


ROOT = Path("/home/cfxu/yuyinfenxi")
SOURCE = ROOT / "fleurs_en_us_test.parquet"
DERIVED = ROOT / "derived" / "fleurs_en_us"
RESULTS = ROOT / "results" / "fleurs_en_us"
MANIFEST = RESULTS / "evaluation_manifest_100.json"
COUNT = 100
SEED = 42
MEMORY_FRACTION = 0.12
GPU = os.environ.get("CUDA_VISIBLE_DEVICES", "")
MODELS = {
    "whisper_tiny_en": {"kind": "whisper", "path": ROOT, "label": "openai/whisper-tiny.en"},
    "wav2vec2_base_960h": {"kind": "ctc", "path": ROOT / "model2", "label": "facebook/wav2vec2-base-960h"},
    "hubert_large_ls960_ft": {"kind": "ctc", "path": ROOT / "model3", "label": "facebook/hubert-large-ls960-ft"},
}
CONDITIONS = {
    "clean": SOURCE,
    "random_1x300ms_rate150": DERIVED / "random_stretch_1x300ms_rate150_fleurs_en_us_test.parquet",
    "boundary_1x300ms_rate150": DERIVED / "boundary_stretch_1x300ms_rate150_fleurs_en_us_test.parquet",
    "random_1x300ms_rate200": DERIVED / "random_stretch_1x300ms_rate200_fleurs_en_us_test.parquet",
    "boundary_1x300ms_rate200": DERIVED / "boundary_stretch_1x300ms_rate200_fleurs_en_us_test.parquet",
    "random_3x300ms_rate150": DERIVED / "random_stretch_3x300ms_rate150_fleurs_en_us_test.parquet",
    "boundary_3x300ms_rate150": DERIVED / "boundary_stretch_3x300ms_rate150_fleurs_en_us_test.parquet",
    "random_3x300ms_rate200": DERIVED / "random_stretch_3x300ms_rate200_fleurs_en_us_test.parquet",
    "boundary_3x300ms_rate200": DERIVED / "boundary_stretch_3x300ms_rate200_fleurs_en_us_test.parquet",
    "random_5x300ms_rate150": DERIVED / "random_stretch_5x300ms_rate150_fleurs_en_us_test.parquet",
    "boundary_5x300ms_rate150": DERIVED / "boundary_stretch_5x300ms_rate150_fleurs_en_us_test.parquet",
    "random_5x300ms_rate200": DERIVED / "random_stretch_5x300ms_rate200_fleurs_en_us_test.parquet",
    "boundary_5x300ms_rate200": DERIVED / "boundary_stretch_5x300ms_rate200_fleurs_en_us_test.parquet",
}


def normalize(text):
    return " ".join(re.sub(r"[^a-z0-9\s]", "", text.lower()).split())


def load_manifest():
    if MANIFEST.exists():
        manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
        if manifest.get("source") != str(SOURCE) or len(manifest.get("samples", [])) != COUNT:
            raise RuntimeError(f"Invalid manifest: {MANIFEST}")
        return manifest
    parquet = pq.ParquetFile(SOURCE)
    total = parquet.metadata.num_rows
    if total < COUNT:
        raise RuntimeError(f"Only {total} source rows, expected at least {COUNT}")
    chosen = set(np.random.default_rng(SEED).choice(total, size=COUNT, replace=False).tolist())
    samples, index = [], 0
    for batch in parquet.iter_batches(batch_size=128, columns=["id"]):
        for row in batch.to_pylist():
            if index in chosen:
                samples.append({"index": index, "id": row["id"]})
            index += 1
    samples.sort(key=lambda x: x["index"])
    manifest = {"source": str(SOURCE), "seed": SEED, "count": COUNT, "samples": samples}
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def selected_rows(path, manifest):
    expected = {item["index"]: item["id"] for item in manifest["samples"]}
    rows, index = [], 0
    for batch in pq.ParquetFile(path).iter_batches(batch_size=64, columns=["id", "audio", "transcription"]):
        for row in batch.to_pylist():
            if index in expected:
                if row["id"] != expected[index]:
                    raise RuntimeError(f"Manifest mismatch in {path.name} at row {index}")
                rows.append((index, row))
            index += 1
    if len(rows) != COUNT:
        raise RuntimeError(f"Found {len(rows)} of {COUNT} manifest samples in {path}")
    return rows


def load_model(config):
    if config["kind"] == "whisper":
        return pipeline("automatic-speech-recognition", model=str(config["path"]), device=0)
    processor = AutoProcessor.from_pretrained(config["path"], local_files_only=True)
    model = AutoModelForCTC.from_pretrained(config["path"], local_files_only=True).to("cuda:0").eval()
    return model, processor


def transcribe(loaded, kind, audio, sr):
    if kind == "whisper":
        with torch.inference_mode():
            return loaded({"raw": np.asarray(audio), "sampling_rate": sr})["text"]
    model, processor = loaded
    inputs = processor(audio, sampling_rate=sr, return_tensors="pt")
    with torch.inference_mode():
        logits = model(inputs.input_values.to("cuda:0")).logits
    return processor.batch_decode(torch.argmax(logits, dim=-1))[0]


def evaluate(loaded, model_key, config, condition, dataset, manifest):
    started, output = time.monotonic(), []
    for number, (index, row) in enumerate(selected_rows(dataset, manifest), start=1):
        audio, sr = sf.read(io.BytesIO(row["audio"]["bytes"]), dtype="float32")
        if audio.ndim == 2:
            audio = audio.mean(axis=1)
        if sr != 16000:
            raise RuntimeError(f"Unexpected sample rate {sr} for source id {row['id']}")
        prediction = transcribe(loaded, config["kind"], audio, sr)
        output.append({"index": index, "id": row["id"], "reference": row["transcription"], "prediction": prediction,
                       "reference_norm": normalize(row["transcription"]), "prediction_norm": normalize(prediction)})
        if number % 10 == 0:
            print(f"{model_key} {condition} {number}/{COUNT}", flush=True)
    references = [x["reference_norm"] for x in output]
    predictions = [x["prediction_norm"] for x in output]
    target = RESULTS / model_key
    target.mkdir(parents=True, exist_ok=True)
    with (target / f"{condition}_100.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(output[0]))
        writer.writeheader()
        writer.writerows(output)
    summary = {"status": "completed", "model": config["label"], "condition": condition, "dataset": str(dataset),
               "samples": len(output), "batch_size": 1, "wer": wer(references, predictions),
               "exact_sentences": sum(a == b for a, b in zip(references, predictions)),
               "physical_gpu": int(GPU), "pytorch_memory_fraction_limit": MEMORY_FRACTION,
               "torch_peak_allocated_mib": round(torch.cuda.max_memory_allocated(0) / 2**20, 1),
               "torch_peak_reserved_mib": round(torch.cuda.max_memory_reserved(0) / 2**20, 1),
               "elapsed_seconds": round(time.monotonic() - started, 2), "finished_utc": datetime.now(timezone.utc).isoformat()}
    (target / f"{condition}_100_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("SUMMARY", json.dumps(summary), flush=True)
    return summary


def main():
    if not GPU or not GPU.isdigit():
        raise RuntimeError("Set one physical GPU at execution time, e.g. CUDA_VISIBLE_DEVICES=8")
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expected exactly one visible GPU")
    missing = [str(path) for path in CONDITIONS.values() if not path.exists()]
    if missing:
        raise FileNotFoundError("Generate all FLEURS perturbation datasets first:\n" + "\n".join(missing))
    torch.cuda.set_per_process_memory_fraction(MEMORY_FRACTION, device=0)
    manifest = load_manifest()
    all_results = {}
    for model_key, config in MODELS.items():
        torch.cuda.reset_peak_memory_stats(0)
        loaded = load_model(config)
        all_results[model_key] = [evaluate(loaded, model_key, config, condition, dataset, manifest)
                                  for condition, dataset in CONDITIONS.items()]
        del loaded
        torch.cuda.empty_cache()
    print("ALL_RESULTS", json.dumps(all_results), flush=True)


if __name__ == "__main__":
    main()
