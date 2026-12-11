"""Run a bounded, one-at-a-time Whisper baseline on LibriSpeech test-clean."""

import csv
import io
import json
import os
import random
import re
import subprocess
import threading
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
DATA = ROOT / "0000.parquet"
RESULTS = ROOT / "results"
SEED = 42
COUNT = 100
GPU_PHYSICAL = "5"
MIN_START_FREE_MIB = 7168
MIN_CONTINUE_FREE_MIB = 4096
PYTORCH_MEMORY_FRACTION = 0.12


def now_utc():
    return datetime.now(timezone.utc).isoformat()


def gpu_free_mib():
    output = subprocess.check_output(
        [
            "nvidia-smi", "-i", GPU_PHYSICAL,
            "--query-gpu=memory.free", "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    return int(output.strip().splitlines()[0])


def process_gpu_mib(pid):
    output = subprocess.check_output(
        [
            "nvidia-smi", "--query-compute-apps=pid,used_gpu_memory",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    for line in output.splitlines():
        fields = [part.strip() for part in line.split(",")]
        if len(fields) == 2 and fields[0] == str(pid) and fields[1].isdigit():
            return int(fields[1])
    return 0


class ProcessMemoryMonitor(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True)
        self.stop_event = threading.Event()
        self.peak_mib = 0

    def run(self):
        while not self.stop_event.is_set():
            try:
                self.peak_mib = max(self.peak_mib, process_gpu_mib(os.getpid()))
            except (OSError, subprocess.CalledProcessError):
                pass
            self.stop_event.wait(0.5)

    def stop(self):
        self.stop_event.set()
        self.join(timeout=3)


def normalize(text):
    return " ".join(re.sub(r"[^a-z0-9\s]", "", text.lower()).split())


def read_selected_rows():
    parquet = pq.ParquetFile(DATA)
    eligible = []
    for index, row in enumerate_parquet_rows(parquet):
        duration = sf.info(io.BytesIO(row["audio"]["bytes"])).duration
        if 1.0 <= duration <= 25.0:
            eligible.append((index, row["id"], duration))
    if len(eligible) < COUNT:
        raise RuntimeError(f"Only {len(eligible)} eligible samples")

    chosen = random.Random(SEED).sample(eligible, COUNT)
    by_index = {index: (sample_id, duration) for index, sample_id, duration in chosen}
    rows = []
    for index, row in enumerate_parquet_rows(pq.ParquetFile(DATA)):
        if index in by_index:
            rows.append((index, by_index[index][1], row))
    return len(eligible), rows


def enumerate_parquet_rows(parquet):
    index = 0
    for batch in parquet.iter_batches(batch_size=64, columns=["audio", "text", "id"]):
        for row in batch.to_pylist():
            yield index, row
            index += 1


def write_results(rows, summary, manifest):
    RESULTS.mkdir(parents=True, exist_ok=True)
    with (RESULTS / "whisper_clean_100.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=["index", "id", "duration_s", "reference", "prediction", "reference_norm", "prediction_norm"],
        )
        writer.writeheader()
        writer.writerows(rows)
    (RESULTS / "whisper_clean_100_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (RESULTS / "whisper_clean_100_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def main():
    if os.environ.get("CUDA_VISIBLE_DEVICES") != GPU_PHYSICAL:
        raise RuntimeError("Refusing to run without CUDA_VISIBLE_DEVICES=5")
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expected exactly one visible GPU")
    free_before = gpu_free_mib()
    if free_before < MIN_START_FREE_MIB:
        raise RuntimeError(f"GPU 5 has only {free_before} MiB free; need at least {MIN_START_FREE_MIB}")

    torch.cuda.set_per_process_memory_fraction(PYTORCH_MEMORY_FRACTION, device=0)
    eligible_count, selected = read_selected_rows()
    manifest = {
        "dataset": "LibriSpeech test-clean",
        "seed": SEED,
        "selection": "uniform random sample among clips with duration 1-25 seconds",
        "eligible_count": eligible_count,
        "samples": [
            {"index": index, "id": row["id"], "duration_s": round(duration, 3)}
            for index, duration, row in selected
        ],
    }
    print(f"PRECHECK gpu={GPU_PHYSICAL} free_mib={free_before} eligible={eligible_count} selected={len(selected)}", flush=True)

    monitor = ProcessMemoryMonitor()
    monitor.start()
    started = now_utc()
    start_time = time.monotonic()
    output_rows = []
    status = "completed"
    error = None
    try:
        asr = pipeline("automatic-speech-recognition", model=str(ROOT), device=0)
        for number, (index, duration, row) in enumerate(selected, start=1):
            free_now = gpu_free_mib()
            if free_now < MIN_CONTINUE_FREE_MIB:
                raise RuntimeError(f"Stopped to protect shared GPU: only {free_now} MiB free")
            audio, sr = sf.read(io.BytesIO(row["audio"]["bytes"]), dtype="float32")
            if audio.ndim == 2:
                audio = audio.mean(axis=1)
            if sr != 16000:
                raise RuntimeError(f"Unexpected sample rate {sr} for {row['id']}")
            with torch.inference_mode():
                prediction = asr({"raw": np.asarray(audio), "sampling_rate": sr})["text"]
            output_rows.append({
                "index": index,
                "id": row["id"],
                "duration_s": round(duration, 3),
                "reference": row["text"],
                "prediction": prediction,
                "reference_norm": normalize(row["text"]),
                "prediction_norm": normalize(prediction),
            })
            if number % 10 == 0:
                print(f"PROGRESS {number}/{COUNT} free_mib={gpu_free_mib()} process_peak_mib={monitor.peak_mib}", flush=True)
    except Exception as exc:
        status = "stopped"
        error = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        monitor.stop()
        references = [row["reference_norm"] for row in output_rows]
        predictions = [row["prediction_norm"] for row in output_rows]
        summary = {
            "status": status,
            "error": error,
            "started_utc": started,
            "finished_utc": now_utc(),
            "elapsed_seconds": round(time.monotonic() - start_time, 2),
            "model": "openai/whisper-tiny.en",
            "dataset": "LibriSpeech test-clean",
            "selection_seed": SEED,
            "samples_requested": COUNT,
            "samples_completed": len(output_rows),
            "batch_size": 1,
            "wer": wer(references, predictions) if references else None,
            "normalization": "lowercase; remove non-alphanumeric characters except whitespace; collapse whitespace",
            "physical_gpu": int(GPU_PHYSICAL),
            "pytorch_memory_fraction_limit": PYTORCH_MEMORY_FRACTION,
            "gpu_free_before_mib": free_before,
            "gpu_free_after_mib": gpu_free_mib(),
            "process_peak_nvidia_smi_mib": monitor.peak_mib,
            "torch_peak_allocated_mib": round(torch.cuda.max_memory_allocated(0) / 2**20, 1),
            "torch_peak_reserved_mib": round(torch.cuda.max_memory_reserved(0) / 2**20, 1),
        }
        write_results(output_rows, summary, manifest)
        print("SUMMARY", json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
