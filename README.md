# ASR time-scale variations

Code for a course experiment on local time-scale modification of speech. It compares random segment selection with an acoustic-boundary strategy on Whisper Tiny.en, Wav2Vec2 Base, and HuBERT Large. The experiments use LibriSpeech test-clean and FLEURS en_us/test, with 1, 3, or 5 modified 300 ms segments and time-stretch rates of 1.5 or 2.0. Earlier pilot scripts for other lengths and rates are also retained.

Only source code is included. Audio datasets, generated audio, model weights, transcripts, metrics, and archives are excluded.

## Setup

Install the Python dependencies in `requirements.txt`. Download these model checkpoints separately:

- `openai/whisper-tiny.en`
- `facebook/wav2vec2-base-960h`
- `facebook/hubert-large-ls960-ft`

The scripts currently use the experiment server path `/home/cfxu/yuyinfenxi` as `ROOT`. Change that constant and the corresponding input/model paths before running them elsewhere. The original experiment used `0000.parquet` for LibriSpeech test-clean, `fleurs_en_us_test.parquet` for FLEURS, and local model directories `model2` and `model3`. Keep model assets and generated files outside version control.

## Main scripts

- `generate_single_300ms_high_rates.py`, `generate_3x300ms_high_rates.py`, `generate_5x300ms_high_rates.py`: create LibriSpeech perturbation datasets.
- `generate_fleurs_12_perturbations.py`: create the 12 FLEURS perturbation datasets.
- `whisper_rate150_rate200_eval.py`, `whisper_3x300ms_high_rates_eval.py`, `whisper_5x300ms_high_rates_eval.py`: evaluate Whisper on LibriSpeech.
- `wav2vec2_12_conditions_eval.py`, `wav2vec2_clean_eval.py`, `hubert_13_conditions_eval.py`: evaluate the CTC models on LibriSpeech.
- `eval_fleurs_all_models_13_conditions.py`: evaluate all three models on clean FLEURS and 12 perturbed conditions.

Dataset generation is CPU-only. GPU evaluation scripts use `CUDA_VISIBLE_DEVICES`; select a GPU explicitly and respect other users on shared servers.
