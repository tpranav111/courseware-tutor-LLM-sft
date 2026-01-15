# Courseware Tutor SFT (No-API, Local)

This repo builds a production-grade supervised fine-tuning (SFT) pipeline for a
courseware tutoring chatbots. It focuses on:

- Downloading open educational resources (OER) from the web or Hugging Face datasets.
- Cleaning/chunking text into a course corpus.
- Generating synthetic tutor dialogs with a local open-weight model.
- Fine-tuning with QLoRA for low-cost training.

This is designed to run on a single GPU, but it is configurable for CPU or multi-GPU.

## What you get

- End-to-end local pipeline: data ingestion -> corpus -> synthetic QA -> chat dataset -> SFT -> eval.
- No paid APIs; uses open-weight models and open datasets.
- Resume-friendly generation and CPU-safe fallbacks.
- Simple CLI entry points for each stage.

## Requirements

- Python 3.10+
- Disk: 20+ GB recommended (HF model caches and datasets)
- RAM: 16+ GB recommended for CPU runs
- GPU optional; CPU runs are slower but supported

## Setup

1) Create a virtual env and install deps

```bash
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
```

2) (Optional) speed up HF downloads

```bash
pip install hf_xet
```

## Quickstart

1) Configure data sources

Edit `configs/sources.yaml` and add URLs or Hugging Face datasets you want to ingest.
Defaults include Wikibooks + Wikipedia for quick testing.

2) Download and prep corpus

```bash
python scripts/download_sources.py --config configs/sources.yaml
python scripts/prepare_corpus.py --config configs/sources.yaml
```

3) Generate synthetic tutor dialogs

```bash
python scripts/generate_qa.py --config configs/train.yaml
python scripts/build_chat_dataset.py --config configs/train.yaml
```

4) Train with QLoRA

```bash
python scripts/train_sft.py --config configs/train.yaml
```

5) Chat with the adapter

```bash
python scripts/chat.py --base-model Qwen/Qwen2.5-0.5B-Instruct --adapter artifacts/qlora_tutor
```

6) Evaluate responses

```bash
python scripts/eval_pipeline.py --dataset-path data/final/chat_dataset.jsonl --max-samples 50
```

You will need internet access for the first download of datasets and model weights.

## Configuration

### `configs/sources.yaml`

Defines what to ingest and how to chunk:

- `sources`: list of URL or HF datasets
- `corpus`: chunking controls
  - `min_chars`: discard tiny chunks
  - `max_chars`: max chunk size
  - `overlap`: overlap between chunks

HF dataset options:
- `hf_id`, `hf_config`, `split`
- `text_field`
- `max_rows` to limit size
- `streaming: true` for large datasets
- `trust_remote_code: true` if dataset requires it

### `configs/train.yaml`

Training and generation knobs:
- `base_model` and `tokenizer_name`
- `system_prompt` used for chat data
- `synthetic_generation` controls QA generation
- `training` controls QLoRA and training args
- `data_paths` for inputs/outputs

## Pipeline details

### 1) Download sources

`scripts/download_sources.py`

- URL sources: HTML/PDF/TXT are downloaded to `data/raw/<name>/`.
- HF datasets: stored as `dataset.jsonl` under `data/raw/<name>/`.

### 2) Prepare corpus

`scripts/prepare_corpus.py`

- Normalizes text, chunks by character length, writes JSONL to:
  - `data/corpus/corpus.jsonl`

### 3) Generate QA and build chat dataset

`scripts/generate_qa.py`

- Uses a local open-weight model to generate Q/A from each chunk.
- Supports resume to avoid CPU overload:

```bash
python scripts/generate_qa.py --config configs/train.yaml --start 0 --limit 20
python scripts/generate_qa.py --config configs/train.yaml --start 20 --limit 20 --append
```

`scripts/build_chat_dataset.py`

- Converts Q/A pairs to chat format with a system prompt.
- Output:
  - `data/final/chat_dataset.jsonl`

### 4) Train

`scripts/train_sft.py`

- QLoRA on GPU if available; CPU fallback is enabled (slower).
- Output adapters:
  - `artifacts/qlora_tutor`

### 5) Chat

`scripts/chat.py`

Features:
- `/reset`, `/system <text>`, `/save <path>`, `/exit`
- Works on CPU or GPU

### 6) Evaluate

`scripts/eval_pipeline.py`

- Generates predictions and computes ROUGE, Exact Match, and token F1.
- Outputs:
  - `artifacts/eval/predictions.jsonl`
  - `artifacts/eval/report.json`

## Where files are stored

- Raw sources: `data/raw/`
- Corpus: `data/corpus/corpus.jsonl`
- Synthetic QA: `data/synthetic/qa.jsonl`
- Chat dataset: `data/final/chat_dataset.jsonl`
- LoRA adapter: `artifacts/qlora_tutor`
- Eval outputs: `artifacts/eval/`
- Base model weights (HF cache):
  - `C:\Users\Pranav Thorat\.cache\huggingface\hub\models--Qwen--Qwen2.5-0.5B-Instruct`

## Troubleshooting

- High CPU usage during QA generation:
  - Reduce `max_new_tokens` and `num_questions_per_chunk` in `configs/train.yaml`.
  - Use `--limit` with smaller batches and resume with `--start` + `--append`.
- Slow downloads:
  - Install `hf_xet` or use smaller datasets / `max_rows`.
- ROUGE install error:
  - `pip install rouge_score absl-py nltk`

## Recommended base models

Open-weight instruct models perform best for tutoring style:
- Qwen2.5 0.5B/1.5B for CPU or low VRAM
- Mistral 7B Instruct
- Qwen2.5 7B Instruct
- Llama 3.1 8B Instruct

Start small and scale up only if needed.

## Notes on data licensing

Use only sources you have rights to train on. The pipeline supports:
- Open URLs (PDF/HTML/TXT) you specify.
- Public Hugging Face datasets (with their licenses).

Always review the license of each source before training.

## Project layout

- `configs/`: data sources and training configs.
- `scripts/`: CLI entry points.
- `src/edu_tutor/`: shared library code.
- `data/`: downloaded and processed data (gitignored).
- `artifacts/`: trained adapters and metrics (gitignored).

## Security and privacy

If you have private course material, do not upload it to third parties.
This pipeline is local-first and can run offline once data is downloaded.
