from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, List

import torch
import typer
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline

from edu_tutor.config import load_train
from edu_tutor.io import read_jsonl, write_jsonl
from edu_tutor.logging import setup_logging

app = typer.Typer(add_completion=False)


def _prompt(chunk: str, n: int) -> str:
    return (
        "You are a precise course tutor. Create "
        f"{n} question-answer pairs from the course text below. "
        "Return a JSON list of objects with keys question and answer.\n\n"
        f"Course text:\n\"\"\"\n{chunk}\n\"\"\"\n\nJSON:"
    )


def _parse_pairs(text: str) -> List[Dict[str, str]]:
    text = text.strip()
    json_match = re.search(r"\[.*\]", text, re.DOTALL)
    if json_match:
        try:
            data = json.loads(json_match.group(0))
            pairs = []
            for item in data:
                q = str(item.get("question", "")).strip()
                a = str(item.get("answer", "")).strip()
                if q and a:
                    pairs.append({"question": q, "answer": a})
            if pairs:
                return pairs
        except json.JSONDecodeError:
            pass

    pairs = []
    parts = re.split(r"\bQ:\s*", text)
    for part in parts[1:]:
        q, _, rest = part.partition("\nA:")
        q = q.strip()
        a = rest.strip()
        if q and a:
            pairs.append({"question": q, "answer": a})
    return pairs


@app.command()
def main(
    config: str = typer.Option(..., help="Path to configs/train.yaml"),
    limit: int = typer.Option(0, help="Max number of chunks to process (0 = all)"),
    start: int = typer.Option(0, help="Number of chunks to skip from the corpus"),
    append: bool = typer.Option(False, help="Append to existing output file"),
) -> None:
    cfg = load_train(config)
    logger = setup_logging()
    if not cfg.synthetic_generation.enabled:
        logger.info("Synthetic generation disabled. Exiting.")
        return

    corpus_path = Path(cfg.data_paths["corpus_jsonl"])
    if not corpus_path.exists():
        raise FileNotFoundError(f"Missing corpus: {corpus_path}")
    out_path = Path(cfg.data_paths["synthetic_qa_jsonl"])

    tokenizer = AutoTokenizer.from_pretrained(cfg.synthetic_generation.model_name, use_fast=True)
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    model = AutoModelForCausalLM.from_pretrained(cfg.synthetic_generation.model_name, torch_dtype=dtype)
    device_map = "auto" if torch.cuda.is_available() else "cpu"
    gen = pipeline(
        "text-generation",
        model=model,
        tokenizer=tokenizer,
        device_map=device_map,
    )

    if append:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_f = out_path.open("a", encoding="utf-8")
    else:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_f = out_path.open("w", encoding="utf-8")

    processed = 0
    total_pairs = 0
    for i, row in enumerate(read_jsonl(corpus_path)):
        if i < start:
            continue
        if limit and processed >= limit:
            break
        chunk = row["text"]
        prompt = _prompt(chunk, cfg.synthetic_generation.num_questions_per_chunk)
        outputs = gen(
            prompt,
            max_new_tokens=cfg.synthetic_generation.max_new_tokens,
            temperature=cfg.synthetic_generation.temperature,
            top_p=cfg.synthetic_generation.top_p,
            do_sample=True,
            return_full_text=False,
        )
        text = outputs[0]["generated_text"]
        pairs = _parse_pairs(text)
        for pair in pairs:
            record = {
                "question": pair["question"],
                "answer": pair["answer"],
                "source_text": chunk,
            }
            out_f.write(json.dumps(record, ensure_ascii=True) + "\n")
            total_pairs += 1
        processed += 1
        if processed % 10 == 0:
            logger.info("Processed %d chunks; total pairs: %d", processed, total_pairs)

    out_f.close()
    logger.info("Wrote synthetic QA: %s (processed=%d, pairs=%d)", out_path, processed, total_pairs)


if __name__ == "__main__":
    app()
