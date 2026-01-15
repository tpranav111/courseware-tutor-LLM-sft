from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, List

import evaluate
import torch
import typer
from datasets import load_dataset
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from edu_tutor.logging import setup_logging

app = typer.Typer(add_completion=False)


_punct = re.compile(r"[^\w\s]")


def _normalize(text: str) -> str:
    text = text.lower().strip()
    text = _punct.sub("", text)
    text = re.sub(r"\s+", " ", text)
    return text


def _token_f1(pred: str, ref: str) -> float:
    pred_tokens = _normalize(pred).split()
    ref_tokens = _normalize(ref).split()
    if not pred_tokens and not ref_tokens:
        return 1.0
    if not pred_tokens or not ref_tokens:
        return 0.0
    common = {}
    for tok in pred_tokens:
        common[tok] = common.get(tok, 0) + 1
    overlap = 0
    for tok in ref_tokens:
        if common.get(tok, 0) > 0:
            common[tok] -= 1
            overlap += 1
    if overlap == 0:
        return 0.0
    precision = overlap / len(pred_tokens)
    recall = overlap / len(ref_tokens)
    return 2 * precision * recall / (precision + recall)


def _format_prompt(tokenizer, messages: List[Dict[str, str]]) -> str:
    if hasattr(tokenizer, "apply_chat_template"):
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return "\n".join(f"{m['role']}: {m['content']}" for m in messages) + "\nassistant:"


@app.command()
def main(
    dataset_path: Path = typer.Option(Path("data/final/chat_dataset.jsonl"), help="Chat dataset JSONL"),
    base_model: str = typer.Option("Qwen/Qwen2.5-0.5B-Instruct", help="Base model ID"),
    adapter: str = typer.Option("artifacts/qlora_tutor", help="LoRA adapter path"),
    max_samples: int = typer.Option(50, help="Max samples to evaluate"),
    max_new_tokens: int = typer.Option(256, help="Max tokens per reply"),
    output_dir: Path = typer.Option(Path("artifacts/eval"), help="Output directory for reports"),
    device: str = typer.Option("auto", help="Device map: auto/cpu/cuda"),
    seed: int = typer.Option(42, help="Random seed"),
) -> None:
    logger = setup_logging()
    torch.manual_seed(seed)

    if not dataset_path.exists():
        raise FileNotFoundError(f"Missing dataset: {dataset_path}")

    output_dir.mkdir(parents=True, exist_ok=True)
    preds_path = output_dir / "predictions.jsonl"
    report_path = output_dir / "report.json"

    logger.info("Loading dataset: %s", dataset_path)
    dataset = load_dataset("json", data_files=str(dataset_path), split="train")
    if max_samples > 0:
        dataset = dataset.select(range(min(max_samples, len(dataset))))

    tokenizer = AutoTokenizer.from_pretrained(base_model, use_fast=True)
    use_cuda = torch.cuda.is_available()
    resolved_device = device
    if device == "auto" and not use_cuda:
        resolved_device = "cpu"
    if resolved_device == "cpu":
        model = AutoModelForCausalLM.from_pretrained(base_model, device_map=None)
    else:
        model = AutoModelForCausalLM.from_pretrained(base_model, device_map=resolved_device)
    model = PeftModel.from_pretrained(model, adapter)
    model.eval()

    rouge = evaluate.load("rouge")
    predictions = []
    references = []
    f1_scores = []
    em_scores = []
    lengths = []

    with preds_path.open("w", encoding="utf-8") as f:
        for row in dataset:
            messages = row["messages"]
            user_msg = [m for m in messages if m["role"] == "user"][0]["content"]
            ref = [m for m in messages if m["role"] == "assistant"][0]["content"]
            prompt = _format_prompt(tokenizer, messages[:-1])
            inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
            with torch.no_grad():
                output = model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    eos_token_id=tokenizer.eos_token_id,
                )
            text = tokenizer.decode(output[0], skip_special_tokens=True)
            pred = text.split("assistant:")[-1].strip()

            predictions.append(pred)
            references.append(ref)
            f1 = _token_f1(pred, ref)
            em = 1.0 if _normalize(pred) == _normalize(ref) else 0.0
            f1_scores.append(f1)
            em_scores.append(em)
            lengths.append(len(pred.split()))

            f.write(
                json.dumps(
                    {"question": user_msg, "prediction": pred, "reference": ref},
                    ensure_ascii=True,
                )
                + "\n"
            )

    rouge_scores = rouge.compute(predictions=predictions, references=references)
    report = {
        "samples": len(predictions),
        "rouge": rouge_scores,
        "exact_match": sum(em_scores) / len(em_scores) if em_scores else 0.0,
        "token_f1": sum(f1_scores) / len(f1_scores) if f1_scores else 0.0,
        "avg_pred_tokens": sum(lengths) / len(lengths) if lengths else 0.0,
    }
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    logger.info("Wrote predictions: %s", preds_path)
    logger.info("Wrote report: %s", report_path)


if __name__ == "__main__":
    app()
