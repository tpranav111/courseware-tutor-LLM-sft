from __future__ import annotations

from pathlib import Path

import evaluate
import torch
import typer
from datasets import load_dataset
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from edu_tutor.config import load_train
from edu_tutor.logging import setup_logging

app = typer.Typer(add_completion=False)


@app.command()
def main(
    config: str = typer.Option(..., help="Path to configs/train.yaml"),
    max_samples: int = typer.Option(50, help="Max samples to evaluate"),
) -> None:
    cfg = load_train(config)
    logger = setup_logging()

    data_path = cfg.data_paths["chat_dataset_jsonl"]
    if not Path(data_path).exists():
        raise FileNotFoundError(f"Missing dataset: {data_path}")
    dataset = load_dataset("json", data_files=data_path, split="train").select(
        range(min(max_samples, 1000000))
    )

    tokenizer = AutoTokenizer.from_pretrained(cfg.tokenizer_name, use_fast=True)
    model = AutoModelForCausalLM.from_pretrained(cfg.base_model, device_map="auto")
    model = PeftModel.from_pretrained(model, cfg.training.output_dir)
    model.eval()

    rouge = evaluate.load("rouge")
    predictions = []
    references = []

    for row in dataset:
        messages = row["messages"]
        user_msg = [m for m in messages if m["role"] == "user"][0]["content"]
        ref = [m for m in messages if m["role"] == "assistant"][0]["content"]

        if hasattr(tokenizer, "apply_chat_template"):
            prompt = tokenizer.apply_chat_template(
                messages[:-1], tokenize=False, add_generation_prompt=True
            )
        else:
            prompt = f"user: {user_msg}\nassistant:"

        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        with torch.no_grad():
            output = model.generate(
                **inputs, max_new_tokens=256, do_sample=False, eos_token_id=tokenizer.eos_token_id
            )
        text = tokenizer.decode(output[0], skip_special_tokens=True)
        pred = text.split("assistant:")[-1].strip()
        predictions.append(pred)
        references.append(ref)

    scores = rouge.compute(predictions=predictions, references=references)
    logger.info("ROUGE scores: %s", scores)


if __name__ == "__main__":
    app()
