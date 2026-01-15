from __future__ import annotations

from pathlib import Path

import torch
import typer
from datasets import load_dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, TrainingArguments, set_seed
from trl import SFTConfig, SFTTrainer

from edu_tutor.config import load_train
from edu_tutor.logging import setup_logging

app = typer.Typer(add_completion=False)


@app.command()
def main(config: str = typer.Option(..., help="Path to configs/train.yaml")) -> None:
    cfg = load_train(config)
    logger = setup_logging()
    set_seed(cfg.seed)

    data_path = cfg.data_paths["chat_dataset_jsonl"]
    if not Path(data_path).exists():
        raise FileNotFoundError(f"Missing dataset: {data_path}")
    dataset = load_dataset("json", data_files=data_path, split="train")

    tokenizer = AutoTokenizer.from_pretrained(cfg.tokenizer_name, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    use_cuda = torch.cuda.is_available()
    if use_cuda:
        compute_dtype = torch.bfloat16 if cfg.training.bf16 else torch.float16
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=compute_dtype,
        )
        model = AutoModelForCausalLM.from_pretrained(
            cfg.base_model,
            quantization_config=bnb_config,
            device_map="auto",
        )
    else:
        logger.warning("CUDA not available; loading model on CPU without 4-bit quantization.")
        model = AutoModelForCausalLM.from_pretrained(
            cfg.base_model,
            device_map="cpu",
        )

    def format_chat(example):
        messages = example["messages"]
        if hasattr(tokenizer, "apply_chat_template"):
            return tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=False
            )
        return "\n".join(f"{m['role']}: {m['content']}" for m in messages)

    peft_config = LoraConfig(
        r=cfg.training.lora_r,
        lora_alpha=cfg.training.lora_alpha,
        lora_dropout=cfg.training.lora_dropout,
        target_modules=cfg.training.target_modules,
        bias="none",
        task_type="CAUSAL_LM",
    )

    training_args = SFTConfig(
        output_dir=cfg.training.output_dir,
        num_train_epochs=cfg.training.num_train_epochs,
        per_device_train_batch_size=cfg.training.per_device_train_batch_size,
        gradient_accumulation_steps=cfg.training.gradient_accumulation_steps,
        learning_rate=cfg.training.learning_rate,
        warmup_ratio=cfg.training.warmup_ratio,
        weight_decay=cfg.training.weight_decay,
        logging_steps=cfg.training.logging_steps,
        save_steps=cfg.training.save_steps,
        eval_steps=cfg.training.eval_steps,
        eval_strategy="no",
        bf16=cfg.training.bf16 if use_cuda else False,
        fp16=cfg.training.fp16 if use_cuda else False,
        gradient_checkpointing=cfg.training.gradient_checkpointing if use_cuda else False,
        report_to="none",
        max_seq_length=cfg.max_seq_len,
    )

    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=dataset,
        peft_config=peft_config,
        formatting_func=format_chat,
        args=training_args,
    )

    logger.info("Starting training...")
    trainer.train()
    trainer.save_model(cfg.training.output_dir)
    logger.info("Saved adapter to %s", cfg.training.output_dir)


if __name__ == "__main__":
    app()
