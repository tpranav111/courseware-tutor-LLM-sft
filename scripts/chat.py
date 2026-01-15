from __future__ import annotations

import json
from pathlib import Path
from typing import List, Dict

import torch
import typer
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from edu_tutor.logging import setup_logging

app = typer.Typer(add_completion=False)


def _load_system_prompt(path: Path | None, fallback: str) -> str:
    if path is None:
        return fallback
    return path.read_text(encoding="utf-8").strip() or fallback


def _format_prompt(tokenizer, messages: List[Dict[str, str]]) -> str:
    if hasattr(tokenizer, "apply_chat_template"):
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return "\n".join(f"{m['role']}: {m['content']}" for m in messages) + "\nassistant:"


def _save_history(path: Path, messages: List[Dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(messages, f, ensure_ascii=True, indent=2)


@app.command()
def main(
    base_model: str = typer.Option("Qwen/Qwen2.5-0.5B-Instruct", help="Base model ID"),
    adapter: str = typer.Option("artifacts/qlora_tutor", help="LoRA adapter path"),
    system_prompt: str = typer.Option(
        "You are a helpful tutor. Teach clearly, step by step, and ask clarifying questions when needed.",
        help="Default system prompt",
    ),
    system_prompt_file: Path | None = typer.Option(None, help="Optional system prompt file"),
    max_new_tokens: int = typer.Option(256, help="Max tokens per reply"),
    temperature: float = typer.Option(0.7, help="Sampling temperature"),
    top_p: float = typer.Option(0.9, help="Top-p sampling"),
    device: str = typer.Option("auto", help="Device map: auto/cpu/cuda"),
    seed: int = typer.Option(42, help="Random seed"),
    save_path: Path | None = typer.Option(None, help="Save chat history JSON"),
) -> None:
    logger = setup_logging()
    torch.manual_seed(seed)

    sys_prompt = _load_system_prompt(system_prompt_file, system_prompt)
    logger.info("Loading base model: %s", base_model)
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

    messages: List[Dict[str, str]] = [{"role": "system", "content": sys_prompt}]

    typer.echo("Tutor chat ready. Commands: /reset, /system <text>, /save <path>, /exit")
    while True:
        user_text = typer.prompt("You", prompt_suffix=": ").strip()
        if not user_text:
            continue
        if user_text.lower() in {"/exit", "/quit"}:
            break
        if user_text.startswith("/reset"):
            messages = [{"role": "system", "content": sys_prompt}]
            typer.echo("Session reset.")
            continue
        if user_text.startswith("/system "):
            sys_prompt = user_text[len("/system ") :].strip()
            messages = [{"role": "system", "content": sys_prompt}]
            typer.echo("System prompt updated and session reset.")
            continue
        if user_text.startswith("/save"):
            parts = user_text.split(maxsplit=1)
            if len(parts) == 2:
                save_path = Path(parts[1].strip())
            if save_path is None:
                typer.echo("Provide a path: /save data/chat_history.json")
            else:
                _save_history(save_path, messages)
                typer.echo(f"Saved to {save_path}")
            continue

        messages.append({"role": "user", "content": user_text})
        prompt = _format_prompt(tokenizer, messages)
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        with torch.no_grad():
            output = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=temperature,
                top_p=top_p,
                eos_token_id=tokenizer.eos_token_id,
            )
        text = tokenizer.decode(output[0], skip_special_tokens=True)
        reply = text.split("assistant:")[-1].strip()
        messages.append({"role": "assistant", "content": reply})
        typer.echo(f"Tutor: {reply}")

    if save_path is not None:
        _save_history(save_path, messages)
        logger.info("Saved chat history to %s", save_path)


if __name__ == "__main__":
    app()
