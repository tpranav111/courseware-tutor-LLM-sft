from __future__ import annotations

from pathlib import Path

import typer

from edu_tutor.config import load_train
from edu_tutor.io import read_jsonl, write_jsonl
from edu_tutor.logging import setup_logging

app = typer.Typer(add_completion=False)


@app.command()
def main(config: str = typer.Option(..., help="Path to configs/train.yaml")) -> None:
    cfg = load_train(config)
    logger = setup_logging()
    qa_path = Path(cfg.data_paths["synthetic_qa_jsonl"])
    if not qa_path.exists():
        raise FileNotFoundError(f"Missing QA data: {qa_path}")
    out_path = Path(cfg.data_paths["chat_dataset_jsonl"])

    records = []
    for row in read_jsonl(qa_path):
        question = row["question"].strip()
        answer = row["answer"].strip()
        if not question or not answer:
            continue
        records.append(
            {
                "messages": [
                    {"role": "system", "content": cfg.system_prompt.strip()},
                    {"role": "user", "content": question},
                    {"role": "assistant", "content": answer},
                ]
            }
        )

    write_jsonl(out_path, records)
    logger.info("Wrote chat dataset: %s (%d samples)", out_path, len(records))


if __name__ == "__main__":
    app()
