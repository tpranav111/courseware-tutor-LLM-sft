from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Iterable

import requests
import typer
from datasets import load_dataset
from itertools import islice
from pypdf import PdfReader
from trafilatura import extract

from edu_tutor.config import load_sources
from edu_tutor.io import ensure_dir
from edu_tutor.logging import setup_logging

app = typer.Typer(add_completion=False)


def _download(url: str, out_path: Path) -> None:
    if out_path.exists():
        return
    out_path.parent.mkdir(parents=True, exist_ok=True)
    headers = {"User-Agent": "edu-tutor-sft/1.0"}
    with requests.get(url, stream=True, timeout=60, headers=headers) as r:
        r.raise_for_status()
        with out_path.open("wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)


def _extract_pdf_text(pdf_path: Path) -> str:
    reader = PdfReader(str(pdf_path))
    parts = []
    for page in reader.pages:
        parts.append(page.extract_text() or "")
    return "\n".join(parts).strip()


def _save_text(text: str, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(text, encoding="utf-8")


def _save_jsonl(path: Path, records: Iterable[Dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=True) + "\n")


@app.command()
def main(config: str = typer.Option(..., help="Path to configs/sources.yaml")) -> None:
    cfg = load_sources(config)
    logger = setup_logging()
    data_root = Path(cfg.data_root)

    for src in cfg.sources:
        logger.info("Processing source: %s", src.name)
        src_dir = ensure_dir(data_root / "raw" / src.name)

        if src.type == "url":
            if not src.url or not src.format:
                raise ValueError(f"Missing url/format for source {src.name}")
            raw_path = src_dir / f"source.{src.format}"
            _download(src.url, raw_path)
            if src.format.lower() == "pdf":
                text = _extract_pdf_text(raw_path)
                _save_text(text, src_dir / "text.txt")
            elif src.format.lower() in {"html", "htm"}:
                html = raw_path.read_text(encoding="utf-8", errors="ignore")
                text = extract(html, include_comments=False, include_tables=False) or ""
                _save_text(text, src_dir / "text.txt")
            elif src.format.lower() in {"txt", "text"}:
                text = raw_path.read_text(encoding="utf-8", errors="ignore")
                _save_text(text, src_dir / "text.txt")
            else:
                raise ValueError(f"Unsupported format: {src.format}")

        elif src.type == "hf_dataset":
            if not src.hf_id:
                raise ValueError(f"Missing hf_id for source {src.name}")
            split = src.split or "train"
            jsonl_path = src_dir / "dataset.jsonl"
            if not jsonl_path.exists():
                ds = load_dataset(
                    src.hf_id,
                    src.hf_config,
                    split=split,
                    streaming=bool(src.streaming),
                    trust_remote_code=bool(src.trust_remote_code),
                )
                text_field = src.text_field or "text"
                if src.streaming:
                    iterator = (row for row in ds if row.get(text_field))
                    if src.max_rows:
                        iterator = islice(iterator, src.max_rows)
                    records = ({"text": row[text_field]} for row in iterator)
                    _save_jsonl(jsonl_path, records)
                else:
                    if src.max_rows:
                        ds = ds.select(range(min(src.max_rows, len(ds))))
                    records = ({"text": row[text_field]} for row in ds if row.get(text_field))
                    _save_jsonl(jsonl_path, records)
        else:
            raise ValueError(f"Unsupported source type: {src.type}")

    logger.info("Done.")


if __name__ == "__main__":
    app()
