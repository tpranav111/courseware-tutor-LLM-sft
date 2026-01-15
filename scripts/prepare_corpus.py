from __future__ import annotations

from pathlib import Path
from typing import Iterable, Iterator

import typer

from edu_tutor.config import load_sources
import json

from edu_tutor.io import read_jsonl
from edu_tutor.logging import setup_logging
from edu_tutor.text import chunk_text, normalize_text

app = typer.Typer(add_completion=False)


def _iter_texts(raw_dir: Path) -> Iterator[str]:
    txt_path = raw_dir / "text.txt"
    if txt_path.exists():
        yield txt_path.read_text(encoding="utf-8", errors="ignore")

    jsonl_path = raw_dir / "dataset.jsonl"
    if jsonl_path.exists():
        for row in read_jsonl(jsonl_path):
            text = row.get("text")
            if text:
                yield text


def _chunks_for_source(texts: Iterable[str], max_chars: int, overlap: int, min_chars: int) -> Iterator[dict]:
    for text in texts:
        text = normalize_text(text)
        if len(text) < min_chars:
            continue
        for chunk in chunk_text(text, max_chars=max_chars, overlap=overlap):
            if len(chunk) < min_chars:
                continue
            yield {"text": chunk}


@app.command()
def main(config: str = typer.Option(..., help="Path to configs/sources.yaml")) -> None:
    cfg = load_sources(config)
    logger = setup_logging()
    data_root = Path(cfg.data_root)
    raw_root = data_root / "raw"
    corpus_path = data_root / "corpus" / "corpus.jsonl"

    corpus_path.parent.mkdir(parents=True, exist_ok=True)
    total = 0
    with corpus_path.open("w", encoding="utf-8") as f:
        for src in cfg.sources:
            src_dir = raw_root / src.name
            if not src_dir.exists():
                logger.warning("Missing raw dir for %s; skip", src.name)
                continue
            texts = _iter_texts(src_dir)
            count = 0
            for chunk in _chunks_for_source(
                texts,
                max_chars=cfg.corpus.max_chars,
                overlap=cfg.corpus.overlap,
                min_chars=cfg.corpus.min_chars,
            ):
                f.write(json.dumps(chunk, ensure_ascii=True) + "\n")
                count += 1
            logger.info("Chunks for %s: %d", src.name, count)
            total += count

    logger.info("Wrote corpus: %s (%d chunks)", corpus_path, total)


if __name__ == "__main__":
    app()
