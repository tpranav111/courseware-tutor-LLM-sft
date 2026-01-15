from __future__ import annotations

import re
from typing import Iterable, List


_whitespace = re.compile(r"\s+")


def normalize_text(text: str) -> str:
    text = text.replace("\u00a0", " ")
    text = _whitespace.sub(" ", text)
    return text.strip()


def chunk_text(text: str, max_chars: int, overlap: int) -> Iterable[str]:
    if max_chars <= 0:
        raise ValueError("max_chars must be > 0")
    if overlap < 0:
        raise ValueError("overlap must be >= 0")

    text = normalize_text(text)
    if len(text) <= max_chars:
        yield text
        return

    start = 0
    while start < len(text):
        end = min(start + max_chars, len(text))
        chunk = text[start:end].strip()
        if chunk:
            yield chunk
        if end == len(text):
            break
        start = max(0, end - overlap)


def split_paragraphs(text: str) -> List[str]:
    parts = [p.strip() for p in text.split("\n") if p.strip()]
    return [normalize_text(p) for p in parts if p]
