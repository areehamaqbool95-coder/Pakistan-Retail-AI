"""Paragraph/clause-boundary chunking for the six policy .txt documents.

Chunking rules:
  - Primary split is on blank-line-separated paragraph blocks, which in this
    corpus already correspond to a single policy clause or a tightly related
    pair of clauses (e.g. Return_Policy.txt groups the "opened earbuds"
    exclusion with the "defective products covered under warranty" sentence
    in the same paragraph - splitting them would strip the exception from
    its condition).
  - Within a block, consecutive tabular lines (Product_Catalog.txt's product
    table) are kept together verbatim as one chunk rather than being
    sentence-split or word-wrapped into nonsense; consecutive prose lines are
    normalized (joined on a single space) and sentence-packed if the block
    exceeds `max_chunk_chars` (configurable chunking for longer documents).
  - Every chunk gets a stable id (`<file-stem>::chunk<N>`, assigned by
    position in the source file), a content hash, and the originating line
    range so citations can point at exact source text and a location.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

NUMERIC_TOKEN_RE = re.compile(r"^-?\d+(\.\d+)?$")
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def _is_table_line(line: str) -> bool:
    """A line is table-shaped if it starts with a bare numeric id column and
    has several whitespace-separated columns, and is NOT itself a prose
    sentence (prose sentences end with terminal punctuation, e.g. "3-6
    business days." - whose leading token "3-6" also fails the pure-numeric
    check, so it is correctly treated as prose, not a table row)."""
    stripped = line.strip()
    if not stripped:
        return False
    if stripped.lower().startswith("product_id"):
        return True
    tokens = stripped.split()
    if len(tokens) < 3 or stripped.endswith((".", "!", "?")):
        return False
    return bool(NUMERIC_TOKEN_RE.match(tokens[0]))


@dataclass
class Chunk:
    chunk_id: str
    source: str
    chunk_index: int
    text: str
    kind: str  # "prose" | "table"
    line_start: int
    line_end: int
    char_count: int
    chunk_sha256: str

    def to_metadata(self) -> dict:
        return {
            "source": self.source,
            "chunk_index": self.chunk_index,
            "kind": self.kind,
            "line_start": self.line_start,
            "line_end": self.line_end,
            "char_count": self.char_count,
            "chunk_sha256": self.chunk_sha256,
        }


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _blocks_with_line_numbers(raw_text: str) -> list[list[tuple[int, str]]]:
    """Split into blank-line-separated blocks of (line_number, stripped_line)."""
    blocks: list[list[tuple[int, str]]] = []
    current: list[tuple[int, str]] = []
    for lineno, raw_line in enumerate(raw_text.splitlines(), start=1):
        line = raw_line.strip()
        if line == "":
            if current:
                blocks.append(current)
                current = []
            continue
        current.append((lineno, line))
    if current:
        blocks.append(current)
    return blocks


def _group_by_line_type(block: list[tuple[int, str]]) -> list[list[tuple[int, str]]]:
    """Within one blank-line-delimited block, split into contiguous runs of
    table-shaped vs prose-shaped lines (handles Product_Catalog.txt, which
    has no blank line between its table and the trailing warranty sentences)."""
    groups: list[list[tuple[int, str]]] = []
    current: list[tuple[int, str]] = []
    current_kind: str | None = None
    for lineno, line in block:
        kind = "table" if _is_table_line(line) else "prose"
        if current and kind != current_kind:
            groups.append(current)
            current = []
        current.append((lineno, line))
        current_kind = kind
    if current:
        groups.append(current)
    return groups


def _pack_sentences(text: str, max_chars: int) -> list[str]:
    sentences = SENTENCE_SPLIT_RE.split(text)
    if len(sentences) <= 1:
        return [text]
    packed: list[str] = []
    buf = ""
    for sent in sentences:
        candidate = f"{buf} {sent}".strip() if buf else sent
        if len(candidate) > max_chars and buf:
            packed.append(buf)
            buf = sent
        else:
            buf = candidate
    if buf:
        packed.append(buf)
    return packed


def chunk_document(
    raw_text: str, source_filename: str, max_chunk_chars: int = 500
) -> list[Chunk]:
    stem = Path(source_filename).stem
    chunks: list[Chunk] = []
    idx = 0
    for block in _blocks_with_line_numbers(raw_text):
        for group in _group_by_line_type(block):
            lines = [line for _, line in group]
            line_start, line_end = group[0][0], group[-1][0]
            kind = "table" if _is_table_line(lines[0]) else "prose"

            if kind == "table":
                pieces = ["\n".join(lines)]
            else:
                joined = " ".join(lines)
                pieces = (
                    [joined]
                    if len(joined) <= max_chunk_chars
                    else _pack_sentences(joined, max_chunk_chars)
                )

            for text in pieces:
                text = text.strip()
                if not text:
                    continue
                chunks.append(
                    Chunk(
                        chunk_id=f"{stem}::chunk{idx}",
                        source=source_filename,
                        chunk_index=idx,
                        text=text,
                        kind=kind,
                        line_start=line_start,
                        line_end=line_end,
                        char_count=len(text),
                        chunk_sha256=_sha256(text),
                    )
                )
                idx += 1
    return chunks


def chunk_corpus(kb_dir: Path, max_chunk_chars: int = 500) -> list[Chunk]:
    all_chunks: list[Chunk] = []
    if not kb_dir.exists():
        return all_chunks
    for file_path in sorted(kb_dir.glob("*.txt")):
        raw_text = file_path.read_text(encoding="utf-8", errors="ignore")
        all_chunks.extend(chunk_document(raw_text, file_path.name, max_chunk_chars))
    return all_chunks


def corpus_fingerprint(kb_dir: Path) -> dict:
    """Per-file content hash + mtime, used to detect when reindexing is
    required (file added/changed/removed or chunking params changed)."""
    if not kb_dir.exists():
        return {}
    fp = {}
    for file_path in sorted(kb_dir.glob("*.txt")):
        content = file_path.read_bytes()
        fp[file_path.name] = hashlib.sha256(content).hexdigest()
    return fp
