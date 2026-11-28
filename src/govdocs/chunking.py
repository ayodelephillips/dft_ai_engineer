"""Chunk parsed documents into section-level chunks for embedding."""

from __future__ import annotations

from dataclasses import dataclass

from govdocs.config import AppConfig
from govdocs.parsing import ParsedDocument


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    title: str
    section: str
    source_url: str
    last_updated: str
    licence: str
    text: str


def chunk_document(doc: ParsedDocument, config: AppConfig) -> list[Chunk]:
    """Split a parsed document into section-level chunks."""
    chunks: list[Chunk] = []
    sections = _split_sections(doc.body)

    for section_title, section_text in sections:
        section_chunks = _pack_section(
            section_text, config.chunk_size_tokens, config.chunk_overlap_tokens
        )
        for chunk_text in section_chunks:
            chunk_id = f"{_doc_id(doc.filename)}#{len(chunks)}"
            chunks.append(
                Chunk(
                    chunk_id=chunk_id,
                    doc_id=_doc_id(doc.filename),
                    title=doc.title,
                    section=section_title,
                    source_url=doc.source,
                    last_updated=doc.last_updated.isoformat(),
                    licence=doc.licence,
                    text=(
                        f"{doc.title} > {section_title} "
                        f"(last updated {doc.last_updated.isoformat()})\n"
                        f"{chunk_text}"
                    ),
                )
            )

    return chunks


def _doc_id(filename: str) -> str:
    """Return the document ID (filename stem without extension)."""
    if filename.endswith(".txt"):
        return filename[:-4]
    return filename


def _split_sections(body: str) -> list[tuple[str, str]]:
    """Split body text on ## heading lines."""
    lines = body.splitlines()
    sections: list[tuple[str, str]] = []
    current_title = "Full document"
    current_lines: list[str] = []

    for line in lines:
        if line.startswith("## "):
            if current_lines:
                sections.append((current_title, "\n".join(current_lines)))
            current_title = line[3:].strip()
            current_lines = []
        else:
            current_lines.append(line)

    if current_lines:
        sections.append((current_title, "\n".join(current_lines)))

    return sections


def _pack_section(text: str, size_tokens: int, overlap_tokens: int) -> list[str]:
    """Pack whole paragraphs up to a token size limit.

    Uses a chars/4 heuristic for token estimation.
    """
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    if not paragraphs:
        return []

    size_chars = size_tokens * 4
    overlap_chars = overlap_tokens * 4

    chunks: list[str] = []
    current: list[str] = []
    current_chars = 0

    for para in paragraphs:
        para_chars = len(para)
        if current_chars + para_chars > size_chars and current:
            chunks.append("\n\n".join(current))
            current = _overlap(current, overlap_chars)
            current_chars = sum(len(p) for p in current)

        current.append(para)
        current_chars += para_chars

    if current:
        chunks.append("\n\n".join(current))

    return chunks


def _overlap(paragraphs: list[str], max_chars: int) -> list[str]:
    """Return the last paragraphs that fit within max_chars."""
    if max_chars <= 0 or not paragraphs:
        return []

    result: list[str] = []
    total = 0
    for para in reversed(paragraphs):
        if total + len(para) > max_chars and result:
            break
        result.insert(0, para)
        total += len(para)

    return result
