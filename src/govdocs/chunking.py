"""Chunk parsed documents into section-level chunks for embedding."""

from __future__ import annotations

import re
from collections import Counter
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
    doc_id = doc.filename.removesuffix(".txt")
    last_updated = doc.last_updated.isoformat()
    chunks: list[Chunk] = []

    for section, section_text in _split_sections(doc.body):
        paragraphs = _render_tables(_paragraphs(section_text))
        for chunk_text in _pack(paragraphs, config.chunk_size_tokens):
            chunks.append(
                Chunk(
                    chunk_id=f"{doc_id}#{len(chunks)}",
                    doc_id=doc_id,
                    title=doc.title,
                    section=section,
                    source_url=doc.source,
                    last_updated=last_updated,
                    licence=doc.licence,
                    text=(
                        f"{doc.title} > {section} (last updated {last_updated})\n"
                        f"{chunk_text}"
                    ),
                )
            )

    return chunks


def _split_sections(body: str) -> list[tuple[str, str]]:
    """Split body text on ## heading lines."""
    sections: list[tuple[str, str]] = []
    current_title = "Full document"
    current_lines: list[str] = []

    for line in body.splitlines():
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


def _paragraphs(text: str) -> list[str]:
    """Split text on blank lines, dropping empty pieces."""
    return [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]


def _render_tables(paragraphs: list[str]) -> list[str]:
    """Rewrite flattened tables so each row is one self-describing paragraph.

    In the source files every table cell is a line starting with "|" and rows
    are usually separated by blank lines. A cell such as "£200" means nothing
    on its own, so each row becomes "Header: value; Header: value".
    """
    output: list[str] = []
    table: list[str] = []
    for paragraph in paragraphs:
        if paragraph.startswith("|"):
            table.append(paragraph)
            continue
        if table:
            output.extend(_render_table(table))
            table = []
        output.append(paragraph)
    if table:
        output.extend(_render_table(table))
    return output


def _render_table(groups: list[str]) -> list[str]:
    """Render one table (its blank-line-separated groups) as one line per row.

    A few tables have a blank line inside a row, so the groups are not always
    rows. Each cell is still exactly one "|" line, so the cells are regrouped
    using the most common row width. If they do not divide evenly into rows,
    the raw lines are kept rather than risk mislabelling values.
    """
    rows = [_cells(group) for group in groups]
    width = Counter(len(row) for row in rows).most_common(1)[0][0]
    cells = [cell for row in rows for cell in row]
    if width < 2 or len(cells) % width != 0 or len(cells) == width:
        return groups

    header, *body = [cells[i : i + width] for i in range(0, len(cells), width)]
    return [
        "; ".join(
            f"{label}: {value}" if label else value
            for label, value in zip(header, row, strict=True)
            if value
        )
        for row in body
    ]


def _cells(group: str) -> list[str]:
    """Return the cell texts in a group; a line without "|" continues the cell above."""
    cells: list[str] = []
    for line in group.splitlines():
        stripped = line.strip()
        if stripped.startswith("|"):
            cells.append(stripped[1:].strip())
        elif cells:
            cells[-1] = f"{cells[-1]} {stripped}".strip()
    return cells


def _pack(paragraphs: list[str], size_tokens: int) -> list[str]:
    """Pack whole paragraphs into chunks of up to size_tokens.

    Tokens are estimated as characters / 4. Chunks break only between
    paragraphs, so no sentence or table row is split.
    """
    max_chars = size_tokens * 4
    chunks: list[str] = []
    current: list[str] = []

    for paragraph in paragraphs:
        if current and len("\n\n".join([*current, paragraph])) > max_chars:
            chunks.append("\n\n".join(current))
            current = []
        current.append(paragraph)

    if current:
        chunks.append("\n\n".join(current))
    return chunks
