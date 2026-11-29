"""Chunk parsed documents into section-level chunks for embedding."""

from __future__ import annotations

import logging
import re
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass

from govdocs.config import AppConfig
from govdocs.parsing import ParsedDocument

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Chunk:
    """One searchable piece of a document, with the details shown as its source.

    chunk_id: stable id "<doc_id>#<n>", the n-th chunk of the document.
    doc_id: the file name without ".txt", for example "03_widget-fees".
    title, source_url, last_updated, licence: copied from the document header.
    section: the "## " heading the chunk sits under, or "Full document"
        for documents without headings.
    text: what is embedded and sent to the model: a header line
        "Title > Section (last updated YYYY-MM-DD)", then whole paragraphs.
    """

    chunk_id: str
    doc_id: str
    title: str
    section: str
    source_url: str
    last_updated: str
    licence: str
    text: str


def chunk_document(
    doc: ParsedDocument, config: AppConfig, count_tokens: Callable[[str], int]
) -> list[Chunk]:
    """Split a parsed document into section-level chunks.

    `count_tokens` measures text in the embedding model's own tokens, so chunk
    sizes are exact. Tests pass a simple stand-in.
    """
    doc_id = doc.filename.removesuffix(".txt")
    last_updated = doc.last_updated.isoformat()
    chunks: list[Chunk] = []

    for section, section_text in _split_sections(doc.body):
        header = f"{doc.title} > {section} (last updated {last_updated})"
        paragraphs = _render_tables(_paragraphs(section_text))
        for text in _pack(header, paragraphs, config.chunk_size_tokens, count_tokens):
            chunks.append(
                Chunk(
                    chunk_id=f"{doc_id}#{len(chunks)}",
                    doc_id=doc_id,
                    title=doc.title,
                    section=section,
                    source_url=doc.source,
                    last_updated=last_updated,
                    licence=doc.licence,
                    text=text,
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


def _pack(
    header: str,
    paragraphs: list[str],
    size_tokens: int,
    count_tokens: Callable[[str], int],
) -> list[str]:
    """Pack whole paragraphs under the header into chunks of up to size_tokens.

    Chunks break only between paragraphs, so no sentence or table row is split.
    The size is measured on the full chunk text, header included, because that
    is exactly what gets embedded.
    """

    def chunk_text(parts: list[str]) -> str:
        """The chunk exactly as embedded: header line, then paragraphs."""
        return header + "\n" + "\n\n".join(parts)

    chunks: list[str] = []
    current: list[str] = []
    for paragraph in paragraphs:
        if current and count_tokens(chunk_text([*current, paragraph])) > size_tokens:
            chunks.append(chunk_text(current))
            current = []
        if not current and count_tokens(chunk_text([paragraph])) > size_tokens:
            # Kept whole rather than cut mid-sentence. If it is over 512 tokens
            # the embedding model only reads the start. Does not happen in the
            # current corpus, whose largest paragraph is far below the limit.
            logger.warning("Paragraph over %d tokens in: %s", size_tokens, header)
        current.append(paragraph)

    if current:
        chunks.append(chunk_text(current))
    return chunks
