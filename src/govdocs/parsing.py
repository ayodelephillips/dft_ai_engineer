"""Parse GOV.UK motoring document headers and normalise body text."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime


class ParsingError(Exception):
    """Raised when a document cannot be parsed."""


@dataclass(frozen=True)
class ParsedDocument:
    """One source document: its header fields and its cleaned-up body.

    filename: the .txt file name in the repository.
    title, licence: header fields.
    source: the GOV.UK page the document was copied from.
    last_updated: the header's date. Shown to users but unreliable, so it
        is never treated as proof that a figure is current.
    body: the text after the header, with boilerplate lines removed and
        dangling bullet markers re-joined to their text.
    """

    filename: str
    title: str
    source: str
    last_updated: date
    licence: str
    body: str


def parse_document(filename: str, text: str) -> ParsedDocument:
    """Parse a GOV.UK motoring document into header metadata and a normalised body.

    Fails loudly, naming the file, if a required header field is missing
    or the last-updated date does not parse.
    """
    separator = "-" * 60
    separator_index = text.find(separator)
    if separator_index == -1:
        raise ParsingError(f"{filename}: missing 60-dash header separator")

    header_block = text[:separator_index]
    body = text[separator_index + len(separator) :]

    header_fields: dict[str, str] = {}
    for line in header_block.splitlines():
        if ":" in line:
            key, _, value = line.partition(":")
            header_fields[key.strip()] = value.strip()

    required_fields = ("Title", "Source", "Last updated", "Retrieved", "Licence")
    missing = [f for f in required_fields if f not in header_fields]
    if missing:
        raise ParsingError(f"{filename}: missing header fields: {', '.join(missing)}")

    # The corpus uses full ISO 8601 timestamps (2025-01-01T00:01:01+00:00);
    # fromisoformat also accepts a plain date. Only the date part is kept.
    try:
        last_updated = datetime.fromisoformat(header_fields["Last updated"]).date()
    except ValueError as exc:
        raise ParsingError(
            f"{filename}: invalid 'Last updated' date: {header_fields['Last updated']}"
        ) from exc

    return ParsedDocument(
        filename=filename,
        title=header_fields["Title"],
        source=header_fields["Source"],
        last_updated=last_updated,
        licence=header_fields["Licence"],
        body=normalise_body(body),
    )


def _is_boilerplate(line: str) -> bool:
    """True for lines that never carry an answer, such as "Start now"."""
    # Only lines that never carry an answer. "Sign in ..." lines are kept
    # because some of them include real instructions.
    return line == "Start now" or "available in Welsh" in line


def normalise_body(text: str) -> str:
    """Normalise document body text.

    Re-joins dangling bullet markers and drops known boilerplate lines.
    """
    lines = text.splitlines()
    normalised: list[str] = []

    i = 0
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()

        if _is_boilerplate(stripped):
            i += 1
            continue

        # Re-join dangling bullet markers: "- " line, blank line, then text
        if stripped == "-" and i + 2 < len(lines) and lines[i + 1].strip() == "":
            bullet_text = lines[i + 2].strip()
            normalised.append(f"- {bullet_text}")
            i += 3
            continue

        normalised.append(line)
        i += 1

    return "\n".join(normalised).strip()
