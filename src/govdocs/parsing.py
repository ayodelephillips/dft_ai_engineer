"""Parse GOV.UK motoring document headers and normalise body text."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime


class ParsingError(Exception):
    """Raised when a document cannot be parsed."""


@dataclass(frozen=True)
class ParsedDocument:
    filename: str
    title: str
    source: str
    last_updated: date
    retrieved: date
    licence: str
    body: str


def parse_document(filename: str, text: str) -> ParsedDocument:
    """Parse a GOV.UK motoring document into header metadata and body text.

    Fails loudly, naming the file, if a required header field is missing
    or the date does not parse.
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

    try:
        last_updated = datetime.strptime(
            header_fields["Last updated"], "%Y-%m-%d"
        ).date()
    except ValueError as exc:
        raise ParsingError(
            f"{filename}: invalid 'Last updated' date: {header_fields['Last updated']}"
        ) from exc

    try:
        retrieved = datetime.strptime(header_fields["Retrieved"], "%Y-%m-%d").date()
    except ValueError as exc:
        raise ParsingError(
            f"{filename}: invalid 'Retrieved' date: {header_fields['Retrieved']}"
        ) from exc

    return ParsedDocument(
        filename=filename,
        title=header_fields["Title"],
        source=header_fields["Source"],
        last_updated=last_updated,
        retrieved=retrieved,
        licence=header_fields["Licence"],
        body=body,
    )


BOILERPLATE_LINES = frozenset(
    {
        "Start now",
        "Sign in to ...",
        "This page is also available in Welsh",
    }
)


def normalise_body(text: str) -> str:
    """Normalise document body text.

    Re-joins dangling bullet markers, collapses repeated blank lines,
    and drops known boilerplate lines.
    """
    lines = text.splitlines()
    normalised: list[str] = []

    i = 0
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()

        # Drop known boilerplate lines
        if stripped in BOILERPLATE_LINES:
            i += 1
            continue

        # Re-join dangling bullet markers: "- " line, blank line, then text
        if (
            line.startswith("- ")
            and line.strip() == "-"
            and i + 2 < len(lines)
            and lines[i + 1].strip() == ""
        ):
            bullet_text = lines[i + 2].strip()
            normalised.append(f"- {bullet_text}")
            i += 3
            continue

        normalised.append(line)
        i += 1

    # Collapse 3+ blank lines to 2
    result_lines: list[str] = []
    blank_count = 0
    for line in normalised:
        if line.strip() == "":
            blank_count += 1
            if blank_count <= 2:
                result_lines.append(line)
        else:
            blank_count = 0
            result_lines.append(line)

    return "\n".join(result_lines).strip()
