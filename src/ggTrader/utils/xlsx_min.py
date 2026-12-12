"""A minimal, standard-library reader for one worksheet of an ``.xlsx`` workbook.

Only what a plain table download needs: shared strings, inline strings, text and numeric cells,
row and column placement. No styles, dates-as-numbers, formulas or merged cells; numbers come
back as the text stored in the file. It uses ``zipfile`` and ``xml.etree`` only, so the project
needs no spreadsheet dependency. Input is untrusted: a non-zip, a truncated archive, a missing
part, a DOCTYPE or entity declaration (the expansion-bomb vector of ``xml.etree``) or an
oversized part raises :class:`XlsxError` instead of being parsed.
"""

from __future__ import annotations

import io
import posixpath
import re
import zipfile
from xml.etree import ElementTree

#: Longest uncompressed size accepted for any one part of the archive.
MAX_PART_BYTES = 50 * 1024 * 1024
#: Rows beyond this count are refused (a real holdings sheet has about 510).
MAX_ROWS = 100_000
#: Columns beyond this index are refused (a real holdings sheet has 8); a sparse cell far to the
#: right would otherwise make its row a list of thousands of empty strings.
MAX_COLUMNS = 256
#: Dense cells (rows times their widths) accepted in one worksheet; checked before padding.
MAX_CELLS = 1_000_000

_WORKBOOK = "xl/workbook.xml"
_WORKBOOK_RELS = "xl/_rels/workbook.xml.rels"
_SHARED_STRINGS = "xl/sharedStrings.xml"
_FALLBACK_SHEET = "xl/worksheets/sheet1.xml"
_REL_ID = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"
_CELL_REF = re.compile(r"^([A-Za-z]{1,3})(\d+)$")
_XML_DECL_ENCODING = re.compile(rb"^\s*<\?xml[^>]*?encoding\s*=\s*[\"']([^\"']+)[\"']", re.I)
_UTF8_BOM = b"\xef\xbb\xbf"


class XlsxError(ValueError):
    """The bytes are not a readable ``.xlsx`` workbook (or not the structure this reader knows)."""


def _local(tag: str) -> str:
    """The tag name without its ``{namespace}`` prefix."""
    return tag.rsplit("}", 1)[-1]


def _read_part(archive: zipfile.ZipFile, name: str) -> bytes:
    try:
        info = archive.getinfo(name)
    except KeyError:
        raise XlsxError(f"the workbook has no part {name!r}") from None
    if info.file_size > MAX_PART_BYTES:
        raise XlsxError(f"part {name!r} is {info.file_size} bytes, over the {MAX_PART_BYTES} cap")
    try:
        with archive.open(info) as handle:
            data = handle.read(MAX_PART_BYTES + 1)
    except (zipfile.BadZipFile, OSError, EOFError, RuntimeError, NotImplementedError) as exc:
        raise XlsxError(f"part {name!r} cannot be read ({type(exc).__name__})") from None
    if len(data) > MAX_PART_BYTES:
        raise XlsxError(f"part {name!r} is over the {MAX_PART_BYTES} byte cap")
    return data


def _require_utf8(data: bytes, name: str) -> None:
    """Refuse any XML part that is not UTF-8, so the byte scan below sees what the parser sees.

    A UTF-16/32 or EBCDIC part hides ``<!DOCTYPE`` and ``<!ENTITY`` from an ASCII byte search yet
    is decoded by the parser, so only plain UTF-8 (with or without a BOM) is accepted.
    """
    body = data[len(_UTF8_BOM) :] if data.startswith(_UTF8_BOM) else data
    stripped = body.lstrip(b" \t\r\n")
    if not stripped.startswith(b"<") or stripped[1:2] == b"\x00" or b"\x00" in stripped[:4]:
        raise XlsxError(
            f"part {name!r} is not UTF-8 XML (UTF-16/32 and other encodings are refused)"
        )
    declared = _XML_DECL_ENCODING.match(stripped)
    if declared and declared.group(1).decode("latin-1").strip().lower() not in {"utf-8", "utf8"}:
        raise XlsxError(f"part {name!r} declares a non-UTF-8 encoding, which is refused")


def _parse_xml(data: bytes, name: str) -> ElementTree.Element:
    _require_utf8(data, name)
    head = data[:4096].lower()
    if b"<!doctype" in head or b"<!entity" in data.lower():
        raise XlsxError(f"part {name!r} declares a DOCTYPE or entity, which is refused")
    try:
        return ElementTree.fromstring(data)
    except ElementTree.ParseError as exc:
        raise XlsxError(f"part {name!r} is not well-formed XML ({exc})") from None


def _text_of(node: ElementTree.Element) -> str:
    """All ``<t>`` text under an ``<si>`` or ``<is>`` element (plain or rich text), joined."""
    return "".join(t.text or "" for t in node.iter() if _local(t.tag) == "t")


def _shared_strings(archive: zipfile.ZipFile) -> list[str]:
    if _SHARED_STRINGS not in archive.namelist():
        return []
    root = _parse_xml(_read_part(archive, _SHARED_STRINGS), _SHARED_STRINGS)
    return [_text_of(si) for si in root if _local(si.tag) == "si"]


def _sheet_path(archive: zipfile.ZipFile, sheet_name: str | None) -> str:
    """Resolve the requested sheet, or the first sheet if unnamed."""
    names = set(archive.namelist())
    if _WORKBOOK in names and _WORKBOOK_RELS in names:
        book = _parse_xml(_read_part(archive, _WORKBOOK), _WORKBOOK)
        rels = _parse_xml(_read_part(archive, _WORKBOOK_RELS), _WORKBOOK_RELS)
        targets = {r.get("Id"): r.get("Target") for r in rels if _local(r.tag) == "Relationship"}
        for sheet in book.iter():
            if _local(sheet.tag) == "sheet" and (
                sheet_name is None or sheet.get("name") == sheet_name
            ):
                target = targets.get(sheet.get(_REL_ID))
                if target:
                    # Targets are relative to xl/, or absolute from the archive root.
                    path = target.lstrip("/") if target.startswith("/") else f"xl/{target}"
                    path = posixpath.normpath(path)
                    if path in names:
                        return path
                break
    if sheet_name is not None:
        raise XlsxError(f"the workbook has no readable worksheet named {sheet_name!r}")
    if _FALLBACK_SHEET in names:
        return _FALLBACK_SHEET
    raise XlsxError("the workbook has no readable worksheet")


def _column_index(letters: str) -> int:
    index = 0
    for ch in letters.upper():
        index = index * 26 + (ord(ch) - ord("A") + 1)
    return index - 1


def read_first_sheet(data: bytes) -> list[list[str]]:
    """Return the first worksheet as rows of cell text."""
    return read_sheet(data)


def read_sheet(data: bytes, *, sheet_name: str | None = None) -> list[list[str]]:
    """Return rows of cell text from the named sheet, or the first if unnamed.

    Raises :class:`XlsxError` for anything that is not a well-formed workbook: HTML or text
    saved under an ``.xlsx`` name, a truncated archive, a missing worksheet part, malformed XML.
    """
    try:
        archive = zipfile.ZipFile(io.BytesIO(data))
    except zipfile.BadZipFile:
        raise XlsxError("the download is not a zip archive (not an .xlsx workbook)") from None
    with archive:
        strings = _shared_strings(archive)
        sheet_path = _sheet_path(archive, sheet_name)
        root = _parse_xml(_read_part(archive, sheet_path), sheet_path)
    rows: list[list[str]] = []
    total_cells = 0
    for row in root.iter():
        if _local(row.tag) != "row":
            continue
        if len(rows) >= MAX_ROWS:
            raise XlsxError(f"the worksheet has more than {MAX_ROWS} rows")
        cells: dict[int, str] = {}
        next_col = 0
        for cell in row:
            if _local(cell.tag) != "c":
                continue
            match = _CELL_REF.match(cell.get("r") or "")
            col = _column_index(match.group(1)) if match else next_col
            if col >= MAX_COLUMNS:
                raise XlsxError(f"cell {cell.get('r')!r} is past the {MAX_COLUMNS} column cap")
            next_col = col + 1
            cells[col] = _cell_text(cell, strings)
        width = max(cells, default=-1) + 1
        total_cells += width
        if total_cells > MAX_CELLS:
            raise XlsxError(f"the worksheet needs more than {MAX_CELLS} cells")
        row_number = row.get("r")
        if row_number and row_number.isdigit():
            # A skipped row number means blank rows; keep positions stable for callers. The
            # padding is bounded by the same cap, so one huge row number cannot allocate millions.
            if int(row_number) > MAX_ROWS:
                raise XlsxError(f"row number {row_number} is over the {MAX_ROWS} row cap")
            rows.extend([] for _ in range(int(row_number) - 1 - len(rows)))
        rows.append([cells.get(i, "") for i in range(width)])
    return rows


def _cell_text(cell: ElementTree.Element, strings: list[str]) -> str:
    kind = cell.get("t")
    if kind == "inlineStr":
        inline = next((c for c in cell if _local(c.tag) == "is"), None)
        return _text_of(inline) if inline is not None else ""
    value = next((c for c in cell if _local(c.tag) == "v"), None)
    text = (value.text or "") if value is not None else ""
    if kind == "s":
        try:
            return strings[int(text)]
        except (ValueError, IndexError):
            raise XlsxError(f"cell {cell.get('r')!r} points at a missing shared string") from None
    return text
