"""Bounded structural checks for Office and PDF outputs. Never extract or execute a document."""

from __future__ import annotations

import re
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZIP_DEFLATED, ZIP_STORED, BadZipFile, ZipFile

_OFFICE = {
    ".docx": ("word/document.xml", "document", "wordprocessingml.document.main"),
    ".pptx": ("ppt/presentation.xml", "presentation", "presentationml.presentation.main"),
    ".xlsx": ("xl/workbook.xml", "workbook", "spreadsheetml.sheet.main"),
}
_REL = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
_XML_LIMIT = 4 << 20


def _xml(archive: ZipFile, name: str) -> ET.Element:
    info = archive.getinfo(name)
    if info.compress_type not in (ZIP_STORED, ZIP_DEFLATED) or max(info.file_size, info.compress_size) > _XML_LIMIT:
        raise ValueError("unsupported document part")
    with archive.open(info) as part:
        data = part.read(_XML_LIMIT + 1).decode("utf-8-sig")
    if "<!DOCTYPE" in data or "<!ENTITY" in data:
        raise ValueError("unsupported XML declaration")
    return ET.fromstring(data)


def _office(path: Path, main: str, root: str, kind: str) -> bool:
    # Bound the central directory before ZipFile allocates its member table.
    # Unsupported ZIP64 or commented archives remain unverified.
    with path.open("rb") as stream:
        stream.seek(-22, 2)
        end = stream.read(22)
        if (
            end[:4] != b"PK\x05\x06"
            or end[-2:] != b"\0\0"
            or int.from_bytes(end[10:12], "little") > 8192
            or int.from_bytes(end[12:16], "little") > 4 << 20
        ):
            return False
        with ZipFile(stream) as package:
            if len(package.namelist()) != len(set(package.namelist())):
                return False
            types = _xml(package, "[Content_Types].xml")
            if not any(
                t.get("PartName") == "/" + main
                and t.get("ContentType") == f"application/vnd.openxmlformats-officedocument.{kind}+xml"
                for t in types
            ):
                return False
            if not any(
                r.get("Type") == f"{_REL}/officeDocument" and r.get("Target", "").lstrip("/") == main
                for r in _xml(package, "_rels/.rels")
            ):
                return False
            doc = _xml(package, main)
            if doc.tag.split("}")[-1] != root:
                return False
            if root == "document":
                body = doc.find("{*}body")
                return body is not None and (
                    any((node.text or "").strip() for node in body.iterfind(".//{*}t"))
                    or body.find(".//{*}drawing") is not None
                )

            # Check referenced members and sample the first slide/sheet within a fixed read budget.
            folder, filename = main.split("/")
            ref, part = ("sldId", "slide") if root == "presentation" else ("sheet", "worksheet")
            targets = {
                r.get("Id"): r.get("Target", "")
                for r in _xml(package, f"{folder}/_rels/{filename}.rels")
                if r.get("Type") == f"{_REL}/{part}" and r.get("TargetMode") != "External"
            }
            first = ""
            for item in doc.iterfind(f".//{{*}}{ref}"):
                target = targets[item.attrib[f"{{{_REL}}}id"]]
                name = target[1:] if target.startswith("/") else f"{folder}/{target}"
                if not name.startswith(f"{folder}/{part}s/") or not package.getinfo(name).file_size:
                    return False
                first = first or name
            if not first:
                return False
            body = _xml(package, first)
            if part == "slide":
                return body.find("{*}cSld/{*}spTree/{*}sp") is not None or body.find(".//{*}pic") is not None
            return body.find("{*}sheetData/{*}row/{*}c") is not None


def _pdf(path: Path) -> bool:
    with path.open("rb") as stream:
        head = stream.read(65536)
        size = stream.seek(0, 2)
        stream.seek(max(0, size - 65536))
        tail = stream.read()
        index = re.search(rb"startxref\s+(\d{1,16})\s+%%EOF\s*\Z", tail)
        if not head.startswith(b"%PDF-") or not index or int(index[1]) >= size:
            return False
        stream.seek(int(index[1]))
        xref = stream.read(4096)
        return bool(
            (xref.startswith(b"xref") or re.search(rb"/Type\s*/XRef\b", xref))
            and re.search(rb"/Root\s+\d+\s+\d+\s+R\b", tail)
            and re.search(rb"/Type\s*/Page\b", head + tail)
        )


def document_structure_matches(path: Path) -> bool:
    """Check structural evidence only. This does not grade content or guarantee rendering."""
    suffix = path.suffix.lower()
    try:
        if suffix in _OFFICE:
            return _office(path, *_OFFICE[suffix])
        if suffix == ".pdf":
            return _pdf(path)
        return True
    except (OSError, KeyError, ValueError, RuntimeError, BadZipFile, ET.ParseError):
        return False
