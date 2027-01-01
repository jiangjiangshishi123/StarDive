"""Bounded structural checks for Office and PDF outputs. Never extract or execute a document."""

from __future__ import annotations

import posixpath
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


def _member(directory: str, target: str) -> str:
    # Resolve package-relative references (including ../charts/...) without extracting any entries.
    if not target or target.startswith("//") or "\\" in target:
        raise ValueError("unsupported package target")
    name = posixpath.normpath(posixpath.join(directory, target)).removeprefix("/")
    if name == ".." or name.startswith("../"):
        raise ValueError("target outside the package")
    return name


def _slide_has_content(package: ZipFile, name: str, slide: ET.Element) -> bool:
    tree = slide.find("{*}cSld/{*}spTree")
    if tree is None:
        return False
    # A shape can live inside nested groups, and tables/charts need no text box.
    if tree.find(".//{*}sp") is not None or tree.find(".//{*}pic") is not None:
        return True
    if tree.find(".//{*}graphicFrame/{*}graphic/{*}graphicData/{*}tbl/{*}tr/{*}tc") is not None:
        return True
    chart = tree.find(".//{*}graphicFrame/{*}graphic/{*}graphicData/{*}chart")
    if chart is None:
        return False
    rid = chart.attrib[f"{{{_REL}}}id"]
    directory, part = posixpath.split(name)
    for link in _xml(package, f"{directory}/_rels/{part}.rels"):
        if link.get("Id") == rid and link.get("Type") == f"{_REL}/chart" and link.get("TargetMode") != "External":
            target = _member(directory, link.attrib["Target"])
            return (
                target.startswith("ppt/charts/")
                and _xml(package, target).find("{*}chart/{*}plotArea/*/{*}ser") is not None
            )
    return False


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
                name = _member(folder, target)
                if not name.startswith(f"{folder}/{part}s/") or not package.getinfo(name).file_size:
                    return False
                first = first or name
            if not first:
                return False
            body = _xml(package, first)
            if part == "slide":
                return _slide_has_content(package, first, body)
            return body.find("{*}sheetData/{*}row/{*}c") is not None


def _pdf(path: Path) -> bool:
    # Page objects may be in a compressed object stream or far from either end.
    # Keep the parser off the voice startup path. Limits are local to this check.
    from pypdf import PdfReader, apply_configuration
    from pypdf.errors import DependencyError, PyPdfError
    from pypdf.generic import DictionaryObject

    try:
        with (
            path.open("rb") as stream,
            apply_configuration(
                maximum_declared_stream_length=32 << 20,
                zlib_maximum_output_length=16 << 20,
                stream_decoding_work_maximum_length=32 << 20,
                stream_parsing_work_maximum_count=200_000,
                page_tree_maximum_entries=8192,
                page_tree_maximum_page_entries=100_000,
                page_tree_maximum_depth=64,
                jbig2dec_binary=None,
            ),
        ):
            size = stream.seek(0, 2)
            if size > 64 << 20:
                return False
            stream.seek(max(0, size - 65536))
            if not stream.read().rstrip().endswith(b"%%EOF"):
                return False
            stream.seek(0)
            with PdfReader(
                stream,
                strict=True,
                root_object_recovery_limit=0,
                xref_stream_maximum_entries=100_000,
                xref_rebuild_maximum_entries=100_000,
            ) as pdf:
                if pdf.is_encrypted or pdf.root_object.get("/Type") != "/Catalog":
                    return False
                pages = pdf.root_object["/Pages"]
                if not isinstance(pages, DictionaryObject):
                    return False
                count = len(pdf.pages)
                return (
                    pages.get("/Type") == "/Pages"
                    and count > 0
                    and count == pages.get("/Count")
                    and all(page.get("/Type") == "/Page" for page in pdf.pages)
                )
    except (DependencyError, PyPdfError, TypeError, AttributeError, IndexError, OverflowError):
        return False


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
