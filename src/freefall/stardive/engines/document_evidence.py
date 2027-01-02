"""Bounded, zero-dependency structural checks for Office (OOXML) and PDF outputs.

Never extracts archive entries to disk, never executes macros/scripts, and enforces
strict size/entry/decompression caps to defend against ZIP bombs, XXE, path traversal,
and corrupted or empty deliverables before `artifact_register` marks them verified.
"""

from __future__ import annotations

import posixpath
import re
import zlib
from io import BytesIO
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZIP_DEFLATED, ZIP_STORED, BadZipFile, ZipFile

_OFFICE: dict[str, tuple[str, str, str]] = {
    ".docx": ("word/document.xml", "document", "wordprocessingml.document.main"),
    ".pptx": ("ppt/presentation.xml", "presentation", "presentationml.presentation.main"),
    ".xlsx": ("xl/workbook.xml", "workbook", "spreadsheetml.sheet.main"),
}
_REL = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
_XML_LIMIT = 4 << 20
_WORKSHEET_LIMIT = 4
_SLIDE_SAMPLE_LIMIT = 4

_PDF_MAX_BYTES = 64 << 20
_PDF_SCAN_LIMIT = 32 << 20
_PDF_ZLIB_BUDGET = 16 << 20
_PDF_MAX_OBJSTMS = 100

_PDF_HEADER_RE = re.compile(rb"%PDF-[12]\.\d")
_PDF_CATALOG_RE = re.compile(rb"/Type\s*/Catalog(?![A-Za-z0-9_])")
_PDF_PAGES_RE = re.compile(rb"/Type\s*/Pages(?![A-Za-z0-9_])")
_PDF_PAGE_RE = re.compile(rb"/Type\s*/Page(?![A-Za-z0-9_])")
_PDF_COUNT_RE = re.compile(rb"/Count\s+(\d+)")
_PDF_ENCRYPT_RE = re.compile(rb"/Encrypt(?:\s+\d+\s+\d+\s+R|\s*<<)")
_PDF_OBJSTM_RE = re.compile(rb"<<(?:(?!/ObjStm).){0,512}?/Type\s*/ObjStm.{0,512}?>>\s*stream\r?\n", re.S)

_REPAIR_HINTS: dict[str, str] = {
    "empty_pptx_slide": "PPT 幻灯片为空（未检测到文本、形状、图片、表格或图表），请补全页面内容后重新生成。",
    "empty_xlsx_workbook": "Excel 工作簿没有任何非空单元格值或公式（仅设样式不算有效数据），请写入真实数据后重新保存。",
    "empty_docx_document": "Word 文档正文为空（未检测到文字、表格或图形），请补全正文内容后重新生成。",
    "truncated_pdf_missing_eof": "PDF 尾部缺少 %%EOF 标记，文件可能被截断或未正确刷盘关闭，请重新完整生成。",
    "encrypted_pdf_unsupported": "PDF 已加密，无法完成结构验真，请生成未加密版本。",
    "empty_pdf_pages": "PDF 页数为 0 或未检测到有效页面对象，请确保至少包含 1 页有效内容后重新生成。",
    "pdf_structure_invalid": "PDF 缺少 Catalog/Pages/交叉引用结构，请使用标准库重新生成完整 PDF。",
    "pdf_too_large": "PDF 文件超过 64 MiB 安全校验上限，请压缩图片或精简内容后重试。",
}


def repair_hint_for_error(error_code: str) -> str:
    """Return a concise, actionable Chinese repair hint for a document validation failure."""
    if error_code in _REPAIR_HINTS:
        return _REPAIR_HINTS[error_code]
    if error_code.startswith("office_structure_invalid"):
        return "Office 文档内部 XML/关系链结构不完整或存在非法条目，请用标准生成库重新完整写出。"
    if error_code.startswith(("invalid_office_zip_header", "corrupt_office_archive", "empty_office_archive")):
        return "Office 文件不是有效的 ZIP/OOXML 包，请确认使用 python-pptx / openpyxl / python-docx 等标准方式保存。"
    if error_code == "invalid_pdf_header":
        return "文件不是有效的 PDF（缺少 %PDF- 文件头），请确认导出流程正常完成。"
    return "请检查生成脚本并补全有效内容后重新保存。"


def _xml(archive: ZipFile, name: str) -> ET.Element:
    info = archive.getinfo(name)
    if info.compress_type not in (ZIP_STORED, ZIP_DEFLATED) or max(info.file_size, info.compress_size) > _XML_LIMIT:
        raise ValueError("unsupported document part")
    with archive.open(info) as part:
        data = part.read(_XML_LIMIT + 1).decode("utf-8-sig")
    if len(data.encode("utf-8")) > _XML_LIMIT or "<!DOCTYPE" in data or "<!ENTITY" in data:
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


def _workbook_has_content(package: ZipFile, worksheets: list[str], blank_template: bool) -> bool:
    # All sampled sheets share the same byte budget. A style on an otherwise empty cell is not data.
    remaining = _XML_LIMIT
    for name in worksheets:
        info = package.getinfo(name)
        remaining -= max(info.file_size, info.compress_size)
        if remaining < 0:
            return False
        sheet = _xml(package, name)
        data = sheet.find("{*}sheetData")
        if sheet.tag.split("}")[-1] != "worksheet" or data is None:
            return False
        if blank_template:
            return True
        for cell in data.iterfind("{*}row/{*}c"):
            if any((node.text or "").strip() for node in cell if node.tag.split("}")[-1] in ("v", "f")):
                return True
            if any((node.text or "").strip() for node in cell.iterfind("{*}is//{*}t")):
                return True
    return False


def _office(path: Path, main: str, root: str, kind: str, blank_template: bool) -> tuple[bool, str]:
    ext = path.suffix.lower()
    # Bound the central directory before ZipFile allocates its member table.
    with path.open("rb") as stream:
        size = stream.seek(0, 2)
        if size < 22:
            return False, f"corrupt_office_archive:{ext}"
        stream.seek(-22, 2)
        end = stream.read(22)
        if (
            end[:4] != b"PK\x05\x06"
            or end[-2:] != b"\0\0"
            or int.from_bytes(end[10:12], "little") > 8192
            or int.from_bytes(end[12:16], "little") > 4 << 20
        ):
            return False, f"office_structure_invalid:{ext}"
        with ZipFile(stream) as package:
            names = package.namelist()
            if not names:
                return False, f"empty_office_archive:{ext}"
            if len(names) != len(set(names)):
                return False, f"office_structure_invalid:{ext}"
            types = _xml(package, "[Content_Types].xml")
            if not any(
                t.get("PartName") == "/" + main
                and t.get("ContentType") == f"application/vnd.openxmlformats-officedocument.{kind}+xml"
                for t in types
                if t.tag.split("}")[-1] == "Override"
            ):
                return False, f"office_structure_invalid:{ext}"
            doc = _xml(package, main)
            if doc.tag.split("}")[-1] != root:
                return False, f"office_structure_invalid:{ext}"
            if root == "document":
                body = doc.find("{*}body")
                has_content = body is not None and (
                    any((node.text or "").strip() for node in body.iterfind(".//{*}t"))
                    or body.find(".//{*}drawing") is not None
                    or body.find(".//{*}tbl/{*}tr/{*}tc") is not None
                )
                return (True, "ok") if has_content else (False, "empty_docx_document")

            # Validate every referenced member before sampling content.
            # A chartsheet is a legitimate tab, but cannot attest worksheet data.
            folder, filename = main.split("/")
            ref, part = ("sldId", "slide") if root == "presentation" else ("sheet", "worksheet")
            kinds = {f"{_REL}/{part}": part}
            if part == "worksheet":
                kinds[f"{_REL}/chartsheet"] = "chartsheet"
            targets: dict[str, tuple[str, str]] = {}
            for link in _xml(package, f"{folder}/_rels/{filename}.rels"):
                relation = kinds.get(link.get("Type", ""))
                if relation is None:
                    continue
                rid = link.attrib["Id"]
                if rid in targets or link.get("TargetMode", "Internal") != "Internal":
                    return False, f"office_structure_invalid:{ext}"
                targets[rid] = (relation, link.attrib["Target"])
            limit = _SLIDE_SAMPLE_LIMIT if part == "slide" else _WORKSHEET_LIMIT
            members: list[str] = []
            for item in doc.iterfind(f".//{{*}}{ref}"):
                relation, target = targets[item.attrib[f"{{{_REL}}}id"]]
                name = _member(folder, target)
                if not name.startswith(f"{folder}/{relation}s/") or not package.getinfo(name).file_size:
                    return False, f"office_structure_invalid:{ext}"
                if relation == part and len(members) < limit:
                    members.append(name)
            if not members:
                return False, "empty_pptx_slide" if part == "slide" else "empty_xlsx_workbook"
            if part == "slide":
                if any(_slide_has_content(package, name, _xml(package, name)) for name in members):
                    return True, "ok"
                return False, "empty_pptx_slide"
            if _workbook_has_content(package, members, blank_template):
                return True, "ok"
            return False, "empty_xlsx_workbook"


def _decompress_pdf_objstms(raw: bytes) -> list[bytes]:
    """Extract bounded FlateDecode `/ObjStm` payloads so PDF 1.5+ compressed page trees verify cleanly."""
    chunks: list[bytes] = []
    remaining = _PDF_ZLIB_BUDGET
    seen = 0
    for match in _PDF_OBJSTM_RE.finditer(raw):
        if seen >= _PDF_MAX_OBJSTMS or remaining <= 0:
            break
        seen += 1
        start = match.end()
        end = raw.find(b"endstream", start)
        if end == -1:
            continue
        payload = raw[start:end].rstrip(b"\r\n")
        if not payload:
            continue
        try:
            decomp = zlib.decompressobj()
            out = decomp.decompress(payload, remaining)
        except zlib.error:
            continue
        if out:
            remaining -= len(out)
            chunks.append(out)
    return chunks


def validate_pdf(path: Path | BytesIO) -> tuple[bool, str]:
    """Check a local PDF or the bounded contents of an identity-verified file."""
    with path.open("rb") if isinstance(path, Path) else path as stream:
        size = stream.seek(0, 2)
        if size <= 0:
            return False, "empty_file"
        if size > _PDF_MAX_BYTES:
            return False, "pdf_too_large"
        stream.seek(0)
        head = stream.read(min(size, 1024))
        if not _PDF_HEADER_RE.search(head):
            return False, "invalid_pdf_header"
        stream.seek(max(0, size - 65536))
        tail = stream.read()
        if not tail.rstrip().endswith(b"%%EOF"):
            return False, "truncated_pdf_missing_eof"
        if b"startxref" not in tail and b"/XRef" not in tail:
            # Allow startxref slightly earlier if incremental updates/comments trail, or reject pure stubs.
            if size <= _PDF_SCAN_LIMIT:
                stream.seek(0)
                body_check = stream.read()
            else:
                body_check = tail
            if b"startxref" not in body_check and b"/XRef" not in body_check:
                return False, "pdf_structure_invalid"
        if size <= _PDF_SCAN_LIMIT:
            stream.seek(0)
            raw = stream.read()
        else:
            # Large PDFs (32-64 MiB): sample head + tail windows where catalog/trailer live.
            stream.seek(0)
            raw = stream.read(8 << 20) + b"\n" + tail

    if _PDF_ENCRYPT_RE.search(raw):
        return False, "encrypted_pdf_unsupported"

    has_catalog = bool(_PDF_CATALOG_RE.search(raw))
    has_pages = bool(_PDF_PAGES_RE.search(raw))
    has_page = bool(_PDF_PAGE_RE.search(raw))
    counts = [int(m.group(1)) for m in _PDF_COUNT_RE.finditer(raw)]

    if not (has_catalog and has_pages and has_page):
        for chunk in _decompress_pdf_objstms(raw):
            if _PDF_ENCRYPT_RE.search(chunk):
                return False, "encrypted_pdf_unsupported"
            has_catalog = has_catalog or bool(_PDF_CATALOG_RE.search(chunk))
            has_pages = has_pages or bool(_PDF_PAGES_RE.search(chunk))
            has_page = has_page or bool(_PDF_PAGE_RE.search(chunk))
            counts.extend(int(m.group(1)) for m in _PDF_COUNT_RE.finditer(chunk))
            if has_catalog and has_pages and has_page:
                break

    if not (has_catalog and has_pages):
        return False, "pdf_structure_invalid"
    if not has_page or (counts and max(counts) <= 0):
        return False, "empty_pdf_pages"
    return True, "ok"


def validate_document_structure(path: Path, *, blank_template: bool = False) -> tuple[bool, str]:
    """Validate structural integrity of OOXML (`.docx`/`.pptx`/`.xlsx`) and `.pdf` deliverables.

    Returns `(True, "ok")` for verified structures or unsupported extensions (non-document files
    are checked by callers' basic validators), and `(False, error_code)` when structural checks fail.
    """
    suffix = path.suffix.lower()
    try:
        if suffix in _OFFICE:
            return _office(path, *_OFFICE[suffix], blank_template)
        if suffix == ".pdf":
            return validate_pdf(path)
    except (BadZipFile, ET.ParseError, KeyError, OSError, UnicodeDecodeError, ValueError):
        return False, f"office_structure_invalid:{suffix}" if suffix in _OFFICE else "pdf_structure_invalid"
    return True, "ok"


def document_structure_matches(path: Path, *, blank_template: bool = False) -> bool:
    """Boolean convenience wrapper around `validate_document_structure`."""
    if path.suffix.lower() not in _OFFICE and path.suffix.lower() != ".pdf":
        return False
    ok, _ = validate_document_structure(path, blank_template=blank_template)
    return ok
