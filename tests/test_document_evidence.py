"""Tests for zero-dependency bounded OOXML/PDF structural validation and slow-brain self-repair feedback."""

from __future__ import annotations

import asyncio
import zipfile
import zlib
from pathlib import Path

from freefall.providers.tool_stream import ToolCall
from freefall.stardive.agent_os.conversation import ConversationCoordinator
from freefall.stardive.agent_os.models import TaskRecord
from freefall.stardive.agent_os.store import AgentOSStore
from freefall.stardive.context import ColdMemoryStore
from freefall.stardive.engines.base import ObservedDesktopToolGate
from freefall.stardive.engines.document_evidence import (
    document_structure_matches,
    repair_hint_for_error,
    validate_document_structure,
)
from freefall.stardive.engines.native.protocol import ToolContext
from freefall.stardive.engines.native.tools import build_default_tool_registry, validate_artifact_file

_REL_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"


def _write_zip(path: Path, entries: dict[str, bytes]) -> Path:
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, data in entries.items():
            zf.writestr(name, data)
    return path


def _make_pptx(path: Path, *, slide_body: str) -> Path:
    return _write_zip(
        path,
        {
            "[Content_Types].xml": (
                b'<?xml version="1.0" encoding="UTF-8"?>'
                b'<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
                b'<Override PartName="/ppt/presentation.xml" '
                b'ContentType="application/vnd.openxmlformats-officedocument.presentationml.presentation.main+xml"/>'
                b"</Types>"
            ),
            "ppt/presentation.xml": (
                f'<?xml version="1.0" encoding="UTF-8"?>'
                f'<p:presentation xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" '
                f'xmlns:r="{_REL_NS}">'
                f'<p:sldIdLst><p:sldId id="256" r:id="rId1"/></p:sldIdLst>'
                f"</p:presentation>"
            ).encode("utf-8"),
            "ppt/_rels/presentation.xml.rels": (
                f'<?xml version="1.0" encoding="UTF-8"?>'
                f'<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                f'<Relationship Id="rId1" Type="{_REL_NS}/slide" Target="slides/slide1.xml"/>'
                f"</Relationships>"
            ).encode("utf-8"),
            "ppt/slides/slide1.xml": (
                f'<?xml version="1.0" encoding="UTF-8"?>'
                f'<p:sld xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" '
                f'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">'
                f"<p:cSld><p:spTree>{slide_body}</p:spTree></p:cSld></p:sld>"
            ).encode("utf-8"),
        },
    )


def _make_xlsx(path: Path, *, sheet_rows: str) -> Path:
    return _write_zip(
        path,
        {
            "[Content_Types].xml": (
                b'<?xml version="1.0" encoding="UTF-8"?>'
                b'<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
                b'<Override PartName="/xl/workbook.xml" '
                b'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
                b"</Types>"
            ),
            "xl/workbook.xml": (
                f'<?xml version="1.0" encoding="UTF-8"?>'
                f'<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
                f'xmlns:r="{_REL_NS}">'
                f'<sheets><sheet name="Sheet1" sheetId="1" r:id="rId1"/></sheets>'
                f"</workbook>"
            ).encode("utf-8"),
            "xl/_rels/workbook.xml.rels": (
                f'<?xml version="1.0" encoding="UTF-8"?>'
                f'<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                f'<Relationship Id="rId1" Type="{_REL_NS}/worksheet" Target="worksheets/sheet1.xml"/>'
                f"</Relationships>"
            ).encode("utf-8"),
            "xl/worksheets/sheet1.xml": (
                f'<?xml version="1.0" encoding="UTF-8"?>'
                f'<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
                f"<sheetData>{sheet_rows}</sheetData></worksheet>"
            ).encode("utf-8"),
        },
    )


def _make_docx(path: Path, *, body_xml: str) -> Path:
    return _write_zip(
        path,
        {
            "[Content_Types].xml": (
                b'<?xml version="1.0" encoding="UTF-8"?>'
                b'<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
                b'<Override PartName="/word/document.xml" '
                b'ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
                b"</Types>"
            ),
            "word/document.xml": (
                f'<?xml version="1.0" encoding="UTF-8"?>'
                f'<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
                f"<w:body>{body_xml}</w:body></w:document>"
            ).encode("utf-8"),
        },
    )


def _make_minimal_pdf(path: Path, *, count: int = 1, include_page: bool = True, include_eof: bool = True, encrypt: bool = False) -> Path:
    parts = [
        b"%PDF-1.4\n",
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        f"2 0 obj\n<< /Type /Pages /Count {count} /Kids [3 0 R] >>\nendobj\n".encode("ascii"),
    ]
    if include_page:
        parts.append(b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] >>\nendobj\n")
    trailer_extra = b" /Encrypt 4 0 R" if encrypt else b""
    parts.append(b"xref\n0 4\n0000000000 65535 f \ntrailer\n<< /Size 4 /Root 1 0 R" + trailer_extra + b" >>\nstartxref\n120\n")
    if include_eof:
        parts.append(b"%%EOF\n")
    path.write_bytes(b"".join(parts))
    return path


def test_pptx_accepts_shape_and_rejects_empty_slide(tmp_path: Path):
    good = _make_pptx(tmp_path / "good.pptx", slide_body="<p:sp><p:txBody><a:p><a:r><a:t>Hello</a:t></a:r></a:p></p:txBody></p:sp>")
    assert validate_document_structure(good) == (True, "ok")
    assert document_structure_matches(good) is True

    empty = _make_pptx(tmp_path / "empty.pptx", slide_body="")
    ok, err = validate_document_structure(empty)
    assert not ok and err == "empty_pptx_slide"
    assert validate_artifact_file(empty) == (False, "empty_pptx_slide")


def test_xlsx_distinguishes_real_data_from_styled_empty_sheet(tmp_path: Path):
    styled_empty = _make_xlsx(tmp_path / "styled.xlsx", sheet_rows='<row r="1"><c r="A1" s="1"/></row>')
    assert validate_document_structure(styled_empty) == (False, "empty_xlsx_workbook")
    assert validate_document_structure(styled_empty, blank_template=True) == (True, "ok")

    with_value = _make_xlsx(tmp_path / "data.xlsx", sheet_rows='<row r="1"><c r="A1"><v>42</v></c></row>')
    assert validate_document_structure(with_value) == (True, "ok")

    with_inline = _make_xlsx(
        tmp_path / "inline.xlsx",
        sheet_rows='<row r="1"><c r="A1" t="inlineStr"><is><t>季度营收</t></is></c></row>',
    )
    assert validate_document_structure(with_inline) == (True, "ok")


def test_docx_accepts_text_or_drawing_and_rejects_empty_and_xxe(tmp_path: Path):
    good = _make_docx(tmp_path / "good.docx", body_xml="<w:p><w:r><w:t>项目方案</w:t></w:r></w:p>")
    assert validate_document_structure(good) == (True, "ok")

    empty = _make_docx(tmp_path / "empty.docx", body_xml="<w:p/>")
    assert validate_document_structure(empty) == (False, "empty_docx_document")

    xxe = _write_zip(
        tmp_path / "xxe.docx",
        {
            "[Content_Types].xml": (
                b'<?xml version="1.0"?><!DOCTYPE foo [<!ENTITY xxe "boom">]>'
                b'<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
                b'<Override PartName="/word/document.xml" '
                b'ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
                b"</Types>"
            ),
            "word/document.xml": b"<document/>",
        },
    )
    ok, err = validate_document_structure(xxe)
    assert not ok and err == "office_structure_invalid:.docx"


def test_pdf_validates_classic_and_compressed_objstm_and_rejects_corrupt(tmp_path: Path):
    good = _make_minimal_pdf(tmp_path / "good.pdf")
    assert validate_document_structure(good) == (True, "ok")
    assert validate_artifact_file(good) == (True, "ok")

    # PDF 1.5+ compressed /ObjStm carrying Catalog, Pages, and Page objects.
    objstm_payload = zlib.compress(
        b"1 0 2 45 3 95 << /Type /Catalog /Pages 2 0 R >> << /Type /Pages /Count 1 /Kids [3 0 R] >> << /Type /Page /Parent 2 0 R >>"
    )
    compressed_pdf = tmp_path / "compressed.pdf"
    compressed_pdf.write_bytes(
        b"%PDF-1.7\n10 0 obj\n<< /Type /ObjStm /N 3 /First 15 /Filter /FlateDecode >>\nstream\n"
        + objstm_payload
        + b"\nendstream\nendobj\n<< /Type /XRef >>\nstartxref\n200\n%%EOF\n"
    )
    assert validate_document_structure(compressed_pdf) == (True, "ok")

    truncated = _make_minimal_pdf(tmp_path / "truncated.pdf", include_eof=False)
    assert validate_document_structure(truncated) == (False, "truncated_pdf_missing_eof")

    encrypted = _make_minimal_pdf(tmp_path / "encrypted.pdf", encrypt=True)
    assert validate_document_structure(encrypted) == (False, "encrypted_pdf_unsupported")

    zero_pages = _make_minimal_pdf(tmp_path / "empty.pdf", count=0, include_page=False)
    assert validate_document_structure(zero_pages) == (False, "empty_pdf_pages")

    stub = tmp_path / "stub.pdf"
    stub.write_bytes(b"%PDF-1.4\nhello\n%%EOF\n")
    assert validate_document_structure(stub) == (False, "pdf_structure_invalid")


def test_native_artifact_register_returns_self_repair_hint_and_accepts_repaired_file(tmp_path: Path):
    cold = ColdMemoryStore(":memory:")
    store = AgentOSStore(cold)
    try:
        coordinator = ConversationCoordinator(store)
        matter = store.upsert_matter(matter_id="M-doc", title="季度汇报")
        task = TaskRecord(task_id="t_doc_1", matter_id=matter.matter_id, goal="制作季度汇报PPT", status="running")
        ctx = ToolContext(
            task=task,
            run_id="run_doc_1",
            workdir=tmp_path,
            privacy_epoch=store.privacy_epoch(),
            coordinator=coordinator,
            tool_gate=ObservedDesktopToolGate(coordinator),
        )
        registry = build_default_tool_registry()

        deck_path = _make_pptx(tmp_path / "report.pptx", slide_body="")
        first = asyncio.run(
            registry.execute(ToolCall(call_id="c1", name="artifact_register", arguments={"path": "report.pptx", "title": "季度汇报"}), ctx)
        )
        assert first.ok is False
        assert first.error == "empty_pptx_slide"
        assert "请修复并重新保存后再调用 artifact_register" in first.output
        assert repair_hint_for_error("empty_pptx_slide") in first.output
        assert not ctx.registered_artifacts

        # Slow brain repairs the PPTX with real slide content and re-registers cleanly.
        _make_pptx(deck_path, slide_body="<p:sp><p:txBody><a:p><a:r><a:t>Q4 增长 35%</a:t></a:r></a:p></p:txBody></p:sp>")
        second = asyncio.run(
            registry.execute(ToolCall(call_id="c2", name="artifact_register", arguments={"path": "report.pptx", "title": "季度汇报"}), ctx)
        )
        assert second.ok is True
        assert second.registered_artifact is not None
        assert len(ctx.registered_artifacts) == 1
    finally:
        cold.close()
