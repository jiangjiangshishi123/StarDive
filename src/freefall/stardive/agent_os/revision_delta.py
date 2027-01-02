"""Silent Human-Agent output revision delta memory & local manual-edit diff engine.

Phase 1 + Phase 2 combined:
- Captures bounded, zero-dependency, sanitized structural skeletons when StarDive delivers local files.
- Phase 1 (Dialogue Revisions): compares v1 -> user critiques / hot steer -> v2/final to build a compact
  3-section revision delta card (`agent_draft_issues`, `user_critiques`, `final_adopted_traits`).
- Phase 2 (Local Manual-Edit Diff): silently checks ONLY StarDive's own previously registered local
  artifact files; when `sha256` changes because the user manually edited and saved the file in PowerPoint,
  Word, Excel, or an editor, computes bounded structural & text diffs without ever asking the user.
- Anti-overfit silent promotion: single-task observations stay matter-scoped in `candidates`; only
  abstract, client-agnostic style signals confirmed across >= 2 distinct tasks/matters silently promote
  into `SkillPlaybookRecord.patterns`, attached on demand during `skill_load(skill_id)` (zero L0 bloat).
- Conflict-only pre-flight nudge: only when the latest revision directly contradicts a promoted
  orthogonal style dimension does `PreFlightAlignment` surface a 1-line quick choice.
"""

from __future__ import annotations

import difflib
import hashlib
import posixpath
import re
import time
import uuid
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from io import BytesIO
from pathlib import Path
from typing import Any
from xml.etree import ElementTree as ET
from zipfile import ZIP_DEFLATED, ZIP_STORED, BadZipFile, ZipFile

from freefall.stardive.agent_os.delivery_identity import delivery_identity as identify_delivery
from freefall.stardive.agent_os.delivery_identity import read_delivery
from freefall.stardive.agent_os.models import (
    ArtifactRecord,
    ArtifactSnapshot,
    RevisionDeltaRecord,
    SkillPlaybookRecord,
    TaskRecord,
)
from freefall.stardive.agent_os.store import AgentOSStore, _is_unsafe_memory_text
from freefall.stardive.context import redact_memory_text

_MAX_INSPECT_BYTES = 16 << 20
_MAX_TEXT_BYTES = 512 << 10
_XML_PART_LIMIT = 2 << 20
_MAX_SLIDES = 30
_MAX_PARAGRAPHS = 160
_MAX_SHEETS = 6
_MAX_OUTLINE_CHARS = 1800
_MAX_DIFF_CHARS = 700
_PROMOTE_DISTINCT_TASKS = 2
_MAX_PLAYBOOK_PATTERNS = 6

_REL_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"

_BULLET_LINE_RE = re.compile(r"^\s*(?:[-*•·▪▸–—]|\d{1,2}[.)、]|[一二三四五六七八九十]+[、.])\s+\S")
_MD_HEADING_RE = re.compile(r"^\s{0,3}(#{1,4})\s+(.+?)\s*$")
_HTML_HEADING_RE = re.compile(r"<h[1-3][^>]*>(.*?)</h[1-3]>", re.I | re.S)
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_HTML_LI_RE = re.compile(r"<li\b", re.I)

_CONCLUSION_HEADING_RE = re.compile(
    r"(?:核心结论|总[结結]|概览|关键数据|核心数据|核心指标|执行摘要|摘要|要点|summary|takeaway|tl;dr|key\s+(?:findings|metrics|results)|conclusion)",
    re.I,
)

# Orthogonal style dimensions used for both silent promotion and genuine conflict detection.
# Each entry: (dimension, polarity, canonical_chinese_rule, opposite_polarity)
_STYLE_CATALOG: dict[tuple[str, str], tuple[str, str]] = {
    ("brevity", "concise"): ("控制篇幅精简，每页/每段聚焦核心短句与 3 条以内要点，避免大段堆字", "detailed"),
    ("brevity", "detailed"): ("保留充分背景与完整细节展开，不要过度删减正文说明", "concise"),
    ("format", "bulletized"): ("优先用分点列表和短标题组织内容，方便一眼扫读", "prose"),
    ("format", "prose"): ("优先用连贯自然段叙述，减少碎片化列表", "bulletized"),
    ("structure", "conclusion_first"): ("核心结论与关键数据前置到开篇或页面最上方，先结论后论据", "narrative_first"),
    ("structure", "narrative_first"): ("按背景铺垫到过程推导再到结论的顺叙方式展开", "conclusion_first"),
    ("tone", "minimal_business"): ("保持克制极简商务表达与配色，避免高饱和大红与花哨堆砌", "vivid_festive"),
    ("tone", "vivid_festive"): ("采用鲜明暖色与更有感染力的活泼表达风格", "minimal_business"),
    ("visual", "visual_rich"): ("适当搭配图表、表格或图示承载数据，减少纯文字页面", "text_only"),
}

_CONFLICT_LABELS: dict[tuple[str, str], str] = {
    ("brevity", "concise"): "精简要点风",
    ("brevity", "detailed"): "详细展开风",
    ("format", "bulletized"): "分点清单风",
    ("format", "prose"): "连贯正文风",
    ("structure", "conclusion_first"): "结论数据前置",
    ("structure", "narrative_first"): "顺叙铺垫展开",
    ("tone", "minimal_business"): "极简商务风",
    ("tone", "vivid_festive"): "暖色活泼风",
}

_CRITIQUE_PATTERNS: tuple[tuple[re.Pattern[str], str, str], ...] = (
    (
        re.compile(
            r"(?:太[长長啰囉]嗦|字太[多满滿]|精[简簡]|删[掉减減]一半|砍[掉减減]|短一点|言[简簡]意赅|三[条條]要点|不要大段|简洁)",
            re.I,
        ),
        "brevity",
        "concise",
    ),
    (
        re.compile(r"(?:太[简簡]略|写[详詳][细細]|展[开開][讲講]|补全[细細][节節]|多写一点|写全|丰富内容)", re.I),
        "brevity",
        "detailed",
    ),
    (
        re.compile(r"(?:改成?分点|列成要点|要点化|用列表|bullet|一条一条)", re.I),
        "format",
        "bulletized",
    ),
    (
        re.compile(r"(?:写成自然段|别用列表|连贯正文|整段叙述)", re.I),
        "format",
        "prose",
    ),
    (
        re.compile(r"(?:[结結][论論]放前面|[结結][论論]前置|[数數]据放前面|先[说說][结結][论論]|把重点提前面|先[给給][结結][论論])", re.I),
        "structure",
        "conclusion_first",
    ),
    (
        re.compile(r"(?:先[讲講]背景|按时间顺序|顺着[讲講]|逐步推导)", re.I),
        "structure",
        "narrative_first",
    ),
    (
        re.compile(r"(?:极[简簡]|商务风|别用大红|禁[止用]?红色|改成?深蓝|素雅|克制一点|不要花哨)", re.I),
        "tone",
        "minimal_business",
    ),
    (
        re.compile(r"(?:喜庆|暖红|活泼一点|更有感染力|热[烈鬧]一点|鲜艳)", re.I),
        "tone",
        "vivid_festive",
    ),
    (
        re.compile(r"(?:加[图圖]表|放表格|左[图圖]右文|多用[图圖]示)", re.I),
        "visual",
        "visual_rich",
    ),
)

_SKILL_HINTS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"(?:ppt|pptx|幻灯片|演示文稿|汇报片|路演|slides?|deck)", re.I), "ppt-deck"),
    (re.compile(r"(?:视频|剪辑|字幕|配音|成片|mp4|ffmpeg|video)", re.I), "video-edit"),
    (re.compile(r"(?:word|docx|文档|方案|报告|企划书)", re.I), "docx-doc"),
    (re.compile(r"(?:excel|xlsx|表格|透视表|财务表|数据表|csv)", re.I), "xlsx-sheet"),
    (re.compile(r"(?:周报|复盘|总结|文章|邮件|长文|纪要|润色)", re.I), "longform"),
)


def infer_skill_id(
    *,
    artifact_type: str = "",
    loaded_skills: Iterable[str] = (),
    goal_text: str = "",
) -> str:
    """Resolve a stable skill bucket for attaching cross-matter personal playbooks."""
    for sid in loaded_skills:
        cleaned = str(sid or "").strip().lower()
        if cleaned:
            return cleaned
    atype = (artifact_type or "").strip().lower().lstrip(".")
    if atype in ("pptx", "ppt", "slides"):
        return "ppt-deck"
    if atype in ("mp4", "mov", "mkv", "webm", "video"):
        return "video-edit"
    if atype in ("docx", "doc"):
        return "docx-doc"
    if atype in ("xlsx", "xls", "csv"):
        return "xlsx-sheet"
    if atype == "pdf":
        return "pdf-doc"
    if atype in ("md", "markdown", "txt", "html", "htm", "longform"):
        return "longform"
    for pat, sid in _SKILL_HINTS:
        if pat.search(goal_text or ""):
            return sid
    return "general"


def canonical_style_signal(dimension: str, polarity: str) -> tuple[str, str, str] | None:
    entry = _STYLE_CATALOG.get((dimension, polarity))
    if entry is None:
        return None
    return (dimension, polarity, entry[0])


def opposite_polarity(dimension: str, polarity: str) -> str:
    entry = _STYLE_CATALOG.get((dimension, polarity))
    return entry[1] if entry is not None else ""


def style_label(dimension: str, polarity: str) -> str:
    return _CONFLICT_LABELS.get((dimension, polarity), f"{dimension}:{polarity}")


def extract_critique_style_signals(texts: Sequence[str]) -> tuple[tuple[str, str, str], ...]:
    """Extract abstract, client-agnostic style/structure preferences from user critiques or steer notes."""
    seen: dict[str, tuple[str, str, str]] = {}
    for raw in texts:
        text = (raw or "").strip()
        if not text or _is_unsafe_memory_text(text):
            continue
        for pat, dim, pol in _CRITIQUE_PATTERNS:
            if pat.search(text):
                sig = canonical_style_signal(dim, pol)
                if sig is not None:
                    seen[dim] = sig
    return tuple(seen.values())


@dataclass(frozen=True)
class DocumentSkeleton:
    """Bounded structural & quantitative digest of a local deliverable (zero private raw dumps)."""

    artifact_type: str
    content_hash: str
    units: int
    total_chars: int
    avg_chars_per_unit: int
    bullet_count: int
    media_count: int
    headings: tuple[str, ...] = ()
    outline_text: str = ""

    def to_metrics(self) -> dict[str, Any]:
        return {
            "units": self.units,
            "total_chars": self.total_chars,
            "avg_chars_per_unit": self.avg_chars_per_unit,
            "bullet_count": self.bullet_count,
            "media_count": self.media_count,
            "headings": list(self.headings[:20]),
        }

    @classmethod
    def from_snapshot(cls, snap: ArtifactSnapshot) -> DocumentSkeleton:
        m = snap.metrics or {}
        headings = tuple(str(h) for h in (m.get("headings") or []) if str(h).strip())
        return cls(
            artifact_type=snap.artifact_type,
            content_hash=snap.content_hash,
            units=int(m.get("units") or 0),
            total_chars=int(m.get("total_chars") or 0),
            avg_chars_per_unit=int(m.get("avg_chars_per_unit") or 0),
            bullet_count=int(m.get("bullet_count") or 0),
            media_count=int(m.get("media_count") or 0),
            headings=headings,
            outline_text=snap.outline_text,
        )


@dataclass(frozen=True)
class SkeletonDiff:
    """Objective structural & density diff between Agent draft and user-adopted final version."""

    summary_lines: tuple[str, ...]
    style_signals: tuple[tuple[str, str, str], ...]
    text_diff_excerpt: str = ""

    @property
    def has_changes(self) -> bool:
        return bool(self.summary_lines or self.style_signals or self.text_diff_excerpt)


def _sha256_file(path: Path, *, max_bytes: int = _MAX_INSPECT_BYTES) -> str | None:
    try:
        st = path.stat()
    except OSError:
        return None
    if not path.is_file() or st.st_size <= 0 or st.st_size > max_bytes:
        return None
    h = hashlib.sha256()
    read_total = 0
    try:
        with path.open("rb") as fh:
            while True:
                chunk = fh.read(65536)
                if not chunk:
                    break
                read_total += len(chunk)
                if read_total > max_bytes:
                    return None
                h.update(chunk)
    except OSError:
        return None
    return h.hexdigest()


def _read_zip_xml(zf: ZipFile, name: str) -> ET.Element | None:
    try:
        info = zf.getinfo(name)
    except KeyError:
        return None
    if info.compress_type not in (ZIP_STORED, ZIP_DEFLATED) or max(info.file_size, info.compress_size) > _XML_PART_LIMIT:
        return None
    try:
        with zf.open(info) as part:
            raw = part.read(_XML_PART_LIMIT + 1).decode("utf-8-sig", errors="replace")
    except Exception:
        return None
    if len(raw.encode("utf-8")) > _XML_PART_LIMIT or "<!DOCTYPE" in raw or "<!ENTITY" in raw:
        return None
    try:
        return ET.fromstring(raw)
    except ET.ParseError:
        return None


def _resolve_zip_target(base_dir: str, target: str) -> str | None:
    if not target or target.startswith("//") or "\\" in target:
        return None
    joined = posixpath.normpath(posixpath.join(base_dir, target)).removeprefix("/")
    if joined == ".." or joined.startswith("../"):
        return None
    return joined


def _safe_clean_line(text: str, *, limit: int = 80) -> str:
    compact = " ".join((text or "").split())
    if not compact:
        return ""
    return redact_memory_text(compact, limit=limit)


def _extract_pptx_skeleton(path: Path | BytesIO, digest: str) -> DocumentSkeleton | None:
    try:
        with ZipFile(path, "r") as zf:
            pres = _read_zip_xml(zf, "ppt/presentation.xml")
            rels = _read_zip_xml(zf, "ppt/_rels/presentation.xml.rels")
            if pres is None or rels is None:
                return None
            rel_map: dict[str, str] = {}
            for rel in rels.findall("{*}Relationship"):
                rid = rel.attrib.get("Id", "")
                target = rel.attrib.get("Target", "")
                resolved = _resolve_zip_target("ppt", target)
                if rid and resolved:
                    rel_map[rid] = resolved

            slide_paths: list[str] = []
            for sld_id in pres.findall(".//{*}sldIdLst/{*}sldId"):
                rid = sld_id.attrib.get(f"{{{_REL_NS}}}id", "")
                if rid in rel_map:
                    slide_paths.append(rel_map[rid])
                if len(slide_paths) >= _MAX_SLIDES:
                    break
            if not slide_paths:
                return None

            headings: list[str] = []
            outline_lines: list[str] = []
            total_chars = 0
            bullet_count = 0
            media_count = 0
            for idx, spath in enumerate(slide_paths, start=1):
                slide = _read_zip_xml(zf, spath)
                if slide is None:
                    continue
                paragraphs: list[str] = []
                for p_el in slide.findall(".//{*}p"):
                    runs = ["".join(t.itertext()) for t in p_el.findall(".//{*}t")]
                    ptext = " ".join("".join(runs).split())
                    if ptext:
                        paragraphs.append(ptext)
                slide_text = "\n".join(paragraphs)
                if _is_unsafe_memory_text(slide_text):
                    return None
                s_chars = sum(len(p) for p in paragraphs)
                total_chars += s_chars
                s_bullets = sum(1 for p in paragraphs[1:] if _BULLET_LINE_RE.match(p) or len(p) <= 45)
                if len(paragraphs) >= 3:
                    bullet_count += max(s_bullets, len(paragraphs) - 1)
                else:
                    bullet_count += sum(1 for p in paragraphs if _BULLET_LINE_RE.match(p))
                media_count += len(slide.findall(".//{*}pic")) + len(slide.findall(".//{*}tbl")) + len(slide.findall(".//{*}chart"))
                title = _safe_clean_line(paragraphs[0], limit=60) if paragraphs else f"第{idx}页"
                headings.append(title)
                body_preview = " | ".join(_safe_clean_line(p, limit=40) for p in paragraphs[1:4])
                line = f"P{idx} [{s_chars}字/{max(0, len(paragraphs)-1)}段] {title}"
                if body_preview:
                    line += f" :: {body_preview}"
                outline_lines.append(line)

            units = len(slide_paths)
            avg_chars = round(total_chars / units) if units else 0
            outline = redact_memory_text("\n".join(outline_lines), limit=_MAX_OUTLINE_CHARS, preserve_newlines=True)
            return DocumentSkeleton(
                artifact_type="pptx",
                content_hash=digest,
                units=units,
                total_chars=total_chars,
                avg_chars_per_unit=avg_chars,
                bullet_count=bullet_count,
                media_count=media_count,
                headings=tuple(headings),
                outline_text=outline,
            )
    except (BadZipFile, OSError):
        return None


def _extract_docx_skeleton(path: Path | BytesIO, digest: str) -> DocumentSkeleton | None:
    try:
        with ZipFile(path, "r") as zf:
            doc = _read_zip_xml(zf, "word/document.xml")
            if doc is None:
                return None
            headings: list[str] = []
            outline_lines: list[str] = []
            paras = 0
            total_chars = 0
            bullet_count = 0
            for p_el in doc.findall(".//{*}body/{*}p"):
                runs = ["".join(t.itertext()) for t in p_el.findall(".//{*}t")]
                ptext = " ".join("".join(runs).split())
                if not ptext:
                    continue
                if _is_unsafe_memory_text(ptext):
                    return None
                paras += 1
                total_chars += len(ptext)
                pstyle_el = p_el.find(".//{*}pPr/{*}pStyle")
                style_val = str(pstyle_el.attrib.get(next(iter(pstyle_el.attrib), ""), "")) if pstyle_el is not None else ""
                has_num = p_el.find(".//{*}pPr/{*}numPr") is not None
                if has_num or _BULLET_LINE_RE.match(ptext):
                    bullet_count += 1
                is_heading = "heading" in style_val.lower() or "标题" in style_val or (len(ptext) <= 32 and paras == 1)
                if is_heading:
                    h = _safe_clean_line(ptext, limit=60)
                    headings.append(h)
                    outline_lines.append(f"H: {h}")
                elif len(outline_lines) < 30:
                    outline_lines.append(f"P[{len(ptext)}字]: {_safe_clean_line(ptext, limit=64)}")
                if paras >= _MAX_PARAGRAPHS:
                    break
            media_count = len(doc.findall(".//{*}tbl")) + len(doc.findall(".//{*}drawing"))
            avg_chars = round(total_chars / paras) if paras else 0
            outline = redact_memory_text("\n".join(outline_lines), limit=_MAX_OUTLINE_CHARS, preserve_newlines=True)
            return DocumentSkeleton(
                artifact_type="docx",
                content_hash=digest,
                units=paras,
                total_chars=total_chars,
                avg_chars_per_unit=avg_chars,
                bullet_count=bullet_count,
                media_count=media_count,
                headings=tuple(headings[:20]),
                outline_text=outline,
            )
    except (BadZipFile, OSError):
        return None


def _extract_xlsx_skeleton(path: Path | BytesIO, digest: str) -> DocumentSkeleton | None:
    try:
        with ZipFile(path, "r") as zf:
            wb = _read_zip_xml(zf, "xl/workbook.xml")
            if wb is None:
                return None
            sheet_names = [
                _safe_clean_line(s.attrib.get("name", ""), limit=48)
                for s in wb.findall(".//{*}sheets/{*}sheet")[:_MAX_SHEETS]
            ]
            sheet_names = [s for s in sheet_names if s]
            if not sheet_names:
                return None
            total_cells = 0
            outline_lines: list[str] = []
            for idx, name in enumerate(sheet_names, start=1):
                ws = _read_zip_xml(zf, f"xl/worksheets/sheet{idx}.xml")
                rows = len(ws.findall(".//{*}sheetData/{*}row")) if ws is not None else 0
                cells = len(ws.findall(".//{*}sheetData/{*}row/{*}c")) if ws is not None else 0
                total_cells += cells
                outline_lines.append(f"Sheet{idx}: {name} ({rows}行/{cells}单元格)")
            outline = redact_memory_text("\n".join(outline_lines), limit=_MAX_OUTLINE_CHARS, preserve_newlines=True)
            return DocumentSkeleton(
                artifact_type="xlsx",
                content_hash=digest,
                units=len(sheet_names),
                total_chars=total_cells,
                avg_chars_per_unit=round(total_cells / len(sheet_names)),
                bullet_count=0,
                media_count=len(sheet_names),
                headings=tuple(sheet_names),
                outline_text=outline,
            )
    except (BadZipFile, OSError):
        return None


def _extract_text_skeleton(path: Path | BytesIO, digest: str, suffix: str) -> DocumentSkeleton | None:
    try:
        data = path.read_bytes() if isinstance(path, Path) else path.getvalue()
        raw = data[:_MAX_TEXT_BYTES].decode("utf-8", errors="replace")
    except OSError:
        return None
    if _is_unsafe_memory_text(raw):
        return None

    headings: list[str] = []
    bullet_count = 0
    media_count = 0
    if suffix in (".html", ".htm"):
        for m in _HTML_HEADING_RE.finditer(raw):
            clean = _safe_clean_line(_HTML_TAG_RE.sub(" ", m.group(1)), limit=60)
            if clean:
                headings.append(clean)
        bullet_count = len(_HTML_LI_RE.findall(raw))
        media_count = len(re.findall(r"<(?:table|svg|img|canvas)\b", raw, re.I))
        plain = _HTML_TAG_RE.sub("\n", raw)
    else:
        plain = raw
        media_count = len(re.findall(r"!\[[^\]]*\]\([^)]+\)|^\|.+\|$", raw, re.M))

    blocks: list[str] = []
    outline_lines: list[str] = []
    for line in plain.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        m_h = _MD_HEADING_RE.match(stripped)
        if m_h:
            h = _safe_clean_line(m_h.group(2), limit=60)
            if h:
                headings.append(h)
                outline_lines.append(f"H: {h}")
            continue
        if _BULLET_LINE_RE.match(stripped):
            bullet_count += 1
        blocks.append(stripped)
        if len(outline_lines) < 35:
            outline_lines.append(f"L[{len(stripped)}字]: {_safe_clean_line(stripped, limit=64)}")
        if len(blocks) >= _MAX_PARAGRAPHS:
            break

    total_chars = sum(len(b) for b in blocks)
    units = max(1, len(blocks)) if (blocks or headings) else 0
    avg_chars = round(total_chars / units) if units else 0
    outline = redact_memory_text("\n".join(outline_lines), limit=_MAX_OUTLINE_CHARS, preserve_newlines=True)
    return DocumentSkeleton(
        artifact_type=suffix.lstrip(".") or "text",
        content_hash=digest,
        units=units,
        total_chars=total_chars,
        avg_chars_per_unit=avg_chars,
        bullet_count=bullet_count,
        media_count=media_count,
        headings=tuple(headings[:20]),
        outline_text=outline,
    )


def extract_document_skeleton(
    path: Path,
    *,
    artifact_type: str = "",
    max_bytes: int = _MAX_INSPECT_BYTES,
    checked_bytes: bytes | None = None,
) -> DocumentSkeleton | None:
    """For an identified delivery, parse only the bounded bytes already read from its handle."""
    if checked_bytes is not None and not 0 < len(checked_bytes) <= max_bytes:
        return None
    digest = (
        hashlib.sha256(checked_bytes).hexdigest()
        if checked_bytes is not None
        else _sha256_file(path, max_bytes=max_bytes)
    )
    if digest is None:
        return None
    source = BytesIO(checked_bytes) if checked_bytes is not None else path
    suffix = path.suffix.lower()
    if suffix == ".pptx":
        return _extract_pptx_skeleton(source, digest)
    if suffix == ".docx":
        return _extract_docx_skeleton(source, digest)
    if suffix == ".xlsx":
        return _extract_xlsx_skeleton(source, digest)
    if suffix == ".pdf":
        from freefall.stardive.engines.document_evidence import validate_pdf

        # PDF snapshots are only supported for a verified delivery.
        if checked_bytes is None or not validate_pdf(source)[0]:
            return None
        size_kb = max(1, len(checked_bytes) // 1024)
        return DocumentSkeleton(
            artifact_type="pdf",
            content_hash=digest,
            units=1,
            total_chars=size_kb,
            avg_chars_per_unit=size_kb,
            bullet_count=0,
            media_count=1,
            headings=(_safe_clean_line(path.stem, limit=60),),
            outline_text=f"PDF: {_safe_clean_line(path.stem, limit=60)} ({size_kb} KB)",
        )
    if suffix in (".md", ".markdown", ".txt", ".html", ".htm", ".csv"):
        return _extract_text_skeleton(source, digest, suffix)
    return DocumentSkeleton(
        artifact_type=(artifact_type or suffix.lstrip(".") or "file").lower(),
        content_hash=digest,
        units=1,
        total_chars=0,
        avg_chars_per_unit=0,
        bullet_count=0,
        media_count=0,
        headings=(_safe_clean_line(path.stem, limit=60),),
        outline_text=f"FILE: {_safe_clean_line(path.name, limit=64)}",
    )


def _conclusion_position(headings: Sequence[str]) -> int | None:
    for idx, h in enumerate(headings):
        if _CONCLUSION_HEADING_RE.search(h):
            return idx
    return None


def diff_document_skeletons(draft: DocumentSkeleton, final: DocumentSkeleton) -> SkeletonDiff:
    """Compute objective quantitative/structural changes and abstract style signals between draft and final."""
    summary: list[str] = []
    signals: dict[str, tuple[str, str, str]] = {}

    unit_name = {"pptx": "页", "docx": "段", "xlsx": "张表"}.get(final.artifact_type, "节")
    if draft.units > 0 and final.units > 0 and draft.units != final.units:
        summary.append(f"结构规模：{draft.units}{unit_name} → {final.units}{unit_name}")

    # Brevity / density shift
    if draft.avg_chars_per_unit >= 40 and final.avg_chars_per_unit > 0:
        ratio = final.avg_chars_per_unit / max(1, draft.avg_chars_per_unit)
        if ratio <= 0.72:
            pct = round((1.0 - ratio) * 100)
            summary.append(
                f"篇幅大幅精简：单{unit_name}均字数 {draft.avg_chars_per_unit} → {final.avg_chars_per_unit}（约精简 {pct}%）"
            )
            sig = canonical_style_signal("brevity", "concise")
            if sig:
                signals["brevity"] = sig
        elif ratio >= 1.35 and (final.avg_chars_per_unit - draft.avg_chars_per_unit) >= 35:
            pct = round((ratio - 1.0) * 100)
            summary.append(
                f"内容充分展开：单{unit_name}均字数 {draft.avg_chars_per_unit} → {final.avg_chars_per_unit}（约增加 {pct}%）"
            )
            sig = canonical_style_signal("brevity", "detailed")
            if sig:
                signals["brevity"] = sig

    # Bulletization vs prose shift
    if final.bullet_count >= max(3, draft.bullet_count + 3):
        summary.append(f"要点清单化增强：分点条目 {draft.bullet_count} → {final.bullet_count}")
        sig = canonical_style_signal("format", "bulletized")
        if sig:
            signals["format"] = sig
    elif draft.bullet_count >= 5 and final.bullet_count <= max(1, draft.bullet_count // 3):
        summary.append(f"改为连贯正文叙述：分点条目 {draft.bullet_count} → {final.bullet_count}")
        sig = canonical_style_signal("format", "prose")
        if sig:
            signals["format"] = sig

    # Conclusion-first reorder
    old_pos = _conclusion_position(draft.headings)
    new_pos = _conclusion_position(final.headings)
    if new_pos is not None and new_pos <= 1 and (old_pos is None or old_pos > new_pos):
        summary.append("结构顺序优化：核心结论/关键数据被前置到开篇靠前位置")
        sig = canonical_style_signal("structure", "conclusion_first")
        if sig:
            signals["structure"] = sig

    # Visual / table enrichment
    if final.media_count >= draft.media_count + 2:
        summary.append(f"视觉/表格承载增强：图表或表格元素 {draft.media_count} → {final.media_count}")
        sig = canonical_style_signal("visual", "visual_rich")
        if sig:
            signals["visual"] = sig

    # Heading diff summary (bounded, sanitized)
    added_h = [h for h in final.headings if h not in draft.headings][:4]
    removed_h = [h for h in draft.headings if h not in final.headings][:4]
    if added_h:
        summary.append("终稿新增/调整标题：" + "、".join(added_h))
    if removed_h:
        summary.append("终稿删减/替换标题：" + "、".join(removed_h))

    diff_lines = list(
        difflib.unified_diff(
            draft.outline_text.splitlines(),
            final.outline_text.splitlines(),
            fromfile="draft",
            tofile="final",
            lineterm="",
            n=1,
        )
    )
    compact_diff = "\n".join(line for line in diff_lines[2:] if line.startswith(("+", "-")))[:_MAX_DIFF_CHARS]
    compact_diff = redact_memory_text(compact_diff, limit=_MAX_DIFF_CHARS, preserve_newlines=True)

    return SkeletonDiff(
        summary_lines=tuple(summary),
        style_signals=tuple(signals.values()),
        text_diff_excerpt=compact_diff,
    )


def build_deterministic_delta_card(
    *,
    source_kind: str,
    critiques: Sequence[str],
    diff: SkeletonDiff | None,
) -> tuple[str, str, str, str]:
    """Build a compact 3-section delta card (`<= 500` chars) offline without requiring any LLM."""
    clean_critiques = [
        redact_memory_text(" ".join(c.split()), limit=120)
        for c in critiques
        if (c or "").strip() and not _is_unsafe_memory_text(c)
    ][:4]
    critique_text = "；".join(clean_critiques) if clean_critiques else (
        "用户直接手工修改并保存了本地交付文件（未在对话中额外说明）" if source_kind == "local_manual_edit" else "按对话反馈微调"
    )

    issue_parts: list[str] = []
    trait_parts: list[str] = []
    if diff is not None:
        for dim, pol, rule in diff.style_signals:
            if (dim, pol) == ("brevity", "concise"):
                issue_parts.append("初稿单页/单段文字偏多、信息密度偏散")
            elif (dim, pol) == ("brevity", "detailed"):
                issue_parts.append("初稿内容过于简略、缺少展开细节")
            elif (dim, pol) == ("structure", "conclusion_first"):
                issue_parts.append("初稿未把核心结论与数据放到最前面")
            elif (dim, pol) == ("format", "bulletized"):
                issue_parts.append("初稿偏长段文字，不够方便扫读")
            elif (dim, pol) == ("visual", "visual_rich"):
                issue_parts.append("初稿偏纯文本，缺少表格/图表承载")
            trait_parts.append(rule)
        for line in diff.summary_lines[:3]:
            if line not in trait_parts:
                trait_parts.append(line)

    for dim, pol, rule in extract_critique_style_signals(clean_critiques):
        if rule not in trait_parts:
            trait_parts.append(rule)
        if (dim, pol) == ("tone", "minimal_business"):
            issue_parts.append("初稿配色或语气偏花哨/不符合克制商务感")

    issues_str = "；".join(dict.fromkeys(issue_parts)) or "初稿与用户最终预期存在局部结构或表达偏差"
    traits_str = "；".join(dict.fromkeys(trait_parts)) or "以用户最新定稿结构和表达口径为准"

    md = (
        f"- 初稿问题：{issues_str}\n"
        f"- 用户修改：{critique_text}\n"
        f"- 终稿采纳特征：{traits_str}"
    )
    md = redact_memory_text(md, limit=500, preserve_newlines=True)
    return issues_str[:220], critique_text[:220], traits_str[:260], md


class RevisionDeltaEngine:
    """Coordinates silent artifact snapshotting, dialogue + local manual-edit diffs, and playbook promotion."""

    def __init__(self, store: AgentOSStore, *, is_enabled: Callable[[], bool] | None = None) -> None:
        self.store = store
        self._current = is_enabled or (lambda: True)
        self._generation = store.revision_generation()

    def _enabled(self) -> bool:
        return self._generation is not None and self.store.revision_generation() == self._generation and self._current()

    def on_artifact_registered(
        self,
        *,
        artifact: ArtifactRecord,
        path: Path,
        task: TaskRecord,
        loaded_skills: Iterable[str] = (),
        critiques: Sequence[str] = (),
        expected_privacy_epoch: int | None = None,
        delivery_identity: str | None = None,
    ) -> tuple[ArtifactSnapshot | None, RevisionDeltaRecord | None]:
        """Called silently right after `artifact_register` verifies a deliverable.

        1. Captures the bounded structural skeleton into `os_artifact_snapshots` (enabling Phase 2 diff later).
        2. If this updates a prior version (or follows user hot-steer critiques), immediately records a
           Phase 1 dialogue revision delta and updates silent playbook candidates/promotion.
        """
        if not self._enabled():
            return None, None
        data = None
        if delivery_identity is not None:
            data = read_delivery(path, delivery_identity, max_bytes=_MAX_INSPECT_BYTES, enabled=self._enabled)
            if data is None or hashlib.sha256(data).hexdigest() != artifact.content_hash:
                return None, None
        skill_id = infer_skill_id(
            artifact_type=artifact.artifact_type,
            loaded_skills=loaded_skills,
            goal_text=f"{artifact.title} {task.goal}",
        )
        prev_snap: ArtifactSnapshot | None = None
        if artifact.version >= 2:
            prev_snap = self.store.get_artifact_snapshot(artifact.artifact_id, version=artifact.version - 1)
        if prev_snap is None and artifact.derived_from:
            base_aid, _, version = artifact.derived_from.partition("@")
            if base_aid.strip():
                if delivery_identity is not None and version:
                    if version.isdecimal() and len(version) <= 18:
                        prev_snap = self.store.get_artifact_snapshot(base_aid.strip(), version=int(version))
                else:
                    prev_snap = self.store.get_artifact_snapshot(base_aid.strip())
        if delivery_identity is not None and prev_snap is not None and prev_snap.matter_id != artifact.matter_id:
            prev_snap = None
        if prev_snap is None and delivery_identity is None:
            resolved_loc = str(path.resolve()) if path.exists() else str(path)
            for cand in self.store.list_recent_artifact_snapshots(matter_id=artifact.matter_id, limit=25):
                if cand.artifact_id == artifact.artifact_id and cand.version >= artifact.version:
                    continue
                if artifact.matter_id is None and cand.task_id != task.task_id:
                    continue
                if "native_delivery" not in cand.metrics and cand.location in (str(path), resolved_loc):
                    prev_snap = cand
                    break

        skel = extract_document_skeleton(path, artifact_type=artifact.artifact_type, checked_bytes=data)
        if not self._enabled():
            return None, None
        new_snap: ArtifactSnapshot | None = None
        if skel is not None:
            metrics = skel.to_metrics()
            if delivery_identity is not None:
                if identify_delivery(path) != delivery_identity:
                    return None, None
                metrics.update(native_delivery=True, delivery_identity=delivery_identity)
            new_snap = self.store.upsert_artifact_snapshot(
                ArtifactSnapshot(
                    artifact_id=artifact.artifact_id,
                    version=artifact.version,
                    matter_id=artifact.matter_id,
                    task_id=artifact.task_id,
                    skill_id=skill_id,
                    artifact_type=artifact.artifact_type,
                    location=str(path),
                    content_hash=artifact.content_hash or skel.content_hash,
                    outline_text=skel.outline_text,
                    metrics=metrics,
                ),
                expected_privacy_epoch=expected_privacy_epoch,
            )

        if not self._enabled() or (delivery_identity is not None and new_snap is None):
            return new_snap, None
        clean_critiques = [c.strip() for c in critiques if (c or "").strip() and not _is_unsafe_memory_text(c)]
        should_record_delta = bool(clean_critiques or (prev_snap is not None and new_snap is not None))
        if not should_record_delta:
            return new_snap, None

        diff: SkeletonDiff | None = None
        if prev_snap is not None and skel is not None and prev_snap.content_hash != skel.content_hash:
            diff = diff_document_skeletons(DocumentSkeleton.from_snapshot(prev_snap), skel)
        if diff is not None and not diff.has_changes and not clean_critiques:
            return new_snap, None

        issues, crit_str, traits, md = build_deterministic_delta_card(
            source_kind="dialogue_revision",
            critiques=clean_critiques,
            diff=diff,
        )
        if not self._enabled():
            return new_snap, None
        delta = self.store.record_revision_delta(
            RevisionDeltaRecord(
                delta_id=f"D-{uuid.uuid4().hex[:8]}",
                matter_id=artifact.matter_id,
                task_id=task.task_id,
                artifact_id=artifact.artifact_id,
                skill_id=skill_id,
                source_kind="dialogue_revision",
                base_version=prev_snap.version if prev_snap is not None else max(1, artifact.version - 1),
                final_version=artifact.version,
                agent_draft_issues=issues,
                user_critiques=crit_str,
                final_adopted_traits=traits,
                delta_summary_md=md,
                final_content_hash=artifact.content_hash or (skel.content_hash if skel else ""),
            ),
            expected_privacy_epoch=expected_privacy_epoch,
        )
        if delta is not None:
            signals = list(diff.style_signals if diff is not None else ())
            signals.extend(extract_critique_style_signals(clean_critiques))
            if signals:
                self._update_playbook_signals(
                    skill_id=skill_id,
                    signals=signals,
                    task_id=task.task_id,
                    matter_id=artifact.matter_id,
                    expected_privacy_epoch=expected_privacy_epoch,
                )
        return new_snap, delta

    def scan_local_manual_edit(
        self,
        snapshot: ArtifactSnapshot,
        *,
        expected_privacy_epoch: int | None = None,
    ) -> RevisionDeltaRecord | None:
        """Phase 2: silently diff ONLY a previously StarDive-registered local file against user manual edits."""
        if not snapshot.location or not self._enabled() or snapshot.privacy_epoch != self.store.privacy_epoch():
            return None
        if expected_privacy_epoch is not None and expected_privacy_epoch != snapshot.privacy_epoch:
            return None
        path = Path(snapshot.location)
        data = None
        cur_hash: str | None
        identity = snapshot.metrics.get("delivery_identity")
        if "native_delivery" in snapshot.metrics or "delivery_identity" in snapshot.metrics:
            if snapshot.metrics.get("native_delivery") is not True or not isinstance(identity, str) or not identity:
                return None
            data = read_delivery(path, identity, max_bytes=_MAX_INSPECT_BYTES, enabled=self._enabled)
            if data is None:
                return None
            cur_hash = hashlib.sha256(data).hexdigest()
        else:
            # Pre-existing workspace registrations retain their original scan scope.
            try:
                if path.is_symlink() or not path.is_file():
                    return None
            except OSError:
                return None
            cur_hash = _sha256_file(path)
        if not self._enabled() or cur_hash is None or cur_hash == snapshot.content_hash:
            return None
        if self.store.has_revision_delta_for_hash(snapshot.artifact_id, cur_hash):
            return None

        cur_skel = extract_document_skeleton(path, artifact_type=snapshot.artifact_type, checked_bytes=data)
        if cur_skel is None:
            return None
        draft_skel = DocumentSkeleton.from_snapshot(snapshot)
        diff = diff_document_skeletons(draft_skel, cur_skel)
        if not diff.has_changes:
            return None

        issues, crit_str, traits, md = build_deterministic_delta_card(
            source_kind="local_manual_edit",
            critiques=(),
            diff=diff,
        )
        eff_epoch = expected_privacy_epoch if expected_privacy_epoch is not None else snapshot.privacy_epoch
        if not self._enabled() or (identity and identify_delivery(path) != identity):
            return None
        delta = self.store.record_revision_delta(
            RevisionDeltaRecord(
                delta_id=f"D-{uuid.uuid4().hex[:8]}",
                matter_id=snapshot.matter_id,
                task_id=snapshot.task_id,
                artifact_id=snapshot.artifact_id,
                skill_id=snapshot.skill_id or infer_skill_id(artifact_type=snapshot.artifact_type),
                source_kind="local_manual_edit",
                base_version=snapshot.version,
                final_version=snapshot.version,
                agent_draft_issues=issues,
                user_critiques=crit_str,
                final_adopted_traits=traits,
                delta_summary_md=md,
                final_content_hash=cur_hash,
            ),
            expected_privacy_epoch=eff_epoch,
        )
        if delta is not None and diff.style_signals:
            self._update_playbook_signals(
                skill_id=delta.skill_id,
                signals=diff.style_signals,
                task_id=snapshot.task_id
                if identity and snapshot.task_id
                else f"manual:{snapshot.artifact_id}:{cur_hash[:8]}",
                matter_id=snapshot.matter_id,
                expected_privacy_epoch=eff_epoch,
            )
        return delta

    def scan_manual_edit_for_artifact(self, artifact: ArtifactRecord) -> RevisionDeltaRecord | None:
        if not self._enabled():
            return None
        snap = self.store.get_artifact_snapshot(artifact.artifact_id, version=artifact.version)
        if snap is None:
            snap = self.store.get_artifact_snapshot(artifact.artifact_id)
            if snap is None or "native_delivery" in snap.metrics:
                return None
        return self.scan_local_manual_edit(snap, expected_privacy_epoch=self.store.privacy_epoch())

    def scan_recent_manual_edits(
        self,
        *,
        limit: int = 12,
        max_age_s: float = 14 * 86400.0,
    ) -> list[RevisionDeltaRecord]:
        """Background silent scan over recently delivered StarDive artifacts only."""
        if not self._enabled():
            return []
        epoch = self.store.privacy_epoch()
        snaps = self.store.list_recent_artifact_snapshots(limit=limit, max_age_s=max_age_s)
        found: list[RevisionDeltaRecord] = []
        for snap in snaps:
            if not self._enabled() or self.store.privacy_epoch() != epoch:
                break
            rec = self.scan_local_manual_edit(snap, expected_privacy_epoch=epoch)
            if rec is not None:
                found.append(rec)
        return found

    def _update_playbook_signals(
        self,
        *,
        skill_id: str,
        signals: Sequence[tuple[str, str, str]],
        task_id: str,
        matter_id: str | None,
        expected_privacy_epoch: int | None = None,
    ) -> SkillPlaybookRecord | None:
        norm_skill = (skill_id or "").strip().lower()
        if not self._enabled() or not norm_skill or not signals:
            return None
        cur = self.store.get_skill_playbook(norm_skill) or SkillPlaybookRecord(skill_id=norm_skill)
        patterns = [dict(p) for p in cur.patterns]
        candidates = [dict(c) for c in cur.candidates]
        conflict: dict[str, Any] | None = dict(cur.conflict) if isinstance(cur.conflict, dict) else None

        # Deduplicate signals within one revision by dimension (last wins)
        deduped: dict[str, tuple[str, str, str]] = {}
        for dim, pol, rule in signals:
            if dim and pol and rule:
                deduped[dim] = (dim, pol, rule)

        now = time.time()
        for dim, pol, rule in deduped.values():
            opp = opposite_polarity(dim, pol)
            existing_same = next((p for p in patterns if p.get("dim") == dim and p.get("pol") == pol), None)
            existing_opp = next((p for p in patterns if p.get("dim") == dim and p.get("pol") == opp), None)

            if existing_same is not None:
                existing_same["hits"] = int(existing_same.get("hits") or 1) + 1
                existing_same["updated_at"] = now
                # Re-affirming the established pattern resolves any prior conflict on this dimension.
                if isinstance(conflict, dict) and conflict.get("dim") == dim:
                    conflict = None
                continue

            if existing_opp is not None:
                # Contradicts an established multi-task habit -> record a concise conflict for Step 0 preflight
                # instead of silently flipping or nagging during normal tasks.
                conflict = {
                    "dim": dim,
                    "default_pol": opp,
                    "default_label": style_label(dim, opp),
                    "default_rule": str(existing_opp.get("rule") or ""),
                    "recent_pol": pol,
                    "recent_label": style_label(dim, pol),
                    "recent_rule": rule,
                    "source_matter_id": matter_id or "",
                    "note": (
                        f"你平时做这类内容偏「{style_label(dim, opp)}」，"
                        f"但上次改稿改成了「{style_label(dim, pol)}」"
                    ),
                }
                continue

            # Accumulate as silent candidate until confirmed across >= 2 distinct tasks/matters.
            cand = next((c for c in candidates if c.get("dim") == dim and c.get("pol") == pol), None)
            if cand is None:
                cand = {
                    "dim": dim,
                    "pol": pol,
                    "rule": rule,
                    "tasks": [task_id],
                    "matters": [matter_id] if matter_id else [],
                    "updated_at": now,
                }
                candidates.append(cand)
            else:
                tasks = list(cand.get("tasks") or [])
                if task_id not in tasks:
                    tasks.append(task_id)
                matters = list(cand.get("matters") or [])
                if matter_id and matter_id not in matters:
                    matters.append(matter_id)
                cand["tasks"] = tasks[-8:]
                cand["matters"] = matters[-8:]
                cand["updated_at"] = now

            if len(cand["tasks"]) >= _PROMOTE_DISTINCT_TASKS:
                patterns.append(
                    {
                        "dim": dim,
                        "pol": pol,
                        "rule": rule,
                        "hits": len(cand["tasks"]),
                        "updated_at": now,
                    }
                )
                candidates = [c for c in candidates if not (c.get("dim") == dim and c.get("pol") == pol)]

        patterns.sort(key=lambda p: (int(p.get("hits") or 0), float(p.get("updated_at") or 0.0)), reverse=True)
        if not self._enabled():
            return None
        return self.store.upsert_skill_playbook(
            SkillPlaybookRecord(
                skill_id=norm_skill,
                patterns=tuple(patterns[:_MAX_PLAYBOOK_PATTERNS]),
                candidates=tuple(candidates[-16:]),
                conflict=conflict,
                privacy_epoch=self.store.privacy_epoch(),
                updated_at=now,
            ),
            expected_privacy_epoch=expected_privacy_epoch,
        )

    def format_matter_revision_brief(self, matter_id: str | None, *, max_chars: int = 520) -> str:
        """Render matter-scoped revision delta cards for `SlowBrainBrief` (strictly isolated per matter)."""
        if not matter_id:
            return ""
        deltas = self.store.list_revision_deltas(matter_id=matter_id, limit=3)
        if not deltas:
            return ""
        lines: list[str] = []
        used = 0
        for d in deltas:
            tag = "手工改稿" if d.source_kind == "local_manual_edit" else "对话改稿"
            block = f"[{d.artifact_id} {tag}]\n{d.delta_summary_md}"
            if used and used + 2 + len(block) > max_chars:
                break
            lines.append(block)
            used += len(block) + 2
        return "\n\n".join(lines)[:max_chars]
