"""Match explicit output requirements against this native turn's verified candidates."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

from freefall.stardive.agent_os.models import ArtifactRecord

_ACTION = re.compile(
    r"生成|制作|创建|新建|编写|写成|写|整理成|整理|做|输出|交付|导出|保存|修改|更新|"
    r"(?<=各)交(?=\s*[一1]\s*(?:份|件|个))|\b(?:create|make|write|save|deliver|generate|export)\b",
    re.I,
)
_INLINE = re.compile(
    r"(?:如何|怎么)[^，。；;]{0,10}(?:生成|制作|做|写)|"
    r"(?:不用|不要|无需|不需要|(?<!分)别)\s*(?:生成|制作|写)?\s*(?:文件|附件)|"
    r"(?:贴|发)在(?:聊天|这里)|(?:PPTX?|幻灯片|演示文稿)\s*(?:大纲|提纲|讲稿|文案)|"
    r"(?:markdown|csv)\s*文本|(?:使用|导出|读取|导入)\s*[a-z]+\s*的\s*(?:[a-z]+\s*)?(?:操作指南|教程|代码|脚本)|"
    r"\b(?:how to|(?:do not|don['’]t)(?!\s+(?:send|email|upload|share|forward|publish)\s+"
    r"(?:it|them|(?:the|this|these)\s+files?)\b(?!\s+(?:or|and)\b)))\b",
    re.I,
)
_NON_OUTPUT = re.compile(
    r"[，,。;；]\s*(?:(?:数据|输入|原始文件)?(?:来自|来源|参考)|不要|不需要|无需|不接受|不用)[^，,。;；]*"
)
_FORMAT = re.compile(
    r"(?<![a-z])(?:pptx?|excel|xlsx|csv|pdf|word|docx|markdown|html?|md|txt|png|jpe?g)(?![a-z])|"
    r"幻灯片|演示文稿|工作簿|网页|文本文件",
    re.I,
)
_ALIASES = {
    "excel": "xlsx",
    "工作簿": "xlsx",
    "word": "docx",
    "markdown": "md",
    "网页": "html",
    "htm": "html",
    "文本文件": "txt",
    "jpeg": "jpg",
    "幻灯片": "ppt",
    "演示文稿": "ppt",
}
_NAME_PREFIX = re.compile(
    r"(?:(?:分别|依次)?(?:命名为|名为|文件名(?:必须)?(?:为|是|叫)|保存为|叫做?)|(?:文件名)?(?:分别|依次)(?:为|是))"
)
_FILENAME = re.compile(
    r"""[“「《"'‘`]([^”」》"'’`/\\\n]{1,200}\.[a-z][a-z0-9]{0,9})[”」》"'’`]"""
    r"|(?<![\w.])([\w.-]{1,200}\.(?:pptx|xlsx|csv|pdf|docx|md|html?|txt|png|jpe?g))(?![a-z])",
    re.I,
)
_COUNT = re.compile(r"([零一二两三四五六七八九十]{1,3}|\d{1,4})\s*(?:份|件|个(?!工作表|地区|区域|页面|分区|部门|月份))")
_EN_NUMBERS = "zero one two three four five six seven eight nine ten".split()
_EN_COUNT = re.compile(r"\b(" + "|".join(_EN_NUMBERS) + r"|\d{1,4})\s+(?:(?:independent|separate)\s+)?$", re.I)
_SEPARATE = re.compile(r"各(?:自)?\s*[一1]|每.{0,4}?[一1](?:个|份)|分开|分别(?:生成|制作|汇总|导出|保存)|独立")
_OBJECTS = re.compile(
    r"(?:^|[，,：:])\s*(?:请?(?:按|为|给|把|将))?(?:分别(?:汇总|生成|制作|导出|保存)?)?\s*"
    r"([^，,。\s的和与及、]{1,16}?(?:(?:和|与|及|、)[^，,。\s的和与及、]{1,16}?)+)"
    r"(?=的|各|[，,。]|分开|分别|独立|$)"
)


def _extension(path: Path) -> str:
    suffix = path.suffix[1:].lower()
    return {"htm": "html", "jpeg": "jpg", "markdown": "md"}.get(suffix, suffix)


def _number(text: str) -> int:
    digits = "零一二三四五六七八九"
    text = text.replace("两", "二")
    if text.lower() in _EN_NUMBERS:
        return _EN_NUMBERS.index(text.lower())
    if text.isdecimal():
        return int(text)
    tens, sep, units = text.partition("十")
    if sep:
        return (digits.find(tens) if tens else 1) * 10 + digits.find(units)
    return digits.find(text)


@dataclass(frozen=True)
class OutputTarget:
    formats: tuple[str, ...]
    count: int
    names: tuple[str, ...] = ()
    subjects: tuple[str, ...] = ()

    def accepts(self, path: Path) -> bool:
        return _extension(path) in self.formats


def output_targets(goal: str) -> tuple[OutputTarget, ...]:
    """Use only a positive output instruction, excluding prior turns, input paths and page counts."""
    action = _ACTION.search(goal)
    if not action or _INLINE.search(goal):
        return ()
    if re.search(r"(?:不要|无需|不需要|不用|(?<!分)别)\s*$", goal[: action.start()]):
        return ()
    if action.group() == "交" and (
        not _OBJECTS.search(goal) or re.search(r"不要|无需|不用|不需要|请勿|如何|怎么|怎样", goal[: action.start()])
    ):
        return ()
    text = _NON_OUTPUT.sub("", unicodedata.normalize("NFC", goal[action.end() :]))
    stem = re.search(_NAME_PREFIX.pattern + r"""\s*[“「《"'`]([^.”」》"'`/\\\n]{1,180})[”」》"'`]""", text)
    text = re.sub(r"(\.[a-z]{2,5})[和与及]", r"\1、", text, flags=re.I)
    names: dict[str, list[str]] = {}
    named_counts: dict[str, int] = {}

    def name(match: re.Match[str]) -> str:
        filename = match[1] or match[2]
        amount = None
        if match[2]:
            # Keep quoted names and explicit labels literal, even if the name
            # starts with a quantity. Only a bare leading count is grammar.
            label = _NAME_PREFIX.search(filename)
            if label:
                filename = filename[label.end() :]
            elif re.search(r"(?:^|[，,。；;、:：])\s*$", text[: match.start()]):
                amount = _COUNT.match(filename)
                if amount and Path(filename[amount.end() :]).suffix:
                    filename = filename[amount.end() :]
                else:
                    amount = None
        ext = _extension(Path(filename))
        if amount:
            named_counts[ext] = max(named_counts.get(ext, 0), _number(amount[1]))
        group = names.setdefault(ext, [])
        if filename not in group:
            group.append(filename)
        return " "

    text = _NAME_PREFIX.sub(" ", _FILENAME.sub(name, text))
    formats: dict[str, int] = {}
    for match in _FORMAT.finditer(text):
        token = match.group().lower()
        fmt = _ALIASES.get(token, token)
        prefix = re.split(r"[，,。；;和与及、：:]", text[: match.start()])[-1]
        before = list(_COUNT.finditer(prefix))
        tail = re.sub(r"^\s*(?:文件|文档|表格)?\s*", "", text[match.end() :])
        after = _COUNT.match(tail.removeprefix("各").lstrip())
        number = after or (before[0] if before else _EN_COUNT.search(prefix))
        count = _number(number[1]) if number else 0
        if (
            after
            and not before
            and formats
            and not any(formats.values())
            and re.search(r"[和与及、]\s*$", text[: match.start()])
        ):
            # A matching list total ("PDF 和 Word 两份文件") is one per
            # format. Explicit per-format quantities remain independent.
            if tail.startswith("各"):
                formats = dict.fromkeys(formats, count)
            elif count == len(formats) + 1 and re.match(r"\s*(?:文件|文档)", tail[after.end() :]):
                count = 1
        if fmt in formats and re.search(r"另(?:外)?|再(?:做|写|加|生成)", prefix):
            formats[fmt] = max(1, formats[fmt]) + max(1, count)
        else:
            formats[fmt] = max(formats.get(fmt, 0), count)
    for ext in names:
        formats[ext] = max(formats.get(ext, 0), named_counts.get(ext, 0))
    # A generic deck preserves the existing single-file web fallback. Explicit
    # PPTX or named decks still require exactly the requested file.
    if "ppt" in formats and "pptx" in formats:
        formats["pptx"] = max(formats["pptx"], formats.pop("ppt"))
    web_deck = re.search(r"(?:网页|html).{0,6}(?:也行|可以|也可|均可)", text, re.I)
    if ("ppt" in formats or "pptx" in formats) and "html" not in names and web_deck:
        formats.pop("html", None)
    generic_deck = (
        "ppt" in formats and "html" not in formats and not re.search(r"可编辑|不接受网页|不要网页|必须是", goal)
    )
    prefix_objects = re.search(r"(?:各|分别)\s*$", goal[: action.start()])

    targets = []
    for fmt, count in formats.items():
        exact = tuple(names.get(fmt, ()))
        if not exact and stem and len(formats) == 1:
            exact = (stem[1],)
        subjects: tuple[str, ...] = ()
        if len(formats) == 1 and not exact and (prefix_objects or _SEPARATE.search(text)):
            # Independent subjects are evidence requirements, not fixed basenames.
            objects = _OBJECTS.search(goal if prefix_objects else text)
            if objects:
                subjects = tuple(dict.fromkeys(re.split(r"和|与|及|、", objects[1])))
        allowed: tuple[str, ...]
        if fmt in ("ppt", "pptx") and not exact and (generic_deck or web_deck):
            allowed = ("pptx", "ppt", "html")
        elif fmt == "ppt" and not exact:
            allowed = ("pptx", "ppt")
        else:
            allowed = (fmt,)
        targets.append(OutputTarget(allowed, max(count, len(exact), len(subjects), 1), exact, subjects))
    return tuple(targets)


class IncompleteDelivery(Exception):
    """A specific, user-facing reason to withhold the entire batch."""


def select_outputs(targets: tuple[OutputTarget, ...], candidates: list[ArtifactRecord]) -> list[ArtifactRecord]:
    """Never use registration order, matching content or a draft-name heuristic to settle a tie."""
    selected = []
    for target in targets:
        pool = [a for a in candidates if target.accepts(Path(a.location))]
        required = target.names or target.subjects
        problems = []
        for label in required:
            matches = []
            for candidate in pool:
                path = Path(candidate.location)
                part = path.name if target.names and Path(label).suffix else path.stem
                actual = unicodedata.normalize("NFC", part)
                matches_label = actual == label if target.names else label in actual
                if matches_label:
                    matches.append(candidate)
            if not matches:
                problems.append(f"未能核实「{label}」对应的文件，尚未交付。")
            elif len(matches) != 1:
                problems.append(f"「{label}」对应多个文件，请确认要交付哪一份。")
            else:
                selected.append(matches[0])
                pool.remove(matches[0])
        if problems:
            raise IncompleteDelivery("".join(problems))
        remaining = target.count - len(required)
        if remaining:
            fmt = "/".join(target.formats)
            if len(pool) < remaining:
                raise IncompleteDelivery(
                    f"要求 {target.count} 份 {fmt} 文件，只核实了 {len(required) + len(pool)} 份，尚未交付。"
                )
            if len(pool) > remaining:
                raise IncompleteDelivery(f"有多份 {fmt} 候选文件，请确认要交付的文件名。")
            selected.extend(pool)
    return selected
