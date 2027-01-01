"""Evidence requested for an existing read-only answer. Never grants or denies input."""

from __future__ import annotations

import re

COMPLETION_EVIDENCE = (
    "逐项核对用户要求。已选、已填写或已点击不等于已保存、已提交或已送达。"
    "核对结果所对应的对象和内容。缺少必要证据时说明尚不能确认，不代为执行。"
)

# Use only the current request. Quoting an outcome, asking for instructions or
# diagnosing a failure isn't asking whether an operation actually took effect.
_CLAUSE_END = re.compile(r"[，,。.；;！？!?\n]")
_OTHER_REQUEST = re.compile(
    r"翻[译譯成]|[译譯]成|朗[读讀]|[读讀](?:出|一下)|[复複]述|改[写寫成]|[编編][辑輯]|"
    r"(?:^|[请請]|[帮幫]我|[，,])修改|[润潤]色|起草|[写寫]一[份篇段封]|怎[么麼]|如何|[为為]什[么麼]|教我|原因|"
    r"解[释釋]|什[么麼]意思|在哪|第[几幾][行页頁]|"
    r"\b(?:translate|read(?![- ]?only\b)|rewrite|edit|highlight|how|why|explain|where|what|which page)\b",
    re.I,
)
_OUTCOME = (
    r"(?:保存|儲存|存[档檔]|提交|送[达達到]|[发發]送|[发發]出|[签簽]收|收到|生效|完成|做完|"
    r"落[实實]|成功|失[败敗]|[达達](?:[标標成]|到要求)|符合(?:要求|[预預]期)|[满滿]足)"
    r"(?!按[钮鈕]|[键鍵]|[图圖][标標]|[选選][项項]|的[^吗嗎么麼？?])"
)
_CHECK = r"(?:核[对對查实實]|[复覆複]核|[确確][认認]|[检檢]查|[验驗][证證]|判[断斷]|查[验驗])"
_EN_OUTCOME = (
    r"(?:saved|submitted|sent|delivered|received|completed?|done|succeeded|successful|failed|met|fulfilled|"
    r"satisfied|take effect)(?!\s+(?:buttons?|items?|fields?|labels?)\b)"
)
_RESULT = re.compile(
    rf"{_CHECK}[^，,。！？!?\n]{{0,48}}(?:[结結]果|回[执執]|完成情[况況]|{_OUTCOME}[状狀][态態]|已[经經]?{_OUTCOME})|"
    rf"(?:是否|是不是|有[没沒]有|算不算)[^，,。！？!?\n]{{0,24}}{_OUTCOME}|"
    rf"{_OUTCOME}(?:了[没沒]有?|了?[吗嗎么麼]|[没沒]有|了?[？?])|"
    rf"\b(?:check|verify|confirm)\b[^.!?\n]{{0,80}}\b(?:results?|outcome|receipt|completion|{_EN_OUTCOME})\b|"
    rf"\b(?:has|have|did|was|were|is|are)\b(?!\s+there\b)[^.!?\n]{{0,80}}\b{_EN_OUTCOME}\b",
    re.I,
)


def needs_completion_evidence(query: str, *, readonly: bool) -> bool:
    if not readonly or not (check := _RESULT.search(query)):
        return False
    # Earlier instructions still govern quoted questions ("translate the following...").
    # A later clause can describe the expected change without asking us to make it.
    end = _CLAUSE_END.search(query, check.start())
    return not _OTHER_REQUEST.search(query, 0, end.start() if end else len(query))
