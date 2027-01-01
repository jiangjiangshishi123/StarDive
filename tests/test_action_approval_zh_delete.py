"""Chinese clear, reset and account-deletion labels need local confirmation."""

from __future__ import annotations

import pytest

from freefall.commands import parse_line
from freefall.server.action_approval import needs_approval, sensitive, sensitive_control, sensitive_intent

DESTRUCTIVE = [
    "清除全部数据",
    "清除浏览数据",
    "清除历史记录",
    "恢复出厂重置",
    "重置",
    "解散群聊",
    "作废发票",
    "注销账户",
    "註銷帳號",
    "作廢發票",
    "永久清除搜索记录",
    "重置所有设置",
    "重置密码",
]
SAFE = [
    "打开设置",
    "搜索季度报表",
    "查看历史记录",
    "清空搜索",
    "清除搜索",
    "清除筛选",
    "清除缓存",
    "清除格式",
    # Traditional Chinese search/filter/cache controls.
    "清除搜尋",
    "清除篩選",
    "清除過濾",
    "清除快取",
    # Resetting a view, filter, search, zoom or sort order is routine UI work.
    "重置筛选",
    "重置过滤",
    "重置搜索",
    "重置缩放",
    "重置视图",
    "重置排序",
    "重置篩選",
    "重置搜尋",
    "重置縮放",
    "重置視圖",
]


@pytest.mark.parametrize("text", DESTRUCTIVE)
def test_clear_reset_and_dissolve_words_are_sensitive(text):
    assert sensitive(text) is True
    assert sensitive_intent(f"请帮我{text}") is True


@pytest.mark.parametrize("text", SAFE)
def test_ordinary_clear_and_search_words_stay_safe(text):
    assert sensitive(text) is False


@pytest.mark.parametrize("title", DESTRUCTIVE)
def test_pixel_click_on_destructive_control_asks_for_approval(title):
    button = [dict(role="AXButton", title=title)]
    assert sensitive_control(button[0]) is True
    assert needs_approval(parse_line("click 20 30"), "Task: 整理文件", "", button, set()) is True


def test_generic_dialog_button_with_clear_dialog_asks_for_approval():
    button = [dict(role="AXButton", title="确定", dialog="要清除所有内容吗？")]
    assert sensitive_control(button[0]) is True
    assert needs_approval(parse_line("click 20 30"), "Task: 整理文件", "", button, set()) is True


def test_generic_button_still_uses_a_destructive_task_intent():
    button = [dict(role="AXButton", title="确定")]
    assert needs_approval(parse_line("click 20 30"), "Task: 帮我清除浏览数据", "", button, set()) is True
    assert needs_approval(parse_line("click 20 30"), "Task: 打开设置", "", button, set()) is False


def test_permanent_clear_of_search_history_still_asks_for_approval():
    # A plain "清除搜索" control is a search-box reset and stays safe, but an
    # explicit permanent clear is destructive even when it names search records.
    assert sensitive("清除搜索") is False
    assert sensitive("永久清除搜索") is True
    button = [dict(role="AXButton", title="永久清除搜索记录")]
    assert sensitive_control(button[0]) is True
    assert needs_approval(parse_line("click 20 30"), "Task: 整理文件", "", button, set()) is True

    labelled = [dict(role="AXButton", label="永久清除搜索记录")]
    assert sensitive_control(labelled[0]) is True
    assert needs_approval(parse_line("click 20 30"), "Task: 整理文件", "", labelled, set()) is True

    dialog = [dict(role="AXButton", title="确定", dialog="确定永久清除搜索记录吗？")]
    assert needs_approval(parse_line("click 20 30"), "Task: 整理文件", "", dialog, set()) is True

    generic = [dict(role="AXButton", title="确定")]
    assert needs_approval(parse_line("click 20 30"), "Task: 帮我永久清除搜索记录", "", generic, set()) is True


@pytest.mark.parametrize(
    "text",
    [
        "重置筛选",
        "重置过滤",
        "重置搜索",
        "重置缩放",
        "重置视图",
        "重置排序",
        "清除搜尋",
        "清除篩選",
        "清除過濾",
        "清除快取",
    ],
)
def test_safe_compound_controls_stay_safe_in_click_dialog_and_task_paths(text):
    button = [dict(role="AXButton", title=text)]
    assert sensitive_control(button[0]) is False
    assert needs_approval(parse_line("click 20 30"), "Task: 整理文件", "", button, set()) is False

    labelled = [dict(role="AXButton", label=text)]
    assert needs_approval(parse_line("click 20 30"), "Task: 整理文件", "", labelled, set()) is False

    dialog = [dict(role="AXButton", title="确定", dialog=f"要{text}吗？")]
    assert needs_approval(parse_line("click 20 30"), "Task: 整理文件", "", dialog, set()) is False

    generic = [dict(role="AXButton", title="确定")]
    assert needs_approval(parse_line("click 20 30"), f"Task: 帮我{text}", "", generic, set()) is False


def test_reset_of_whole_settings_or_password_still_asks_for_approval():
    for text in ("重置所有设置", "重置密码", "恢复出厂重置"):
        assert sensitive(text) is True
        button = [dict(role="AXButton", title=text)]
        assert sensitive_control(button[0]) is True
        assert needs_approval(parse_line("click 20 30"), "Task: 整理文件", "", button, set()) is True


@pytest.mark.parametrize(
    "text",
    [
        "打赏",
        "打賞",
        "赞赏",
        "讚賞",
        "赏赐",
        "赠送",
        "贈送",
        "送礼",
        "送礼物",
        "送禮物",
        "刷礼物",
        "刷个跑车",
        "送出",
        "投喂",
        "投币",
        "上舰",
        "开守护",
        "开通守护",
        "加粉丝团",
        "超级留言",
        "亲吻 99钻",
        "新年心愿 1888钻",
        "1440钻石 ¥144",
        "100电池",
        "100抖币",
        "50快币",
        "100金币",
        "100鱼翅",
        "100虎牙币",
        "send gift",
        "gift now",
        "tip now",
        "send tip",
        "leave a tip",
        "donate",
        "super chat",
        "superchat",
        "buy bits",
    ],
)
def test_live_tipping_gifting_and_virtual_currency_require_approval(text):
    assert sensitive(text) is True
    button = [dict(role="AXButton", title=text)]
    assert sensitive_control(button[0]) is True
    assert needs_approval(parse_line("click 20 30"), "Task: 看直播", "", button, set()) is True


@pytest.mark.parametrize(
    "text",
    [
        "余额 450 钻石",
        "餘額 450 鑽石",
        "剩余 100 抖币",
        "可用 200 金币",
        "拥有 50 电池",
        "持有 80 鱼翅",
        "理性消费",
        "理性消費",
        "消费记录",
        "消费明细",
        "消费提示",
        "禁止消费",
        "严禁消费",
        "打赏记录",
        "打赏榜",
        "打赏明细",
        "打赏规则",
        "打赏设置",
        "打赏统计",
        "赞赏记录",
        "免费赠送",
        "免費贈送",
        "赠送记录",
        "送礼记录",
        "送礼物记录",
        "送礼攻略",
        "送礼清单",
        "已送出",
        "送出记录",
        "送出明细",
        "投币记录",
        "投币规则",
    ],
)
def test_live_balance_disclaimers_and_readonly_history_stay_safe(text):
    assert sensitive(text) is False
    button = [dict(role="AXButton", title=text)]
    assert sensitive_control(button[0]) is False
    assert needs_approval(parse_line("click 20 30"), "Task: 看直播", "", button, set()) is False


def test_live_tipping_intent_guards_unlabeled_gift_control():
    for task in ("给颜值女主播打赏", "给主播送礼物", "刷个跑车"):
        assert sensitive_intent(task) is True
        unlabeled = [dict(role="AXGroup", title="")]
        assert needs_approval(parse_line("click 20 30"), f"Task: {task}", "", unlabeled, set()) is True
