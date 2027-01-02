# 原生语音转写的离线复核

本工具回答一个问题。对已经核实可以执行的普通语音请求，转写归属检查有多少次会要求重述？只评估提议的检查，不决定能否操作桌面。未接入真实网关，未增加采集或上报。模拟延迟的分布由测试者设定，不能用它估算真实用户误拦率。

## 运行

在仓库根目录用开发环境运行。下例应得到两个普通样本，一次重问。输入仅限预先分类的数据，每行对应一轮语音提出的第一条适用命令。不要将原始事件流、标识符、用户内容、坐标或音频交给脚本。

```sh
python scripts/bench_native_transcript.py <<'JSONL'
{"label":"ordinary","asr":"on","command":"click","preview":"none","commit":"current","final":"current","response":"omitted","onset":"single"}
{"label":"ordinary","asr":"on","command":"combo","preview":"partial","commit":"current","final":"late","response":"matched","onset":"single"}
JSONL
```

## 记录方式

只评估普通 300 毫秒尾窗，排除接管、已取消或连接更替的请求，以及另有等待策略的追问、打断和确认。按读取器实际收到事件的先后分类，不能把事后才看到的转写当成派发时已有的许可。所有字段必填。遇到词表外的数据时整批停止，只提示行号。

| 字段 | 值与含义 |
|---|---|
| label | 独立复核的正常可执行操作用 `ordinary`，只读、敏感或不允许操作用 `restricted`，缺少可靠人工依据用 `unknown`。不能从是否派发反推标签。 |
| asr | 按协商结果填 `on`、`off` 或 `rejected`。原生 VAD 默认尝试启用转写。明确关停或服务端拒绝并降级时仅计数，不参与比率。 |
| command | `click`、`type`，或含其中之一的 `combo`。 |
| preview | 决策前预览状态 `none`、`partial`、`full`。即便预览文字齐全，也不能代替最终转写。 |
| commit | 新提交项 `current`，缺少有效编号 `no_id`，重用历史编号 `reused`，未提交 `absent`。 |
| final | 在尾窗内收到的最终转写按 `current`、`no_id`、`other_item`、`blank` 或 `failed` 分类。只收到旧项且无有效当前项归入 `other_item`。确认最终转写晚于窗口用 `late`，未见最终转写用 `missing`。已在 `response.done` 前收到的有效最终转写也用 `current`。 |
| response | 已提供的回答编号一致用 `matched`，全部省略用 `omitted`，非空冲突或格式无效用 `conflict`。省略本身不会触发重问。 |
| onset | 提交后又观察到起声事件用 `repeated`，其余用 `single`。起声不等同于已证明存在环境噪音。 |

脚本用固定占位符重建上表能表达的事件关系，调用实际的 `NativeInputTranscript.needs_repetition`。只输出合计、分组计数和 `ordinary_repeat_fraction`。该比率分母是 `asr=on` 且 `label=ordinary` 的轮数，分子是其中会被转写检查要求重问的轮数。分母为零时返回 `null`。其他保护也可能独立要求重问，因此这项指标不能直接当成新增重问率。多个特征可以同时出现，不能将不同列的计数相加。多次提交、冲突终稿、晚到后又出现新响应等复杂事件顺序仍应通过 [读取器回归](../tests/test_native_voice_input.py) 单独验证。

## 与运行时计数的关系

`QwenDirectLiveAgent.native_input_counts` 只在当前代理内存保留固定类别的计数，没有新增日志、持久化、网络上报或客户端字段。每回合只统计首条适用指令。已识别只读、敏感等限制时只计 `restricted`，其他计入 `ordinary`，其中缺可靠证据的计入 `would_repeat`。后续动作仍逐项检查限制。运行时的“普通”只代表当时未识别限制，不能替代人工标注。

`preview` 表示收到预览。`final_in_tail` 表示读取尾窗内收到最终转写。`tail_expired` 表示等待窗口已用完。`no_final` 表示判断当时没有当前项的完整转写事件。窗口外不追加读取，所以仅凭计数不能区分最终缺失和超窗后才到。另记录 `missing_item_id`、`item_conflict`、`filtered_item`、`missing_commit`、`no_response_id`、`response_conflict`、`repeated_onset`、`invalid_final` 和 `failed`，这些特征可以相交。若需区分真正迟到和缺失，离线分类的 `late` 需要独立观测证明。
