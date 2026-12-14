"""Mock search tool with a small in-memory corpus and keyword scoring."""

from __future__ import annotations

import json
import re
from typing import Any

from app.tools.registry import ToolSpec
from app.types import ToolContext, ToolResult

_CORPUS: list[dict[str, Any]] = [
    {
        "title": "周报模板与写作要点",
        "snippet": (
            "周报建议包含四部分：本周完成事项、关键数据与结果、风险与阻塞、"
            "下周计划。每部分用 2-4 条要点，先写结论再写细节。"
        ),
        "tags": ["周报", "模板", "汇报", "weekly"],
    },
    {
        "title": "公司考勤与年假制度",
        "snippet": (
            "标准工作时间为 9:30-18:30，弹性一小时。入职满一年享有 5 天年假，"
            "请假需提前在系统提交并由直属主管审批。"
        ),
        "tags": ["考勤", "年假", "请假", "制度"],
    },
    {
        "title": "差旅报销流程",
        "snippet": (
            "出差前提交申请；保留发票与行程单；返回后 10 个工作日内提交报销，"
            "单笔超过 5000 元需部门负责人二次审批。"
        ),
        "tags": ["报销", "差旅", "财务", "发票"],
    },
    {
        "title": "新人入职指引",
        "snippet": (
            "入职第一天领取电脑与门禁卡，完成账号开通、安全培训与团队介绍；"
            "第一周与主管对齐 30/60/90 天目标。"
        ),
        "tags": ["入职", "新人", "onboarding"],
    },
    {
        "title": "产品 FAQ：账号与权限",
        "snippet": (
            "忘记密码可在登录页重置；权限申请由空间管理员审批；"
            "离职账号会在 24 小时内停用。"
        ),
        "tags": ["FAQ", "账号", "权限", "产品"],
    },
    {
        "title": "Agent 基本循环",
        "snippet": (
            "Agent 循环通常是：接收用户输入、决定直接回复还是调用工具、执行工具、"
            "把工具结果放回上下文、再次决策，直到给出最终答案或达到最大轮次。"
        ),
        "tags": ["Agent", "循环", "runtime", "工具调用"],
    },
    {
        "title": "Python 虚拟环境速查",
        "snippet": (
            "创建：python -m venv .venv；Windows 激活：.venv\\Scripts\\activate；"
            "macOS/Linux 激活：source .venv/bin/activate；退出：deactivate。"
        ),
        "tags": ["Python", "venv", "环境"],
    },
    {
        "title": "API 错误处理建议",
        "snippet": (
            "对 429 与 5xx 做有限次指数退避重试；401/403 立即失败并提示检查凭据；"
            "不要重试参数错误类 4xx。"
        ),
        "tags": ["API", "错误处理", "重试", "429"],
    },
    {
        "title": "待办管理建议",
        "snippet": (
            "待办应包含可执行动词、截止时间和负责人；每天早晨挑选三件最重要的事，"
            "完成后及时标记，避免列表无限膨胀。"
        ),
        "tags": ["待办", "todo", "效率"],
    },
    {
        "title": "上下文压缩策略",
        "snippet": (
            "保留最近若干轮原始消息，把更早的对话压缩成摘要；摘要放在 system 消消息中，"
            "并保留用户目标、已确认事实、工具结论与未完成事项。"
        ),
        "tags": ["上下文", "压缩", "摘要", "memory"],
    },
]


def _score(query: str, document: dict[str, Any]) -> int:
    title = document["title"].lower()
    snippet = document["snippet"].lower()
    tags = [tag.lower() for tag in document["tags"]]
    score = 0

    if query in title:
        score += 3
    if query in snippet:
        score += 1
    for tag in tags:
        if query in tag:
            score += 2

    tokens = [token for token in re.split(r"[\s,，。;；、]+", query) if token]
    if len(tokens) > 1:
        for token in tokens:
            if token in title:
                score += 2
            elif token in snippet:
                score += 1
            for tag in tags:
                if token in tag:
                    score += 1
    return score


def search(args: dict[str, Any], context: ToolContext) -> ToolResult:
    query = str(args["query"]).strip()
    top_k = int(args.get("top_k", 3))
    top_k = max(1, min(5, top_k))
    lowered = query.lower()

    scored = [
        (_score(lowered, document), document)
        for document in _CORPUS
        if _score(lowered, document) > 0
    ]
    scored.sort(key=lambda item: (-item[0], item[1]["title"]))

    results = [
        {
            "title": document["title"],
            "snippet": document["snippet"],
            "tags": document["tags"],
            "score": score,
        }
        for score, document in scored[:top_k]
    ]
    payload: dict[str, Any] = {
        "query": query,
        "results": results,
        "note": "mock search corpus",
    }
    if not results:
        payload["hint"] = (
            "mock 语料中没有匹配项。可以换关键词，或用 read_docs 浏览 data/docs。"
        )
    return ToolResult(True, json.dumps(payload, ensure_ascii=False))


SPEC = ToolSpec(
    name="search",
    description=(
        "Search a small mock knowledge corpus. Returns titles, snippets, tags and "
        "scores. Use it for company policy, templates, FAQ or technical notes."
    ),
    parameters={
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "Search keywords, Chinese or English.",
                "minLength": 1,
                "maxLength": 200,
            },
            "top_k": {
                "type": "integer",
                "description": "Number of results to return (1-5).",
                "minimum": 1,
                "maximum": 5,
                "default": 3,
            },
        },
        "required": ["query"],
        "additionalProperties": False,
    },
    handler=search,
    side_effect=False,
    idempotent=True,
)