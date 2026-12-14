"""Deterministic mock weather tool. No network access."""

from __future__ import annotations

import hashlib
import json
from datetime import date, datetime
from typing import Any

from app.tools.registry import ToolSpec
from app.types import ToolContext, ToolResult

_CITY_DATA: dict[str, dict[str, Any]] = {
    "北京": {
        "aliases": ["北京", "beijing", "bj"],
        "condition": "晴",
        "temp_c": 26.0,
        "humidity": 38,
        "wind": "西北风 2 级",
    },
    "上海": {
        "aliases": ["上海", "shanghai", "sh"],
        "condition": "多云",
        "temp_c": 24.0,
        "humidity": 65,
        "wind": "东南风 3 级",
    },
    "深圳": {
        "aliases": ["深圳", "shenzhen", "sz"],
        "condition": "阵雨",
        "temp_c": 29.0,
        "humidity": 78,
        "wind": "南风 2 级",
    },
    "杭州": {
        "aliases": ["杭州", "hangzhou", "hz"],
        "condition": "阴",
        "temp_c": 23.0,
        "humidity": 70,
        "wind": "东风 2 级",
    },
    "广州": {
        "aliases": ["广州", "guangzhou", "gz"],
        "condition": "雷阵雨",
        "temp_c": 30.0,
        "humidity": 80,
        "wind": "西南风 3 级",
    },
    "成都": {
        "aliases": ["成都", "chengdu", "cd"],
        "condition": "小雨",
        "temp_c": 21.0,
        "humidity": 82,
        "wind": "北风 1 级",
    },
}

_ALIAS_TO_CITY = {
    alias.lower(): city
    for city, data in _CITY_DATA.items()
    for alias in data["aliases"]
}

_CONDITIONS = ["晴", "多云", "阴", "小雨", "阵雨", "雷阵雨"]
_WINDS = ["东风 2 级", "南风 3 级", "西风 2 级", "北风 3 级", "东南风 2 级"]


def _parse_date(raw: str) -> tuple[int, str]:
    value = (raw or "today").strip()
    lowered = value.lower()
    if lowered in {"today", "今天", "now"}:
        return 0, "today"
    if lowered in {"tomorrow", "明天"}:
        return 1, "tomorrow"
    try:
        target = datetime.strptime(value, "%Y-%m-%d").date()
    except ValueError as exc:
        raise ValueError("date must be 'today', 'tomorrow', or YYYY-MM-DD") from exc
    offset = (target - date.today()).days
    if abs(offset) > 7:
        raise ValueError("date must be within 7 days of today")
    return offset, target.isoformat()


def get_weather(args: dict[str, Any], context: ToolContext) -> ToolResult:
    city_input = str(args["city"]).strip()
    if not city_input:
        return ToolResult(False, "ERROR weather_error: city is empty", "weather_error")

    try:
        offset, date_label = _parse_date(str(args.get("date", "today")))
    except ValueError as exc:
        return ToolResult(False, f"ERROR weather_error: {exc}", "weather_error")

    unit = str(args.get("unit", "c")).lower()
    canonical = _ALIAS_TO_CITY.get(city_input.lower())
    seed = int(
        hashlib.md5(f"{city_input}|{date_label}".encode("utf-8")).hexdigest()[:8],
        16,
    )

    if canonical:
        base = _CITY_DATA[canonical]
        temp_c = base["temp_c"] + offset * 1.5 + (seed % 3 - 1)
        condition = (
            base["condition"]
            if offset == 0
            else _CONDITIONS[(seed + offset) % len(_CONDITIONS)]
        )
        humidity = max(20, min(95, base["humidity"] + offset * 3 + (seed % 5 - 2)))
        wind = base["wind"]
        note = "mock weather data"
    else:
        canonical = city_input
        temp_c = 12.0 + seed % 18 + offset * 1.5
        condition = _CONDITIONS[seed % len(_CONDITIONS)]
        humidity = 30 + seed % 60
        wind = _WINDS[seed % len(_WINDS)]
        note = "unknown city; deterministic mock weather data"

    temperature = temp_c * 9 / 5 + 32 if unit == "f" else temp_c
    payload = {
        "city": city_input,
        "canonical_city": canonical,
        "date": date_label,
        "condition": condition,
        "temperature": round(temperature, 1),
        "unit": unit,
        "humidity": humidity,
        "wind": wind,
        "is_mock": True,
        "note": note,
    }
    return ToolResult(True, json.dumps(payload, ensure_ascii=False))


SPEC = ToolSpec(
    name="weather",
    description=(
        "Get mock weather for a city and date. Supports today, tomorrow or a "
        "YYYY-MM-DD date within 7 days. Returns condition, temperature, humidity "
        "and wind. Data is mock and deterministic."
    ),
    parameters={
        "type": "object",
        "properties": {
            "city": {
                "type": "string",
                "description": "City name in Chinese or English, e.g. 上海 or Shanghai.",
                "minLength": 1,
                "maxLength": 50,
            },
            "date": {
                "type": "string",
                "description": "'today', 'tomorrow', or YYYY-MM-DD.",
                "default": "today",
                "maxLength": 20,
            },
            "unit": {
                "type": "string",
                "description": "Temperature unit.",
                "enum": ["c", "f"],
                "default": "c",
            },
        },
        "required": ["city"],
        "additionalProperties": False,
    },
    handler=get_weather,
    side_effect=False,
    idempotent=True,
)