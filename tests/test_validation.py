from __future__ import annotations

import pytest

from app.tools.validation import ValidationError, validate_args

SCHEMA = {
    "type": "object",
    "properties": {
        "name": {"type": "string", "minLength": 2, "maxLength": 5},
        "count": {"type": "integer", "minimum": 1, "maximum": 3},
        "mode": {"type": "string", "enum": ["a", "b"]},
        "flag": {"type": "boolean"},
        "items": {"type": "array", "items": {"type": "string"}},
        "defaulted": {"type": "string", "default": "hello"},
    },
    "required": ["name", "count"],
}


def test_valid_arguments_and_defaults():
    args, warnings = validate_args(
        SCHEMA,
        {"name": "abc", "count": 2, "mode": "a", "flag": True, "items": ["x"]},
    )
    assert args["defaulted"] == "hello"
    assert warnings == []


def test_missing_required():
    with pytest.raises(ValidationError) as exc:
        validate_args(SCHEMA, {"name": "abc"})
    assert "count" in str(exc.value)


def test_wrong_types():
    with pytest.raises(ValidationError) as exc:
        validate_args(SCHEMA, {"name": 3, "count": True})
    message = str(exc.value)
    assert "'name'" in message
    assert "'count'" in message


def test_enum_and_bounds():
    with pytest.raises(ValidationError) as exc:
        validate_args(
            SCHEMA,
            {"name": "abc", "count": 9, "mode": "z"},
        )
    message = str(exc.value)
    assert "count" in message
    assert "mode" in message


def test_unknown_field_is_ignored_with_warning():
    args, warnings = validate_args(
        SCHEMA, {"name": "abc", "count": 1, "extra": "ignored"}
    )
    assert "extra" not in args
    assert warnings and "extra" in warnings[0]


def test_non_object_arguments():
    with pytest.raises(ValidationError):
        validate_args(SCHEMA, ["not", "an", "object"])  # type: ignore[arg-type]