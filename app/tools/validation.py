"""A tiny JSON-Schema subset validator.

We intentionally avoid a jsonschema dependency: the built-in tool schemas are
small and fully under our control. The validator supports the fields we
actually use and reports clear, model-readable errors.
"""

from __future__ import annotations

from typing import Any


class ValidationError(ValueError):
    def __init__(self, errors: list[str]):
        self.errors = errors
        super().__init__("; ".join(errors))


def _type_name(value: Any) -> str:
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, int):
        return "integer"
    if isinstance(value, float):
        return "number"
    if isinstance(value, str):
        return "string"
    if isinstance(value, list):
        return "array"
    if isinstance(value, dict):
        return "object"
    return type(value).__name__


def _check_type(name: str, value: Any, expected: str) -> str | None:
    ok = True
    if expected == "string":
        ok = isinstance(value, str)
    elif expected == "integer":
        ok = isinstance(value, int) and not isinstance(value, bool)
    elif expected == "number":
        ok = isinstance(value, (int, float)) and not isinstance(value, bool)
    elif expected == "boolean":
        ok = isinstance(value, bool)
    elif expected == "array":
        ok = isinstance(value, list)
    elif expected == "object":
        ok = isinstance(value, dict)
    if ok:
        return None
    return f"argument {name!r} must be {expected}, got {_type_name(value)}"


def _validate_value(name: str, value: Any, schema: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    expected = schema.get("type")
    if expected:
        error = _check_type(name, value, str(expected))
        if error:
            return [error]

    enum_values = schema.get("enum")
    if enum_values is not None and value not in enum_values:
        errors.append(
            f"argument {name!r} must be one of {enum_values!r}, got {value!r}"
        )

    if isinstance(value, (int, float)) and not isinstance(value, bool):
        minimum = schema.get("minimum")
        maximum = schema.get("maximum")
        if minimum is not None and value < minimum:
            errors.append(f"argument {name!r} must be >= {minimum}")
        if maximum is not None and value > maximum:
            errors.append(f"argument {name!r} must be <= {maximum}")

    if isinstance(value, str):
        min_length = schema.get("minLength")
        max_length = schema.get("maxLength")
        if min_length is not None and len(value) < min_length:
            errors.append(f"argument {name!r} must have length >= {min_length}")
        if max_length is not None and len(value) > max_length:
            errors.append(f"argument {name!r} must have length <= {max_length}")

    if isinstance(value, list) and isinstance(schema.get("items"), dict):
        item_schema = schema["items"]
        for index, item in enumerate(value):
            item_errors = _validate_value(f"{name}[{index}]", item, item_schema)
            errors.extend(item_errors)

    return errors


def validate_args(
    parameters: dict[str, Any], arguments: dict[str, Any]
) -> tuple[dict[str, Any], list[str]]:
    """Validate and normalize tool arguments.

    Returns (clean_args, warnings). Raises ValidationError with all problems
    found, so the model can fix several arguments in one retry.
    """
    if not isinstance(arguments, dict):
        raise ValidationError(["arguments must be a JSON object"])

    properties = parameters.get("properties") or {}
    required = parameters.get("required") or []
    clean = dict(arguments)
    warnings: list[str] = []
    errors: list[str] = []

    for key in list(clean.keys()):
        if key not in properties:
            warnings.append(f"unknown argument {key!r} was ignored")
            clean.pop(key)

    for key, schema in properties.items():
        if not isinstance(schema, dict):
            continue
        if key not in clean:
            if "default" in schema:
                clean[key] = schema["default"]
            elif key in required:
                errors.append(f"missing required argument {key!r}")
            continue
        errors.extend(_validate_value(key, clean[key], schema))

    if errors:
        raise ValidationError(errors)
    return clean, warnings