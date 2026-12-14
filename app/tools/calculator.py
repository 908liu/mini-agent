"""Safe arithmetic calculator built on an AST whitelist (never eval/exec)."""

from __future__ import annotations

import ast
import json
import math
import operator
from typing import Any, Callable

from app.tools.registry import ToolSpec
from app.types import ToolContext, ToolResult

_BINOPS: dict[type[ast.operator], Callable[[Any, Any], Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_ALLOWED_FUNCTIONS: dict[str, Callable[..., Any]] = {
    "sqrt": math.sqrt,
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
}

_MAX_EXPRESSION_LENGTH = 200
_MAX_NODES = 50
_MAX_DEPTH = 20
_MAX_POW_EXPONENT = 12
_MAX_POW_BASE = 1_000_000
_MAX_RESULT = 1e12


class CalculatorError(ValueError):
    """Raised for expressions outside the supported safe subset."""


def _guard(node: ast.AST, depth: int) -> None:
    if depth > _MAX_DEPTH:
        raise CalculatorError("expression is nested too deeply")

    if isinstance(node, ast.Expression):
        _guard(node.body, depth + 1)
        return

    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise CalculatorError("only numeric constants are allowed")
        return

    if isinstance(node, ast.BinOp):
        if type(node.op) not in _BINOPS:
            raise CalculatorError(f"operator {type(node.op).__name__} is not allowed")
        if isinstance(node.op, ast.Pow):
            exponent = node.right
            if (
                not isinstance(exponent, ast.Constant)
                or isinstance(exponent.value, bool)
                or not isinstance(exponent.value, int)
            ):
                raise CalculatorError("pow exponent must be an integer literal")
            if abs(exponent.value) > _MAX_POW_EXPONENT:
                raise CalculatorError(
                    f"pow exponent must be <= {_MAX_POW_EXPONENT} in absolute value"
                )
            if isinstance(node.left, ast.Constant) and abs(node.left.value) > _MAX_POW_BASE:
                raise CalculatorError("pow base is too large")
        _guard(node.left, depth + 1)
        _guard(node.right, depth + 1)
        return

    if isinstance(node, ast.UnaryOp):
        if not isinstance(node.op, (ast.UAdd, ast.USub)):
            raise CalculatorError(f"operator {type(node.op).__name__} is not allowed")
        _guard(node.operand, depth + 1)
        return

    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.func.id not in _ALLOWED_FUNCTIONS:
            raise CalculatorError("only sqrt/abs/round/min/max calls are allowed")
        if node.keywords:
            raise CalculatorError("keyword arguments are not allowed")
        if not 1 <= len(node.args) <= 2:
            raise CalculatorError("functions accept one or two positional arguments")
        for argument in node.args:
            _guard(argument, depth + 1)
        return

    raise CalculatorError(f"syntax {type(node).__name__} is not allowed")


def _evaluate(node: ast.AST) -> Any:
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.BinOp):
        return _BINOPS[type(node.op)](_evaluate(node.left), _evaluate(node.right))
    if isinstance(node, ast.UnaryOp):
        value = _evaluate(node.operand)
        return value if isinstance(node.op, ast.UAdd) else -value
    if isinstance(node, ast.Call):
        function = _ALLOWED_FUNCTIONS[node.func.id]  # type: ignore[union-attr]
        return function(*(_evaluate(argument) for argument in node.args))
    raise CalculatorError(f"cannot evaluate {type(node).__name__}")


def calculate(args: dict[str, Any], context: ToolContext) -> ToolResult:
    expression = str(args["expression"]).strip()
    if not expression:
        return ToolResult(False, "ERROR calculator_error: expression is empty", "calculator_error")
    if len(expression) > _MAX_EXPRESSION_LENGTH:
        return ToolResult(
            False,
            f"ERROR calculator_error: expression exceeds {_MAX_EXPRESSION_LENGTH} characters",
            "calculator_error",
        )

    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as exc:
        return ToolResult(
            False,
            f"ERROR calculator_error: invalid syntax: {exc.msg}",
            "calculator_error",
        )

    if sum(1 for _ in ast.walk(tree)) > _MAX_NODES:
        return ToolResult(
            False,
            f"ERROR calculator_error: expression exceeds {_MAX_NODES} nodes",
            "calculator_error",
        )

    try:
        _guard(tree, 0)
        value = _evaluate(tree.body)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise CalculatorError("result is not numeric")
        if not math.isfinite(float(value)):
            raise CalculatorError("result is not finite")
        if abs(value) > _MAX_RESULT:
            raise CalculatorError("result is too large")
    except ZeroDivisionError:
        return ToolResult(False, "ERROR calculator_error: division by zero", "calculator_error")
    except OverflowError:
        return ToolResult(False, "ERROR calculator_error: numeric overflow", "calculator_error")
    except (CalculatorError, ValueError) as exc:
        return ToolResult(False, f"ERROR calculator_error: {exc}", "calculator_error")

    text = str(value) if isinstance(value, int) else f"{value:.12g}"
    payload = {"expression": expression, "result": text}
    return ToolResult(True, json.dumps(payload, ensure_ascii=False))


SPEC = ToolSpec(
    name="calculator",
    description=(
        "Evaluate a safe arithmetic expression. Supports + - * / // % **, "
        "parentheses, and sqrt/abs/round/min/max. Use it for any numeric calculation."
    ),
    parameters={
        "type": "object",
        "properties": {
            "expression": {
                "type": "string",
                "description": "Arithmetic expression, e.g. '(12 + 8) * 3 / 4'.",
                "minLength": 1,
                "maxLength": _MAX_EXPRESSION_LENGTH,
            }
        },
        "required": ["expression"],
        "additionalProperties": False,
    },
    handler=calculate,
    side_effect=False,
    idempotent=True,
)