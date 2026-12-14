"""Built-in tools and the default registry factory."""

from __future__ import annotations

from app.tools import calculator, read_docs, search, todo, weather
from app.tools.registry import ToolRegistry, ToolSpec

__all__ = ["ToolRegistry", "ToolSpec", "build_default_registry"]


def build_default_registry() -> ToolRegistry:
    registry = ToolRegistry()
    for module in (calculator, search, weather, todo, read_docs):
        registry.register(module.SPEC)
    return registry