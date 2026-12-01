"""Typed skill registration, OpenAI tool schemas, and directory-based loading."""

from __future__ import annotations

import asyncio
import contextvars
import hashlib
import importlib.util
import inspect
import json
import re
import sys
import types
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Literal, Union, get_args, get_origin, get_type_hints


@dataclass(frozen=True)
class Skill:
    name: str
    description: str
    function: Callable[..., Any]
    parameters: dict[str, Any]

    def as_openai_tool(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


def _doc_parts(docstring: str) -> tuple[str, dict[str, str]]:
    """Extract a short summary and parameter descriptions from common Args sections."""
    lines = inspect.cleandoc(docstring or "").splitlines()
    summary_lines: list[str] = []
    descriptions: dict[str, str] = {}
    in_args = False
    current: str | None = None

    for line in lines:
        stripped = line.strip()
        if stripped.lower() in {"args:", "arguments:", "parameters:"}:
            in_args = True
            continue
        if in_args:
            match = re.match(r"(\w+)\s*(?:\([^)]*\))?\s*:\s*(.*)", stripped)
            if match:
                current = match.group(1)
                descriptions[current] = match.group(2).strip()
            elif current and stripped:
                descriptions[current] = f"{descriptions[current]} {stripped}".strip()
            elif stripped.endswith(":"):
                in_args = False
        elif stripped and not summary_lines:
            summary_lines.append(stripped)
    return " ".join(summary_lines), descriptions


def _type_schema(annotation: Any) -> dict[str, Any]:
    origin = get_origin(annotation)
    args = get_args(annotation)

    if annotation is Any:
        return {}
    if origin is Literal:
        values = list(args)
        schema: dict[str, Any] = {"enum": values}
        if values:
            schema["type"] = _json_type(type(values[0]))
        return schema
    if origin in (Union, types.UnionType):
        non_null = [arg for arg in args if arg is not type(None)]
        if len(non_null) == 1 and len(non_null) != len(args):
            inner = _type_schema(non_null[0])
            inner["type"] = [inner["type"], "null"] if "type" in inner else ["null"]
            return inner
        return {"anyOf": [_type_schema(arg) for arg in args]}
    if origin in (list, tuple, set, frozenset):
        return {"type": "array", "items": _type_schema(args[0]) if args else {}}
    if origin in (dict,):
        return {
            "type": "object",
            "additionalProperties": _type_schema(args[1]) if len(args) > 1 else {},
        }
    if inspect.isclass(annotation) and issubclass(annotation, Enum):
        values = [member.value for member in annotation]
        return {"type": _json_type(type(values[0])) if values else "string", "enum": values}
    return {"type": _json_type(annotation)}


def _json_type(annotation: Any) -> str:
    return {
        str: "string",
        int: "integer",
        float: "number",
        bool: "boolean",
        type(None): "null",
    }.get(annotation, "object")


class SkillRegistry:
    """A registry of callable skills and their generated tool definitions."""

    def __init__(self) -> None:
        self._skills: dict[str, Skill] = {}
        self._loaded_files: set[Path] = set()

    def register(self, function: Callable[..., Any], name: str | None = None) -> Callable[..., Any]:
        skill_name = name or function.__name__
        signature = inspect.signature(function)
        try:
            hints = get_type_hints(function)
        except (NameError, TypeError):
            hints = function.__annotations__
        description, parameter_descriptions = _doc_parts(inspect.getdoc(function) or "")
        properties: dict[str, Any] = {}
        required: list[str] = []

        for parameter_name, parameter in signature.parameters.items():
            if parameter.kind in (parameter.VAR_POSITIONAL, parameter.VAR_KEYWORD):
                raise TypeError(f"Skill {skill_name!r} cannot use variadic parameters.")
            annotation = hints.get(parameter_name, parameter.annotation)
            schema = _type_schema(annotation) if annotation is not inspect.Parameter.empty else {}
            if parameter_name in parameter_descriptions:
                schema["description"] = parameter_descriptions[parameter_name]
            properties[parameter_name] = schema
            if parameter.default is inspect.Parameter.empty:
                required.append(parameter_name)

        if skill_name in self._skills:
            raise ValueError(f"A skill named {skill_name!r} is already registered.")
        self._skills[skill_name] = Skill(
            name=skill_name,
            description=description or skill_name.replace("_", " "),
            function=function,
            parameters={
                "type": "object",
                "properties": properties,
                "required": required,
                "additionalProperties": False,
            },
        )
        return function

    def register_external(
        self,
        name: str,
        description: str,
        parameters: dict[str, Any],
        function: Callable[..., Any],
    ) -> None:
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", name):
            raise ValueError(f"Invalid external skill name: {name!r}")
        if not isinstance(parameters, dict) or parameters.get("type") != "object":
            raise TypeError("External skill parameters must be a JSON Schema object.")
        properties = parameters.get("properties", {})
        required = parameters.get("required", [])
        if not isinstance(properties, dict) or not isinstance(required, list):
            raise TypeError("External skill schema has invalid properties or required fields.")
        if any(not isinstance(item, str) or item not in properties for item in required):
            raise ValueError("External skill schema has invalid required fields.")
        json.dumps(parameters)
        if name in self._skills:
            raise ValueError(f"A skill named {name!r} is already registered.")
        self._skills[name] = Skill(
            name=name,
            description=description or name.replace("_", " "),
            function=function,
            parameters=parameters,
        )

    def unregister(self, name: str) -> None:
        self._skills.pop(name, None)

    def get(self, name: str) -> Skill:
        try:
            return self._skills[name]
        except KeyError as error:
            raise KeyError(f"Unknown skill: {name}") from error

    def __contains__(self, name: str) -> bool:
        return name in self._skills

    def __iter__(self):
        return iter(self._skills.values())

    def tool_schemas(self) -> list[dict[str, Any]]:
        return [skill.as_openai_tool() for skill in self._skills.values()]

    def names(self) -> list[str]:
        return list(self._skills)

    def load_directory(self, directory: str | Path) -> list[str]:
        """Import each top-level Python skill module exactly once."""
        path = Path(directory).resolve()
        if not path.is_dir():
            raise FileNotFoundError(f"Skills directory does not exist: {path}")
        loaded: list[str] = []
        for file_path in sorted(path.glob("*.py")):
            resolved = file_path.resolve()
            if file_path.name.startswith("_") or resolved in self._loaded_files:
                continue
            existing_module = next(
                (
                    module for module in sys.modules.values()
                    if getattr(module, "__file__", None)
                    and Path(module.__file__).resolve() == resolved
                ),
                None,
            )
            module_name = (
                existing_module.__name__
                if existing_module
                else f"_afsha_skill_{file_path.stem}_{hashlib.sha256(str(resolved).encode()).hexdigest()[:12]}"
            )
            if existing_module is None:
                spec = importlib.util.spec_from_file_location(module_name, file_path)
                if spec is None or spec.loader is None:
                    raise ImportError(f"Cannot load skill module: {file_path}")
                module = importlib.util.module_from_spec(spec)
                sys.modules[module_name] = module
                registered_before = set(self._skills)
                token = _active_registry.set(self)
                try:
                    spec.loader.exec_module(module)
                except Exception:
                    for skill_name in set(self._skills) - registered_before:
                        if self._skills[skill_name].function.__module__ == module_name:
                            del self._skills[skill_name]
                    sys.modules.pop(module_name, None)
                    raise
                finally:
                    _active_registry.reset(token)
            elif self is not registry:
                for skill in registry:
                    if (
                        getattr(skill.function, "__module__", None) == module_name
                        and skill.name not in self
                    ):
                        self.register(skill.function, name=skill.name)
            self._loaded_files.add(resolved)
            loaded.extend(
                skill.name for skill in self._skills.values()
                if getattr(skill.function, "__module__", None) == module_name
            )
        return loaded

    async def execute(self, name: str, arguments: dict[str, Any]) -> Any:
        if not isinstance(arguments, dict):
            raise TypeError("Tool arguments must be a JSON object.")
        skill = self.get(name)
        if inspect.iscoroutinefunction(skill.function):
            return await skill.function(**arguments)
        return await asyncio.to_thread(skill.function, **arguments)


registry = SkillRegistry()
_active_registry: contextvars.ContextVar[SkillRegistry | None] = contextvars.ContextVar(
    "afsha_active_skill_registry",
    default=None,
)


def register_skill(
    function: Callable[..., Any] | None = None,
    *,
    name: str | None = None,
) -> Any:
    """Register a function as an Afsha skill, directly or as a decorator factory."""
    def decorate(target: Callable[..., Any]) -> Callable[..., Any]:
        destination = _active_registry.get() or registry
        return destination.register(target, name=name)

    return decorate(function) if function is not None else decorate


def load_skills(directory: str | Path | None = None) -> list[str]:
    skill_dir = Path(directory) if directory is not None else Path(__file__).resolve().parent.parent / "skills"
    return registry.load_directory(skill_dir)


def tool_result_text(value: Any) -> str:
    """Convert a tool result to the string content expected by chat completions."""
    if isinstance(value, str):
        return value
    try:
        return json.dumps(value, ensure_ascii=False, default=str)
    except (TypeError, ValueError):
        return str(value)
