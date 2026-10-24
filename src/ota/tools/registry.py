"""Running a tool by name, with the arguments checked against the table the model knows."""

from __future__ import annotations

import json
import sys
from typing import Any, Callable

from ota.agent import prompt
from ota.tools import casualty, daylight, emergency, manuals, water, weather

# The one place that maps a tool's name to its function. Names, arguments and results are
# fixed by prompt.TOOLS (tests/test_tools.py checks they agree).
FUNCTIONS: dict[str, Callable[..., Any]] = {
    "search_manuals": manuals.search_manuals,
    "emergency_contacts": emergency.emergency_contacts,
    "daylight": daylight.daylight,
    "heat_index": weather.heat_index,
    "wind_chill": weather.wind_chill,
    "water_plan": water.water_plan,
    "casualty_report": casualty.casualty_report,
}
SCHEMAS = {tool["function"]["name"]: tool["function"]["parameters"] for tool in prompt.TOOLS}
EXAMPLES = {"number": "33", "integer": "4", "string": '"text"', "array": '["a", "b"]'}


def _fits(value: Any, spec: dict) -> bool:
    kind = spec.get("type")
    if kind == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if kind == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if kind == "string":
        return isinstance(value, str)
    if kind == "array":
        return isinstance(value, list) and all(_fits(item, spec.get("items", {})) for item in value)
    return True


def check_arguments(name: str, arguments: Any) -> str | None:
    """What is wrong with the arguments for this tool, and what would work; None if they're fine."""
    schema = SCHEMAS.get(name)
    if schema is None:
        return None
    properties, required = schema["properties"], schema["required"]
    if not isinstance(arguments, dict):
        return f"{name} takes a JSON object with {', '.join(required)}, not {type(arguments).__name__}."
    unknown = sorted(set(arguments) - set(properties))
    if unknown:
        return f"{name} doesn't take {', '.join(unknown)}. Its arguments: {', '.join(properties)}."
    missing = [key for key in required if key not in arguments]
    if missing:
        return f"{name} needs {', '.join(missing)}."
    for key, value in arguments.items():
        spec = properties[key]
        if "enum" in spec and value not in spec["enum"]:
            return f"{key} should be one of {', '.join(spec['enum'])}, not {value!r}."
        if not _fits(value, spec):
            kind = spec.get("type", "value")
            return f"{key} should be a {kind} (like {EXAMPLES.get(kind, '...')}), not {value!r}."
    return None


def run_tool(name: str, arguments: Any, functions: dict[str, Callable[..., Any]] | None = None) -> Any:
    """Run a tool the way the assistant does. Any problem comes back as {"error": "..."}: an
    unknown tool, bad arguments, a tool that isn't built yet, or a crash."""
    functions = FUNCTIONS if functions is None else functions
    if name not in functions:
        return {"error": f"Unknown tool '{name}'. Tools: {', '.join(functions)}."}
    problem = check_arguments(name, arguments)
    if problem:
        return {"error": problem}
    try:
        result = functions[name](**arguments)
    except NotImplementedError:
        return {"error": f"{name} isn't built yet (team plan T2)."}
    except Exception as err:  # the model gets a sentence, never a stack trace
        return {"error": f"{name} failed: {type(err).__name__}: {err}"}
    if not isinstance(result, (dict, list)):
        return {"error": f"{name} returned {type(result).__name__}, not JSON the model can read."}
    return result


# --------------------------------------------------------------------- the command line
def parse_arguments(pairs: list[str]) -> dict[str, Any]:
    """key=value pairs from the command line; a value is JSON when it parses, else text."""
    arguments: dict[str, Any] = {}
    for pair in pairs:
        key, sep, value = pair.partition("=")
        if not sep:
            raise ValueError(f"arguments look like key=value, not {pair!r}")
        try:
            arguments[key] = json.loads(value)
        except ValueError:
            arguments[key] = value
    return arguments


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if not argv or argv[0] in ("-h", "--help"):
        print("usage: python -m ota.tools <tool> key=value ...\ntools: " + ", ".join(FUNCTIONS))
        return 2
    try:
        result = run_tool(argv[0], parse_arguments(argv[1:]))
    except ValueError as err:
        print(f"error: {err}", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 1 if isinstance(result, dict) and "error" in result else 0
