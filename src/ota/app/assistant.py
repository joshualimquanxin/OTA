"""The assistant behind the app screen: the safety layer, then the model with its tools (owner: Joshua).

``load()`` builds it once (``ui.py`` keeps it with ``st.cache_resource``): the variant from
``configs/eval_models.yaml``, the pieces file and one warm-up search (as the eval harness does), the triage
classifier, and the model, which Ollama is asked to load before the first message. Then, per message:

1. ``route(text)``: the red-flag rules and the classifier, about 20 ms, so the screen can show the label
   and the number to call before the model starts;
2. ``reply(text, profile, router)``: the assistant loop (``ota.agent.loop``), then ``safety.apply``, the
   layer E7 measures. ``on_step`` hears each tool call as it starts, for the progress line.

Settings, each with an environment variable for the phone:
``OTA_ASSISTANT`` ``model`` (default) or ``demo`` (``demo.py``'s example answers, no model, for tests and a
laptop without Ollama); ``OTA_VARIANT`` (default ``e1-sft-qwen35-2b-q8``); ``OTA_ROUTER`` (the shipped classifier,
project log row 127); ``OTA_ENGINE`` ``langgraph`` (default, ``ota.agent.graph``) or ``loop`` (``ota.agent.loop``);
``OTA_TOOLS`` ``mcp`` (default, the tool server in ``ota.tools.mcp_client``) or ``direct`` (``harness.tools_for``).
The defaults are LangGraph and MCP since 12 Nov (project log rows 185, 186): both give the loop's results word for
word (tests/test_graph.py, tests/test_mcp.py, and the three demos on the laptop and the phone). ``loop`` and
``direct`` together are the set-up the evaluation runs (E1, E7, F10) used.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from ota.agent import loop, prompt
from ota.agent.backends import BackendError, ChatBackend
from ota.guardrails import safety
from ota.guardrails.safety import Route

VARIANT = "e1-sft-qwen35-2b-q8"                    # Qwen3.5-2B, 3 epochs, q8_0 on Ollama (row 159; was Qwen3-1.7B)
ROUTER_DIR = "models/router/20261104_router_4089ec"  # MiniLM-L6, tau 0.421 (row 127)
GUARDRAILS = "rules+classifier"
WARM_UP = {"user_message": "snake bite first aid"}

OnStep = Callable[[str, dict], None]


@dataclass
class Reply:
    answer: dict | None      # after the safety layer; None when the model gave no usable answer
    route: Route
    code: str | None         # the country whose numbers apply
    changes: list[str]       # what the safety layer changed
    problem: str | None      # why there is no answer, in plain words
    seconds: float


def problem_with(result: loop.Result, max_steps: int) -> str | None:
    """Why a loop result has no usable answer, or None when it has one."""
    if result.answer is not None:
        return None
    if result.budget_exhausted or result.text is None:
        return f"the model used its {max_steps} steps without finishing an answer"
    return "the model's answer wasn't in the answer format"


def engine():
    """The module whose ``answer`` runs the tool loop: ``ota.agent.graph`` (LangGraph, the default since row 185), or
    ``ota.agent.loop`` when ``OTA_ENGINE=loop``. Both give the same results (tests/test_graph.py)."""
    name = os.environ.get("OTA_ENGINE", "langgraph")
    if name == "langgraph":
        from ota.agent import graph

        return graph
    if name != "loop":
        raise ValueError(f"OTA_ENGINE must be langgraph or loop, not {name!r}")
    return loop


def tools_mode() -> str:
    """How the assistant reaches its tools: ``mcp`` (the MCP tool server, the default since row 186), or ``direct``
    (``harness.tools_for``, in this process) when ``OTA_TOOLS=direct``. Both give the same replies (tests/test_mcp.py)."""
    name = os.environ.get("OTA_TOOLS", "mcp")
    if name not in ("mcp", "direct"):
        raise ValueError(f"OTA_TOOLS must be mcp or direct, not {name!r}")
    return name


class Assistant:
    def __init__(self, backend: ChatBackend, settings: loop.Settings, tools: Callable[[str, Any], Any], *,
                 classifier: safety.Classifier | None, pieces_path: Path, label: str, guardrails: str = GUARDRAILS):
        self.backend, self.settings, self.tools = backend, settings, tools
        self.classifier, self.guardrails = classifier, guardrails
        self.pieces_path, self.label = pieces_path, label

    @classmethod
    def load(cls, variant_name: str | None = None, router_dir: str | None = None) -> "Assistant":
        from ota.eval import harness
        from ota.eval.variants import load_variant, make_backend
        from ota.guardrails.classifier import TriageClassifier

        variant = load_variant(variant_name or os.environ.get("OTA_VARIANT") or VARIANT)
        pieces_path = harness.pieces_file()
        if tools_mode() == "mcp":
            from ota.tools.mcp_client import McpTools

            tools = McpTools(pieces_path).__enter__()  # the server loads the embedder and the index when it starts
        else:
            tools = harness.tools_for(pieces_path)
        try:
            harness.warm_up(tools, WARM_UP)  # loads them for direct tools; for both, stops here if search can't work
            classifier = TriageClassifier.load(router_dir or os.environ.get("OTA_ROUTER") or ROUTER_DIR, threads=1)
            backend = make_backend(variant)
        except BaseException:
            # ui.py doesn't cache a failed load and tries again on the next message: stop this tool server first
            if hasattr(tools, "__exit__"):
                tools.__exit__(None, None, None)
            raise
        settings = loop.Settings(system_messages=prompt.system_messages(variant.prompt),
                                 max_steps=variant.budgets["max_steps"],
                                 max_retrieval_calls=variant.budgets["max_retrieval_calls"])
        preload(backend)
        return cls(backend, settings, tools, classifier=classifier, pieces_path=pieces_path, label=variant.label)

    def route(self, text: str) -> Route:
        return safety.route(text, self.guardrails, self.classifier)

    def reply(self, text: str, profile: dict | None, router: Route | None = None,
              on_step: OnStep | None = None) -> Reply:
        started = time.perf_counter()
        router = router or self.route(text)
        tools = self.tools
        if on_step is not None:
            def tools(name: str, arguments: Any) -> Any:
                on_step(name, arguments if isinstance(arguments, dict) else {})
                return self.tools(name, arguments)
        try:
            result = engine().answer(text, profile, self.backend, self.settings, tools=tools)
            answer, problem = result.answer, problem_with(result, self.settings.max_steps)
        except BackendError as error:
            answer, problem = None, str(error)
        code = safety.country_for(text, profile)
        shown, changes = safety.apply(answer, router, code)
        return Reply(shown, router, code, changes, problem, time.perf_counter() - started)


def preload(backend: ChatBackend) -> None:
    """Ask Ollama to load the model now, so the first message doesn't wait for it. Best effort: if Ollama
    isn't running, the first message says so."""
    client, model = getattr(backend, "client", None), getattr(backend, "model", None)
    if client is None or model is None:
        return
    try:
        client.generate(model=model, prompt="")
    except Exception:  # noqa: BLE001 - the first real message reports the problem in words
        pass


class DemoAdapter:
    """``demo.py``'s example answers behind the same two calls, with the rules but no classifier or model."""

    label = "example answers (demo.py), no model"
    guardrails = "rules"

    def __init__(self) -> None:
        from ota.app.sources import DEFAULT_CHUNKS

        self.pieces_path = Path(DEFAULT_CHUNKS)

    def route(self, text: str) -> Route:
        return safety.route(text, self.guardrails)

    def reply(self, text: str, profile: dict | None, router: Route | None = None,
              on_step: OnStep | None = None) -> Reply:
        from ota.app.demo import DemoAssistant

        started = time.perf_counter()
        router = router or self.route(text)
        code = safety.country_for(text, profile)
        shown, changes = safety.apply(DemoAssistant().answer(text, profile), router, code)
        return Reply(shown, router, code, changes, None, time.perf_counter() - started)


def load(mode: str | None = None) -> Assistant | DemoAdapter:
    """The assistant ``OTA_ASSISTANT`` names: ``model`` (default) or ``demo``."""
    mode = mode or os.environ.get("OTA_ASSISTANT", "model")
    if mode == "demo":
        return DemoAdapter()
    if mode != "model":
        raise ValueError(f"OTA_ASSISTANT must be model or demo, not {mode!r}")
    return Assistant.load()
