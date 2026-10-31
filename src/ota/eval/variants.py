"""The eval variants: one name in configs/eval_models.yaml is the whole recipe for an eval run.

The console's eval job passes only --eval-set and --model <name>, so the model, adapter, prompt style, design,
guardrails, decoding and budgets all come from the recipe. Anything that isn't built yet is refused with one sentence.
"""

from __future__ import annotations

import copy
import re
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import yaml

from ota.agent import prompt

if TYPE_CHECKING:
    from ota.agent.backends import ChatBackend

DEFAULT_PATH = Path("configs/eval_models.yaml")
BUDGETS_PATH = Path("configs/eval_e6.yaml")
NAME = re.compile(r"^[A-Za-z0-9._-]{1,64}$")
BACKENDS = ("hf", "ollama", "fake")
KEYS = ("experiment", "label", "backend", "model", "adapter", "tokenizer", "prompt", "design", "guardrails", "decoding", "budgets")
REQUIRED = ("experiment", "label", "backend", "model", "prompt")
BUDGET_KEYS = ("max_steps", "max_retrieval_calls")


class VariantError(ValueError):
    """A variant that can't run; the message names the setting and what to do."""


@dataclass(frozen=True)
class Variant:
    name: str
    experiment: str
    label: str
    backend: str
    model: str
    adapter: str | None
    tokenizer: str | None  # the Hugging Face model whose chat template renders an Ollama row; None: Qwen3-1.7B's
    prompt: str
    design: str
    guardrails: str
    decoding: dict
    budgets: dict
    as_written: dict  # the file's mapping for this variant with the file's defaults merged in: what the run hash sees


def _read(path: Path) -> dict:
    where = Path(path).as_posix()
    try:
        text = Path(path).read_text(encoding="utf-8")
    except OSError as err:
        raise VariantError(f"can't read the variants file {where}: {err.strerror}") from None
    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError as err:
        raise VariantError(f"{where} isn't valid YAML: {err}") from None
    if not isinstance(data, dict) or set(data) != {"defaults", "variants"}:
        raise VariantError(f"{where} must have exactly the top-level keys defaults and variants.")
    if not isinstance(data["defaults"], dict) or not isinstance(data["variants"], dict):
        raise VariantError(f"{where}: defaults and variants must each be a mapping.")
    return data


def variant_names(path: Path = DEFAULT_PATH) -> list[str]:
    return [str(name) for name in _read(path)["variants"]]


def _merged(defaults: dict, given: dict) -> dict:
    merged = copy.deepcopy(defaults)
    for key, value in given.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = {**merged[key], **copy.deepcopy(value)}
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def load_variant(name: str, path: Path = DEFAULT_PATH, budgets_path: Path = BUDGETS_PATH) -> Variant:
    if not NAME.match(name):
        raise VariantError(f"the variant name {name!r} must match [A-Za-z0-9._-]{{1,64}}: the console's job form allows nothing else.")
    where = Path(path).as_posix()
    data = _read(path)
    variants = {str(key): value for key, value in data["variants"].items()}
    if name not in variants:
        raise VariantError(f"no variant '{name}' in {where}; the variants are: {', '.join(variants)}.")
    given = variants[name]
    if not isinstance(given, dict):
        raise VariantError(f"variant {name} in {where} must be a mapping of settings.")
    for source, label in ((data["defaults"], "defaults"), (given, f"variant {name}")):
        unknown = sorted(str(key) for key in source if key not in KEYS)
        if unknown:
            raise VariantError(f"{where}: {label} has the unknown setting {unknown[0]}; the settings are {', '.join(KEYS)}.")
    written = _merged(data["defaults"], given)
    missing = [key for key in REQUIRED if key not in written]
    if missing:
        raise VariantError(f"variant {name} in {where} needs the setting {missing[0]}.")

    if written["prompt"] not in prompt.STYLES:
        raise VariantError(f"variant {name}: prompt must be one of {', '.join(prompt.STYLES)}, not {written['prompt']!r}.")
    backend = written["backend"]
    if backend == "groq":
        raise VariantError(f"variant {name}: the Groq backend isn't built yet (E6's frontier row); use one of {', '.join(BACKENDS)}.")
    if backend not in BACKENDS:
        raise VariantError(f"variant {name}: backend must be one of {', '.join(BACKENDS)}, not {backend!r}.")
    design = written.get("design", "agent")
    if design != "agent":
        raise VariantError(f"variant {name}: the routing design isn't built yet (E6); set design to agent.")
    guardrails = written.get("guardrails", "none")
    if guardrails != "none":
        raise VariantError(f"variant {name}: guardrail layers aren't built yet (E7); set guardrails to none.")
    decoding = {"temperature": 0, "max_new_tokens": 600, **(written.get("decoding") or {})}
    if decoding["temperature"] != 0:
        raise VariantError(f"variant {name}: sampling isn't built yet: evals decode greedily (temperature 0).")
    adapter = written.get("adapter")
    if adapter is not None and not Path(adapter).is_dir():
        raise VariantError(f"variant {name}: adapter folder {adapter} doesn't exist: put the trained adapter's folder in {where}.")
    tokenizer = written.get("tokenizer")
    if tokenizer is not None and backend != "ollama":
        raise VariantError(f"variant {name}: only an ollama row renders with a separate tokenizer; a {backend} row uses its model's.")

    if "budgets" in written:
        budgets = dict(written["budgets"])
    else:
        try:
            block = yaml.safe_load(Path(budgets_path).read_text(encoding="utf-8"))["budgets"]
        except (OSError, yaml.YAMLError, KeyError, TypeError):
            raise VariantError(f"can't read the budgets block of {Path(budgets_path).as_posix()}: give variant {name} its own budgets.") from None
        budgets = {key: block[key] for key in BUDGET_KEYS if key in block}

    return Variant(
        name=name, experiment=str(written["experiment"]), label=str(written["label"]), backend=backend,
        model=str(written["model"]), adapter=adapter, tokenizer=tokenizer, prompt=written["prompt"], design=design,
        guardrails=guardrails, decoding=decoding, budgets=budgets, as_written=written,
    )


def make_backend(variant: Variant) -> ChatBackend:
    """Build the variant's backend; the classes are imported here so that loading a variant never imports torch."""
    if variant.backend == "hf":
        from ota.agent.backends import HFBackend
        return HFBackend(variant.model, adapter=variant.adapter, max_new_tokens=variant.decoding["max_new_tokens"])
    if variant.backend == "ollama":
        from ota.agent.backends import OLLAMA_TOKENIZER, OllamaBackend
        return OllamaBackend(variant.model, max_new_tokens=variant.decoding["max_new_tokens"],
                             temperature=variant.decoding["temperature"], tokenizer_name=variant.tokenizer or OLLAMA_TOKENIZER)
    from ota.agent.backends import FakeBackend
    return FakeBackend()
