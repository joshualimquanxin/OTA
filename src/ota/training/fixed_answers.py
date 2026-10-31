"""Answer a run's fixed prompts with one saved checkpoint (owner: M).

A run only writes its "after" answers when it finishes, so a run that was stopped has
none. The cluster console's "Before and after fine-tuning" section submits this as a
short GPU job, from the repo folder:

    python3 -m ota.training.fixed_answers --run results/runs/<name> --checkpoint checkpoint-300

It loads the base model the run's config.yaml names, adds that checkpoint's adapter, and
writes ``<run>/fixed_answers/checkpoint-300.jsonl`` with one
``{"prompt", "before", "after"}`` per line, the same as ``fixed_prompts.jsonl``.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

from ota import runs
from ota.training.sft_data import DataError, read_conversations
from ota.training.train_sft import (
    ConfigError,
    _earlier_answers,
    _precision,
    _write_fixed_prompts,
    generate_answers,
    load_config,
)

ANSWERS_DIR = "fixed_answers"
_CHECKPOINT = re.compile(r"^checkpoint-\d+$")


def answer(run_dir: str | Path, checkpoint: str) -> Path:
    """Write the answers from ``checkpoint`` and return where. Raises ConfigError if it can't."""
    run_dir = Path(run_dir)
    if not _CHECKPOINT.match(checkpoint):
        raise ConfigError(f"{checkpoint} isn't a checkpoint name, e.g. checkpoint-300")
    folder = run_dir / runs.CHECKPOINTS / checkpoint
    if not folder.is_dir():
        raise ConfigError(f"{run_dir.as_posix()} has no {checkpoint}: the run may have deleted it to save space")
    config = load_config(run_dir / "config.yaml")
    values = config.values
    prompts = values["fixed_prompts"]
    if not prompts:
        raise ConfigError(f"{run_dir.as_posix()}'s config has no fixed_prompts to answer")
    record = read_conversations(Path(values["data"]["train"]))[0]  # for the system prompt and tools

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    load = runs.load_settings(values["base_model"], values["revision"])
    tokenizer = AutoTokenizer.from_pretrained(values["base_model"], **load)
    _, dtype = _precision(values["train"]["precision"], torch)
    model = AutoModelForCausalLM.from_pretrained(values["base_model"], dtype=dtype, **load)
    model = PeftModel.from_pretrained(model, str(folder))
    if torch.cuda.is_available():
        model.to("cuda")
    print(f"Answering the {len(prompts)} fixed prompts with {checkpoint}...", flush=True)
    after = generate_answers(model, tokenizer, prompts, record)

    earlier = _earlier_answers(run_dir / "fixed_prompts.jsonl")
    target = run_dir / ANSWERS_DIR / f"{checkpoint}.jsonl"
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(".partial")
    _write_fixed_prompts(partial, prompts, [earlier.get(p, "") for p in prompts], after)
    partial.replace(target)  # the console never reads half a file
    print(f"Answers written to {target.as_posix()}", flush=True)
    return target


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Answer a run's fixed prompts with one saved checkpoint.")
    parser.add_argument("--run", required=True, help="the run folder, e.g. results/runs/20261031_e1-sft_ab12cd")
    parser.add_argument("--checkpoint", required=True, help="e.g. checkpoint-300")
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    try:
        answer(args.run, args.checkpoint)
    except (ConfigError, DataError) as err:
        print(f"Can't answer: {err}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
