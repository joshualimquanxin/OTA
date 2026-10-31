"""Fine-tune the base model with LoRA on SFT conversations (owner: M).

The cluster console's "SFT training (LoRA)" job runs, from the repo folder:

    python3 -m ota.training.train_sft --config configs/<name>.yaml --resume auto

What a job does:

1. Reads the config (the keys of configs/train_lora_r16.yaml) and the conversations
   it names (format in ``sft_data``), and stops with a plain message if either is wrong.
2. Picks the run folder ``results/runs/<YYYYMMDD>_<experiment>_<hash>/``. With
   ``--resume auto`` it continues this config's unfinished run from its latest
   complete checkpoint, which is how a job paused by the cluster carries on.
3. Trains LoRA adapters with PEFT and TRL, Qwen3 thinking off. It logs curves for the
   console (``OTAMetricsCallback``) and saves a checkpoint each time it measures
   validation loss, keeping the best and the latest few. With ``stop_on_overfit`` on, it
   stops once that many checkpoints in a row bring no new best validation loss.
4. Loads the best checkpoint, saves its adapter to ``models/adapters/<run name>/`` for
   GGUF export, and writes ``metrics.json`` last, which marks the run finished.

The run folder holds config.yaml, env.txt, train_log.jsonl, checkpoints/,
fixed_prompts.jsonl (answers to a few fixed questions before and after training) and
metrics.json.

``pretend_pause_at_step`` (test configs only) stops a fresh run right after that
checkpoint, as if the cluster had paused the job, so resuming can be tried on demand.
"""

from __future__ import annotations

import argparse
import copy
import json
import re
import statistics
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, NamedTuple

import yaml
from transformers import TrainerCallback

from ota import runs
from ota.training.sft_data import DataError, build_examples, check_thinking_off, read_conversations

ADAPTERS_DIR = Path("models/adapters")
KEEP_CHECKPOINTS = 5  # the latest ones and the best (Hugging Face never deletes the best)
FIXED_PROMPT_TOKENS = 384
PRECISIONS = ("auto", "bf16", "fp16", "fp32")

# Every setting a config can have, with its default. None means "required" for base_model
# and data, "work it out" for experiment and variant, and "off" for the rest.
DEFAULTS: dict[str, Any] = {
    "experiment": None,  # default: the config file's name, e.g. train-lora-r16
    "variant": None,  # what the run is called on the console's Results page; default "LoRA r=16"
    "seed": 42,
    "base_model": None,
    "revision": None,  # a Hugging Face commit to pin; the cached main version otherwise
    "method": "lora",
    "lora": {"r": 16, "alpha": 16, "dropout": 0.0, "target_modules": "all-linear"},
    "sft": {"max_seq_length": 2048, "completion_only_loss": True, "packing": False},
    "train": {
        "lr": 2.0e-4, "scheduler": "cosine", "warmup_ratio": 0.03, "epochs": 2,
        "per_device_batch": 4, "grad_accum": 4, "max_grad_norm": 1.0, "weight_decay": 0.01,
        "precision": "auto", "gradient_checkpointing": True,
    },
    "data": {"train": None, "val": None},
    "log_every_steps": 10,
    "eval_every_steps": 50,  # validation loss and a checkpoint
    "fixed_prompts": [],
    "pretend_pause_at_step": None,
    "stop_on_overfit": {"enabled": False, "checkpoints": 4},
}
# Settings that say when to stop, not how to train: changing one continues the same run.
UNHASHED = ("stop_on_overfit",)


class ConfigError(ValueError):
    """A config (or a file it names) that can't be used, with what's wrong in plain words."""


@dataclass(frozen=True)
class Config:
    path: Path
    text: str  # the file as written, copied into the run folder
    settings: dict  # what the file says; the run's hash comes from these
    values: dict  # the settings with every default filled in


# --------------------------------------------------------------------- reading the config
def _merge(defaults: dict, given: dict, fail, prefix: str = "") -> dict:
    merged = copy.deepcopy(defaults)
    for key, value in given.items():
        name = f"{prefix}{key}"
        if key not in defaults:
            fail(f"unknown setting '{name}'")
        if isinstance(defaults[key], dict):
            if not isinstance(value, dict):
                fail(f"{name} should be a group of settings, like {name}: {{...}}")
            merged[key] = _merge(defaults[key], value, fail, prefix=f"{name}.")
        else:
            merged[key] = value
    return merged


def _get(values: dict, name: str) -> Any:
    for part in name.split("."):
        values = values[part]
    return values


def _check(values: dict, path: Path, fail) -> None:
    if not isinstance(values["base_model"], str) or not values["base_model"]:
        fail("base_model is required, e.g. base_model: Qwen/Qwen3-1.7B")
    for split in ("train", "val"):
        if not isinstance(values["data"][split], str) or not values["data"][split]:
            fail(f"data.{split} is required: a .jsonl file of conversations")
    if values["method"] == "qlora":
        fail("method: qlora isn't wired up yet (QLoRA comes with E2); use method: lora")
    if values["method"] != "lora":
        fail(f"method must be lora, not {values['method']!r}")
    if values["sft"]["packing"] is not False:
        fail("sft.packing isn't supported; set packing: false")
    if values["train"]["precision"] not in PRECISIONS:
        fail(f"train.precision must be one of {', '.join(PRECISIONS)}")
    for name in ("sft.completion_only_loss", "train.gradient_checkpointing"):
        if not isinstance(_get(values, name), bool):
            fail(f"{name} must be true or false")
    for name in ("seed", "lora.r", "sft.max_seq_length", "train.per_device_batch", "train.grad_accum",
                 "log_every_steps", "eval_every_steps"):
        value = _get(values, name)
        if not isinstance(value, int) or isinstance(value, bool) or value < (0 if name == "seed" else 1):
            fail(f"{name} must be a whole number{'' if name == 'seed' else ' of 1 or more'}")
    for name in ("lora.alpha", "lora.dropout", "train.lr", "train.warmup_ratio", "train.epochs",
                 "train.max_grad_norm", "train.weight_decay"):
        value = _get(values, name)
        if isinstance(value, str) and re.fullmatch(r"[0-9.]+e-?[0-9]+", value.strip()):
            fail(f"{name} must be a number: YAML reads {value} as text, so write it with a dot, "
                 f"e.g. {value.replace('e', '.0e', 1) if '.' not in value else value}")
        if not isinstance(value, (int, float)) or isinstance(value, bool) or value < 0:
            fail(f"{name} must be a number of 0 or more")
        if name in ("train.lr", "train.epochs") and value == 0:
            fail(f"{name} must be more than 0")
    if not 0 <= values["train"]["warmup_ratio"] < 1:
        fail("train.warmup_ratio must be at least 0 and below 1 (a share of all steps)")
    targets = values["lora"]["target_modules"]
    if targets != "all-linear" and not (isinstance(targets, list) and all(isinstance(t, str) for t in targets)):
        fail("lora.target_modules must be all-linear or a list of module names")

    if values["experiment"] is None:
        values["experiment"] = path.stem.lower().replace("_", "-")
    if not isinstance(values["experiment"], str) or not re.fullmatch(r"[a-z0-9][a-z0-9-]*", values["experiment"]):
        fail("experiment must be lowercase letters, digits and dashes (it goes in the run folder's name), "
             "e.g. experiment: smoke")
    if values["variant"] is None:
        values["variant"] = f"LoRA r={values['lora']['r']}"

    prompts = values["fixed_prompts"]
    if not isinstance(prompts, list) or not all(isinstance(p, str) and p.strip() for p in prompts):
        fail("fixed_prompts must be a list of questions, one per line starting with '- '")
    stop = values["stop_on_overfit"]
    if not isinstance(stop["enabled"], bool):
        fail("stop_on_overfit.enabled must be true or false")
    if not isinstance(stop["checkpoints"], int) or isinstance(stop["checkpoints"], bool) or stop["checkpoints"] < 1:
        fail("stop_on_overfit.checkpoints must be a whole number of 1 or more")
    pause, every = values["pretend_pause_at_step"], values["eval_every_steps"]
    if pause is not None and (not isinstance(pause, int) or isinstance(pause, bool) or pause < 1 or pause % every):
        fail(f"pretend_pause_at_step must be a step where a checkpoint is saved: a multiple of "
             f"eval_every_steps ({every})")


def hashed_settings(settings: dict) -> dict:
    """What a run's hash is made from: everything the file says that affects the model."""
    return {key: value for key, value in settings.items() if key not in UNHASHED}


def load_config(path: str | Path) -> Config:
    """Read and check a training config. Raises ConfigError saying what's wrong."""
    path = Path(path)

    def fail(message: str):
        raise ConfigError(f"{path}: {message}")

    try:
        text = path.read_text(encoding="utf-8")
    except OSError as err:
        raise ConfigError(f"can't read the config {path}: {err.strerror}") from None
    try:
        settings = yaml.safe_load(text) or {}
    except yaml.YAMLError as err:
        raise ConfigError(f"{path} isn't valid YAML: {err}") from None
    if not isinstance(settings, dict):
        fail("a config is a set of `key: value` settings")
    values = _merge(DEFAULTS, settings, fail)
    _check(values, path, fail)
    return Config(path=path, text=text, settings=settings, values=values)


# --------------------------------------------------------------------- pieces of a run
class PretendPause(Exception):
    """Raised right after the checkpoint named by pretend_pause_at_step is saved."""


class CheckpointNotes(TrainerCallback):
    """Says in the job log when a checkpoint is saved, and stops for a pretend pause."""

    def __init__(self, pause_at: int | None = None) -> None:
        self.pause_at = pause_at

    def on_save(self, args, state, control, **kwargs):  # noqa: ANN001
        losses = [e["eval_loss"] for e in state.log_history if e.get("step") == state.global_step and "eval_loss" in e]
        note = f" (val loss {losses[-1]:.4f})" if losses else ""
        print(f"Saved checkpoint-{state.global_step}{note}", flush=True)
        if state.global_step == self.pause_at:
            raise PretendPause(self.pause_at)


class StopWhenOverfitting(TrainerCallback):
    """Stops training once this many checkpoints in a row bring no new best validation
    loss. The trainer then loads the best checkpoint, as at any normal end. It counts from
    the log history saved in each checkpoint, so a requeued job carries on counting."""

    def __init__(self, checkpoints: int, metrics_log=None) -> None:
        self.checkpoints = checkpoints
        self.metrics_log = metrics_log
        self.stopped_at: int | None = None
        self.best_step: int | None = None

    def _since_best(self, evals: list[dict]) -> int:
        losses = [e["eval_loss"] for e in evals]
        return len(losses) - 1 - losses.index(min(losses))

    def on_evaluate(self, args, state, control, **kwargs):  # noqa: ANN001
        evals = [e for e in state.log_history if "eval_loss" in e]
        if not evals or self._since_best(evals) < self.checkpoints:
            return
        self.stopped_at = state.global_step
        self.best_step = min(evals, key=lambda e: e["eval_loss"])["step"]
        control.should_training_stop = True
        best = f"checkpoint-{self.best_step}"
        print(f"OTA_STOPPED_OVERFITTING checkpoints={self.checkpoints} best={best}", flush=True)
        print(f"Stopping at step {self.stopped_at}: {self.checkpoints} checkpoints in a row with no new best "
              f"validation loss. The best is {best}.", flush=True)
        if self.metrics_log is not None:
            self.metrics_log.end_fields.update(stopped_overfitting=True, stopped_after_checkpoints=self.checkpoints)


def _precision(choice: str, torch) -> tuple[str, Any]:
    """The precision to train in and the dtype to load the model in. auto: BF16 on GPUs
    that have it (Ampere and newer), FP16 on older ones, FP32 without a GPU."""
    if choice == "auto":
        if not torch.cuda.is_available():
            choice = "fp32"
        else:  # without including_emulation=False, torch also says yes to cards that only emulate BF16
            choice = "bf16" if torch.cuda.is_bf16_supported(including_emulation=False) else "fp16"
    return choice, {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[choice]


def generate_answers(model, tokenizer, prompts: list[str], record: dict) -> list[str]:
    """Greedy answers with thinking off, using the system prompt and tools of a training
    conversation. Each answer is what the model wrote up to its end-of-turn token."""
    import torch
    from transformers import GenerationConfig

    messages = record["messages"]
    system = [messages[0]] if messages[0]["role"] == "system" else []
    texts = [
        tokenizer.apply_chat_template(system + [{"role": "user", "content": prompt}], tools=record.get("tools") or None,
                                      add_generation_prompt=True, enable_thinking=False, tokenize=False)
        for prompt in prompts
    ]
    side, tokenizer.padding_side = tokenizer.padding_side, "left"
    try:
        batch = tokenizer(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
    finally:
        tokenizer.padding_side = side
    settings = GenerationConfig(max_new_tokens=FIXED_PROMPT_TOKENS, do_sample=False, use_cache=True,
                                eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id)
    training = model.training
    model.eval()
    with torch.no_grad():
        output = model.generate(**batch, generation_config=settings)
    model.train(training)
    answers = []
    for row in output[:, batch["input_ids"].shape[1]:]:
        text = tokenizer.decode(row, skip_special_tokens=False).split(tokenizer.eos_token)[0]
        answers.append(text.replace(tokenizer.pad_token, "") if tokenizer.pad_token else text)
    return answers


def _write_fixed_prompts(path: Path, prompts: list[str], before: list[str], after: list[str]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for prompt, first, last in zip(prompts, before, after):
            handle.write(json.dumps({"prompt": prompt, "before": first, "after": last}, ensure_ascii=False) + "\n")


def _earlier_answers(path: Path) -> dict[str, str]:
    """The before answers written when the run started, by prompt."""
    if not path.exists():
        return {}
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return {row["prompt"]: row.get("before", "") for row in rows}


def _record_start(run_dir: Path, config: Config, choice: runs.RunChoice, precision: str) -> dict[str, str]:
    """On a fresh start, copy the config and write env.txt; on a resume, add a line to
    env.txt. Returns where the job is running (node, GPU, library versions)."""
    env = runs.environment_info()
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    if choice.resume_from:
        runs.add_resume_note(run_dir, f"from {choice.resume_from.name} on node {env['node']}, {env['gpu_name']}, "
                                      f"job {env['slurm_job_id']}, {now}")
        return env
    values = config.values
    train_file, val_file = Path(values["data"]["train"]), Path(values["data"]["val"])
    (run_dir / "config.yaml").write_text(config.text, encoding="utf-8")
    runs.write_env(run_dir, {
        "run_id": run_dir.name, "started": now, "config_file": config.path.as_posix(), **env,
        "precision": precision, "base_model": values["base_model"],
        "base_model_revision": runs.model_revision(values["base_model"], values["revision"]),
        "train_data": train_file.as_posix(), "train_data_sha256": runs.file_sha256(train_file),
        "val_data": val_file.as_posix(), "val_data_sha256": runs.file_sha256(val_file),
    })
    return env


def _trainer_settings(values: dict, run_dir: Path, precision: str):
    """The config, in TRL's terms. Validation loss and a checkpoint come together every
    eval_every_steps, so the best checkpoint is always one that was saved."""
    import torch
    from trl import SFTConfig

    train, every = values["train"], values["eval_every_steps"]
    return SFTConfig(
        output_dir=str(run_dir / runs.CHECKPOINTS),
        seed=values["seed"], data_seed=values["seed"],
        learning_rate=train["lr"], lr_scheduler_type=train["scheduler"],
        warmup_steps=float(train["warmup_ratio"]),  # Transformers 5: a float below 1 is a share of all steps
        num_train_epochs=train["epochs"],
        per_device_train_batch_size=train["per_device_batch"], per_device_eval_batch_size=train["per_device_batch"],
        gradient_accumulation_steps=train["grad_accum"],
        max_grad_norm=train["max_grad_norm"], weight_decay=train["weight_decay"],
        bf16=precision == "bf16", fp16=precision == "fp16",
        gradient_checkpointing=train["gradient_checkpointing"],
        logging_steps=values["log_every_steps"],
        eval_strategy="steps", eval_steps=every, eval_on_start=True,
        save_strategy="steps", save_steps=every, save_total_limit=KEEP_CHECKPOINTS,
        load_best_model_at_end=True, metric_for_best_model="eval_loss", greater_is_better=False,
        max_length=values["sft"]["max_seq_length"], packing=False,
        # Tokenised data only gets its prompt masked when this is said outright (TRL 1.x).
        completion_only_loss=values["sft"]["completion_only_loss"],
        # No base here has experts. Left unset, TRL reads this from the model's config, and Granite's names it anyway.
        router_aux_loss_coef=0.0,
        disable_tqdm=True,  # one printed line per logging step instead of a progress bar
        report_to="none",
        dataloader_pin_memory=torch.cuda.is_available(),  # pinning only helps when copying to a GPU
    )


class LogSummary(NamedTuple):
    step_time: float | None  # median seconds per step
    runtime: float | None  # training time summed over every start of the job
    resumed_at: list[int]  # the steps the job resumed from
    gpus: list[str]  # each GPU type the run trained on, in order


def _log_summary(path: Path) -> LogSummary:
    """What train_log.jsonl says about the whole run, across every start of the job."""
    records = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            records.append(json.loads(line))
        except ValueError:
            continue
    per_step = {r["step"]: r["sec_per_step"] for r in records
                if r.get("type") == "train" and isinstance(r.get("sec_per_step"), (int, float))}
    step_time = statistics.median(per_step.values()) if per_step else None

    total, segment = 0.0, []  # a segment is one start of the job: its meta record and what followed
    for record in records + [{"type": "meta"}]:
        if record.get("type") == "meta" and segment:
            end = next((r for r in segment if r.get("type") == "end" and isinstance(r.get("train_runtime"), (int, float))), None)
            if end:
                total += float(end["train_runtime"])
            elif "time" in segment[0] and "time" in segment[-1]:
                total += (datetime.fromisoformat(segment[-1]["time"]) - datetime.fromisoformat(segment[0]["time"])).total_seconds()
            segment = []
        segment.append(record)
    metas = [r for r in records if r.get("type") == "meta"]
    resumed = [int(r["resumed_from_step"]) for r in metas if r.get("resumed_from_step")]
    gpus = list(dict.fromkeys(r["gpu_name"] for r in metas if r.get("gpu_name")))
    return LogSummary(step_time, total or None, resumed, gpus)


def _metrics(trainer, run_dir: Path, values: dict, env: dict, adapter_dir: Path, sizes: tuple[int, int],
             stopper: StopWhenOverfitting | None = None) -> dict:
    """metrics.json for a training run, in the rich form the console reads."""
    import torch

    state = trainer.state
    summary = _log_summary(run_dir / "train_log.jsonl")
    # Speed and memory only compare between runs on one GPU type (doc 04 §9). A run that
    # resumed on another type has no single answer, so it doesn't give one.
    moved = len(summary.gpus) > 1
    train_losses = [e["loss"] for e in state.log_history if "loss" in e]
    eval_losses = [e["eval_loss"] for e in state.log_history if "eval_loss" in e]
    trainable, total = trainer.model.get_nb_trainable_parameters()
    measured = {
        "val_loss": state.best_metric if state.best_metric is not None else min(eval_losses, default=None),
        "train_loss": train_losses[-1] if train_losses else None,
        "peak_gpu_mem_gb": torch.cuda.max_memory_reserved() / 1024**3 if torch.cuda.is_available() and not moved else None,
        "step_time_s": None if moved else summary.step_time,
        "train_runtime_s": summary.runtime,
        "trainable_pct": 100.0 * trainable / total,
    }
    metrics = {
        "schema": "ota.metrics/v1", "run_id": run_dir.name, "kind": "training",
        "experiment": values["experiment"], "variant": values["variant"], "model": values["base_model"],
        "method": values["method"], "lora_r": values["lora"]["r"], "seed": values["seed"],
        "gpu_name": " + ".join(summary.gpus) or env["gpu_name"],
        "n_train_examples": sizes[0], "n_val_examples": sizes[1],
        "best_checkpoint": Path(state.best_model_checkpoint).name if state.best_model_checkpoint else None,
        "adapter_dir": adapter_dir.as_posix(), "resumed_at_steps": summary.resumed_at,
        "metrics": {key: {"value": float(value)} for key, value in measured.items() if value is not None},
    }
    if moved:
        metrics["note"] = "Trained on more than one GPU type, so step time and peak GPU memory are left out."
    if stopper is not None and stopper.stopped_at is not None:
        metrics["stopped_overfitting"] = {"at_step": stopper.stopped_at, "after_checkpoints": stopper.checkpoints,
                                          "best_step": stopper.best_step}
    return metrics


# --------------------------------------------------------------------- the job
def train(config: Config, *, resume: bool = True) -> int:
    values = config.values
    train_file, val_file = Path(values["data"]["train"]), Path(values["data"]["val"])
    for path in (train_file, val_file):
        if not path.is_file():
            raise ConfigError(f"{config.path}: the data file {path.as_posix()} doesn't exist")
    train_records, val_records = read_conversations(train_file), read_conversations(val_file)

    digest = runs.run_hash(hashed_settings(config.settings), [train_file, val_file])
    choice = runs.choose_run(runs.RUNS_DIR, values["experiment"], digest,
                             today=datetime.now().strftime("%Y%m%d"), resume=resume)
    run_dir = choice.run_dir
    for path in choice.skipped:
        print(f"Skipping the half-saved {path.name}: the job stopped while saving it. Training writes it again.")
    if choice.resume_from:
        print(f"Run folder: {run_dir.as_posix()} (continuing)")
        print(f"Resuming from {choice.resume_from.name}")
    else:
        print(f"Run folder: {run_dir.as_posix()} (new run)")

    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
    from trl import SFTTrainer

    from ota.training.ota_metrics_callback import OTAMetricsCallback

    set_seed(values["seed"])
    load = runs.load_settings(values["base_model"], values["revision"])
    tokenizer = AutoTokenizer.from_pretrained(values["base_model"], **load)
    if not check_thinking_off(tokenizer):
        print(f"This chat template has no thinking mode, so there is nothing to turn off: {values['base_model']}")
    max_length = values["sft"]["max_seq_length"]
    train_examples, train_dropped = build_examples(tokenizer, train_records, max_length)
    val_examples, val_dropped = build_examples(tokenizer, val_records, max_length)
    for label, examples, records, dropped in (("Training", train_examples, train_records, train_dropped),
                                              ("Validation", val_examples, val_records, val_dropped)):
        note = f"; {dropped} longer than {max_length} tokens left out" if dropped else ""
        print(f"{label} data: {len(examples)} examples (one per assistant turn) from {len(records)} conversations{note}")
        if not examples:
            raise DataError(f"no {label.lower()} examples are {max_length} tokens or shorter")

    precision, dtype = _precision(values["train"]["precision"], torch)
    model = AutoModelForCausalLM.from_pretrained(values["base_model"], dtype=dtype, **load)
    if torch.cuda.is_available():
        model.to("cuda")
    model.config.use_cache = False  # no generation cache while training
    lora = values["lora"]
    print(f"Model: {values['base_model']} in {precision.upper()}, LoRA r={lora['r']} on {lora['target_modules']}")

    run_dir.mkdir(parents=True, exist_ok=True)
    env = _record_start(run_dir, config, choice, precision)
    prompts, fixed_path = values["fixed_prompts"], run_dir / "fixed_prompts.jsonl"
    if prompts and not choice.resume_from:
        print(f"Answering the {len(prompts)} fixed prompts before training...")
        before = generate_answers(model, tokenizer, prompts, train_records[0])
        _write_fixed_prompts(fixed_path, prompts, before, [""] * len(prompts))

    trainer = SFTTrainer(
        model=model, args=_trainer_settings(values, run_dir, precision), processing_class=tokenizer,
        train_dataset=Dataset.from_list(train_examples), eval_dataset=Dataset.from_list(val_examples),
        peft_config=LoraConfig(r=lora["r"], lora_alpha=lora["alpha"], lora_dropout=lora["dropout"],
                               target_modules=lora["target_modules"], task_type="CAUSAL_LM"),
    )
    metrics_log = OTAMetricsCallback(run_dir)
    trainer.add_callback(metrics_log)
    pause_at = None if choice.resume_from else values["pretend_pause_at_step"]
    trainer.add_callback(CheckpointNotes(pause_at))
    stopper = None
    if values["stop_on_overfit"]["enabled"]:
        stopper = StopWhenOverfitting(values["stop_on_overfit"]["checkpoints"], metrics_log)
        trainer.add_callback(stopper)
    try:
        trainer.train(resume_from_checkpoint=str(choice.resume_from) if choice.resume_from else None)
    except PretendPause:
        print(f"Pretend pause: stopped right after saving checkpoint-{pause_at}, as if the cluster had paused "
              f"the job (pretend_pause_at_step in the config). The run is not finished. Press \"Run again\" "
              f"on this job in the console to continue it from checkpoint-{pause_at}.")
        return 0

    adapter_dir = ADAPTERS_DIR / run_dir.name
    trainer.save_model(str(adapter_dir))  # the best checkpoint's adapter, loaded at the end of training
    if prompts:
        print(f"Answering the {len(prompts)} fixed prompts after training...")
        earlier = _earlier_answers(fixed_path)
        after = generate_answers(trainer.model, tokenizer, prompts, train_records[0])
        _write_fixed_prompts(fixed_path, prompts, [earlier.get(p, "") for p in prompts], after)
    metrics = _metrics(trainer, run_dir, values, env, adapter_dir, (len(train_examples), len(val_examples)), stopper)
    runs.write_metrics(run_dir, metrics)

    val_loss = metrics["metrics"].get("val_loss", {}).get("value")
    loss = f" (val loss {val_loss:.4f})" if val_loss is not None else ""
    print(f"Finished at step {trainer.state.global_step}. Best checkpoint: {metrics['best_checkpoint']}{loss}.")
    print(f"Adapter for GGUF export: {adapter_dir.as_posix()}")
    if "note" in metrics:
        print(metrics["note"])
    print(f"metrics.json written to {run_dir.as_posix()}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fine-tune the base model with LoRA (the console's SFT training job).")
    parser.add_argument("--config", required=True, help="a YAML file in configs/, e.g. configs/sft_smoke.yaml")
    parser.add_argument("--resume", choices=("auto", "no"), default="auto",
                        help="auto: continue this config's unfinished run from its latest checkpoint (default); "
                             "no: always start a new run")
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)  # the job log updates line by line
    try:
        return train(load_config(args.config), resume=args.resume == "auto")
    except (ConfigError, DataError) as err:
        print(f"Can't train: {err}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
