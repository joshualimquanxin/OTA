"""Training logger for the OTA Cluster Console's charts (owner: M).

Add one line to the training script after the trainer is built:

    from ota.training.ota_metrics_callback import OTAMetricsCallback
    trainer.add_callback(OTAMetricsCallback(run_dir))   # run_dir = results/runs/<date>_<exp>_<hash>

It works with HF ``Trainer``, TRL ``SFTTrainer`` and Unsloth, because they all
use the Trainer callback system. It appends one JSON object per line to
``<run_dir>/train_log.jsonl``:

    {"type": "meta", ...}   at every (re)start: model, GPU, batch, LR schedule, resume step
    {"type": "train", ...}  every logging step: loss, grad_norm, learning_rate, epoch, GPU memory, sec/step
    {"type": "eval", ...}   every evaluation: eval_loss and any other eval_* metric
    {"type": "end", ...}    once at the end: runtime, mean train loss, peak GPU memory, best checkpoint

The file is append-only, so a job that is preempted and requeued keeps adding to
it after resuming from its checkpoint; readers keep the last record per
(type, step). It also prints ``OTA_TRAIN_LOG=<path>`` to stdout so the console
can find the file from the job log.

These records are for plotting curves. Numbers for the report still come only
from ``metrics.json`` (doc 08 §4).

Heads-up for Transformers 5.x: ``TrainingArguments`` no longer accepts
``warmup_ratio``. Pass the config's ``warmup_ratio: 0.03`` as
``warmup_steps=0.03`` (a float below 1 is read as a ratio of total steps).
This callback records it as ``warmup_ratio`` either way.

Tested with Transformers 5.20.2 and PyTorch 2.14.1 (CPU): train, eval and end
records, and a resume from a checkpoint.
"""

from __future__ import annotations

import json
import math
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from transformers import TrainerCallback

SCHEMA = "ota.train_log/v1"
_SCALARS = (bool, int, float, str)


def _plain(value: Any) -> Any:
    """Turn tensors and numpy scalars into plain numbers, and NaN/inf into text.

    JSON has no NaN or infinity, so they are written as the strings "nan",
    "inf" and "-inf". The console treats them as a diverged run.
    """
    if hasattr(value, "item"):
        try:
            value = value.item()
        except (TypeError, ValueError, RuntimeError):
            return str(value)
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    return value


def _gib(n_bytes: float) -> float:
    return round(n_bytes / 1024**3, 3)


def _enum_value(value: Any) -> Any:
    return getattr(value, "value", value)


class OTAMetricsCallback(TrainerCallback):
    """Append training curves to ``<run_dir>/train_log.jsonl`` for the console."""

    def __init__(self, run_dir: str | os.PathLike[str], filename: str = "train_log.jsonl") -> None:
        self.path = Path(run_dir) / filename
        self._last_time: float | None = None
        self._last_step: int | None = None
        self._summary: dict[str, Any] = {}
        self.end_fields: dict[str, Any] = {}  # extra facts for the end record

    # ------------------------------------------------------------------ helpers
    def _write(self, kind: str, **fields: Any) -> None:
        record: dict[str, Any] = {
            "type": kind,
            "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        for key, value in fields.items():
            value = _plain(value)
            if value is not None and isinstance(value, _SCALARS):
                record[key] = value
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")

    @staticmethod
    def _param_counts(model: Any) -> dict[str, Any]:
        try:
            if hasattr(model, "get_nb_trainable_parameters"):
                # PEFT / Unsloth models: counts 4-bit (QLoRA) weights correctly.
                trainable, total = model.get_nb_trainable_parameters()
            else:
                trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
                total = sum(p.numel() for p in model.parameters())
        except Exception:  # noqa: BLE001 - logging must never stop training
            return {}
        return {
            "trainable_params": int(trainable),
            "total_params": int(total),
            "trainable_pct": round(100.0 * trainable / total, 4) if total else None,
        }

    @staticmethod
    def _gpu_info() -> dict[str, Any]:
        try:
            import torch

            if torch.cuda.is_available():
                props = torch.cuda.get_device_properties(0)
                return {
                    "gpu_name": props.name,
                    "gpu_total_mem_gb": _gib(props.total_memory),
                    "bf16_supported": bool(torch.cuda.is_bf16_supported()),
                }
        except Exception:  # noqa: BLE001
            pass
        return {"gpu_name": "cpu"}

    @staticmethod
    def _gpu_mem_now() -> dict[str, Any]:
        try:
            import torch

            if torch.cuda.is_available():
                return {"gpu_mem_gb": _gib(torch.cuda.memory_reserved())}
        except Exception:  # noqa: BLE001
            pass
        return {}

    # ------------------------------------------------------------------ events
    def on_train_begin(self, args, state, control, model=None, **kwargs):  # noqa: ANN001
        if not state.is_world_process_zero:
            return
        per_device = getattr(args, "per_device_train_batch_size", None)
        grad_accum = getattr(args, "gradient_accumulation_steps", None)
        world_size = getattr(args, "world_size", 1) or 1
        meta: dict[str, Any] = {
            "schema": SCHEMA,
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
            # > 0 when the run resumed from a checkpoint (e.g. after preemption).
            "resumed_from_step": state.global_step or None,
            "max_steps": state.max_steps or None,
            "num_train_epochs": getattr(state, "num_train_epochs", None) or getattr(args, "num_train_epochs", None),
            "logging_steps": getattr(args, "logging_steps", None),
            "eval_steps": getattr(args, "eval_steps", None),
            "eval_strategy": _enum_value(getattr(args, "eval_strategy", None)),
            "learning_rate": getattr(args, "learning_rate", None),
            "lr_scheduler": _enum_value(getattr(args, "lr_scheduler_type", None)),
            "warmup_ratio": getattr(args, "warmup_ratio", None),
            "warmup_steps": getattr(args, "warmup_steps", None),
            "per_device_batch": per_device,
            "grad_accum": grad_accum,
            "world_size": world_size,
            "effective_batch": per_device * grad_accum * world_size if per_device and grad_accum else None,
            "max_grad_norm": getattr(args, "max_grad_norm", None),
            "weight_decay": getattr(args, "weight_decay", None),
            "bf16": getattr(args, "bf16", None),
            "fp16": getattr(args, "fp16", None),
            "seed": getattr(args, "seed", None),
        }
        # Transformers 5.x removed `warmup_ratio`: a float in [0, 1) passed as
        # `warmup_steps` is the ratio of total steps (e.g. 0.03 = the slides' 3%).
        steps = meta["warmup_steps"]
        if meta["warmup_ratio"] is None and isinstance(steps, float) and 0 < steps < 1:
            meta["warmup_ratio"] = steps
        if model is not None:
            meta.update(self._param_counts(model))
            config = getattr(model, "config", None)
            meta["base_model"] = getattr(config, "_name_or_path", None)
        meta.update(self._gpu_info())
        self._write("meta", **meta)
        self._last_time, self._last_step = time.time(), state.global_step
        print(f"OTA_TRAIN_LOG={self.path.resolve()}", flush=True)

    def on_log(self, args, state, control, logs=None, **kwargs):  # noqa: ANN001
        if not state.is_world_process_zero or not logs:
            return
        fields = {k: v for k, v in logs.items() if k not in ("total_flos", "step")}
        fields.setdefault("epoch", state.epoch)
        now = time.time()

        if "train_runtime" in fields:
            # Trainer's one-off summary at the end; written with the "end" record.
            self._summary = fields
            return
        if any(key.startswith("eval_") for key in fields):
            self._write("eval", step=state.global_step, **fields)
            # Restart the step timer so evaluation time doesn't inflate sec_per_step.
            self._last_time, self._last_step = now, state.global_step
            return

        fields.update(self._gpu_mem_now())
        if (
            self._last_time is not None
            and self._last_step is not None
            and state.global_step > self._last_step
        ):
            fields["sec_per_step"] = round((now - self._last_time) / (state.global_step - self._last_step), 4)
        self._last_time, self._last_step = now, state.global_step
        self._write("train", step=state.global_step, **fields)

    def on_train_end(self, args, state, control, **kwargs):  # noqa: ANN001
        if not state.is_world_process_zero:
            return
        end: dict[str, Any] = dict(self._summary)
        end.setdefault("epoch", state.epoch)
        end["best_metric"] = state.best_metric
        end["best_checkpoint"] = state.best_model_checkpoint
        end.update(self.end_fields)
        try:
            import torch

            if torch.cuda.is_available():
                end["peak_gpu_mem_gb"] = _gib(torch.cuda.max_memory_reserved())
        except Exception:  # noqa: BLE001
            pass
        self._write("end", step=state.global_step, **end)
