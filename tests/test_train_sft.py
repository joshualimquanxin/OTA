"""The SFT training job: its config checks, and a whole run on CPU with a tiny model,
including a pretend pause and the resume that follows."""
import contextlib
import io
import json
import re
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest
from transformers import AutoTokenizer

from conftest import REPO, SMOKE_DATA
from ota import runs
from ota.training import train_sft

# --- config checks -------------------------------------------------------------------------------------

MINIMAL = """\
base_model: Qwen/Qwen3-1.7B
data: {train: data/sft/train.jsonl, val: data/sft/val.jsonl}
"""


def write_config(tmp_path, text, name="cfg.yaml"):
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return path


def test_minimal_config_gets_the_r16_defaults(tmp_path):
    values = train_sft.load_config(write_config(tmp_path, MINIMAL, "train_lora_r8.yaml")).values
    assert values["experiment"] == "train-lora-r8"
    assert values["variant"] == "LoRA r=16"
    assert values["lora"] == {"r": 16, "alpha": 16, "dropout": 0.0, "target_modules": "all-linear"}
    assert values["train"]["warmup_ratio"] == 0.03
    assert values["eval_every_steps"] == 50
    assert values["pretend_pause_at_step"] is None


@pytest.mark.parametrize("extra, problem", [
    ("trian: {lr: 1.0e-4}\n", "unknown setting 'trian'"),
    ("train: {lrr: 1.0e-4}\n", "unknown setting 'train.lrr'"),
    ("method: qlora\n", "QLoRA"),
    ("sft: {packing: true}\n", "packing"),
    ("train: {lr: 2e-4}\n", "train.lr must be a number"),
    ("train: {epochs: 0}\n", "train.epochs must be more than 0"),
    ("train: {lr: 0}\n", "train.lr must be more than 0"),
    ("train: {precision: fp8}\n", "train.precision"),
    ("experiment: Smoke_Test\n", "experiment"),
    ("eval_every_steps: 5\npretend_pause_at_step: 7\n", "pretend_pause_at_step"),
    ("fixed_prompts: How do I treat a blister?\n", "fixed_prompts"),
])
def test_bad_setting_is_explained(tmp_path, extra, problem):
    with pytest.raises(train_sft.ConfigError, match=re.escape(problem)):
        train_sft.load_config(write_config(tmp_path, MINIMAL + extra))


def test_base_model_and_data_are_required(tmp_path):
    with pytest.raises(train_sft.ConfigError, match="base_model"):
        train_sft.load_config(write_config(tmp_path, "data: {train: a.jsonl, val: b.jsonl}\n"))
    with pytest.raises(train_sft.ConfigError, match="data.val"):
        train_sft.load_config(write_config(tmp_path, "base_model: m\ndata: {train: a.jsonl}\n"))


BASE_CONFIGS = {  # the base-model comparison (project log row 81): one recipe, four bases
    "train_lora_r16.yaml": "Qwen/Qwen3-1.7B",
    "train_lora_r16_qwen35_2b.yaml": "Qwen/Qwen3.5-2B",
    "train_lora_r16_lfm3_1p7b.yaml": "LiquidAI/LFM3-1.7B",
    "train_lora_r16_granite4_1b.yaml": "ibm-granite/granite-4.0-1b",
    "train_lora_r16_qwen35_0p8b.yaml": "Qwen/Qwen3.5-0.8B",  # the small end of the size axis, queued after the four
}


@pytest.mark.parametrize("name, experiment", [("sft_smoke.yaml", "smoke")] + [(name, "e1-sft") for name in BASE_CONFIGS])
def test_repo_configs_load(name, experiment):
    assert train_sft.load_config(REPO / "configs" / name).values["experiment"] == experiment


def test_the_base_comparison_configs_differ_only_in_the_base_model_and_its_name():
    """Four bases, one recipe (project log rows 81 and 82): anything else that differed would confound the
    comparison. Three epochs on Joshua's decision of 30 Oct."""
    loaded = {name: train_sft.load_config(REPO / "configs" / name).values for name in BASE_CONFIGS}
    assert {name: values["base_model"] for name, values in loaded.items()} == BASE_CONFIGS
    recipes = [{key: value for key, value in values.items() if key not in ("base_model", "variant")} for values in loaded.values()]
    assert all(recipe == recipes[0] for recipe in recipes)
    assert recipes[0]["train"]["epochs"] == 3 and len({values["variant"] for values in loaded.values()}) == len(BASE_CONFIGS)


def test_env_txt_names_the_base_model_commit(tmp_path, monkeypatch, cache_model):
    """Transformers 5 doesn't keep the commit on a loaded model, so it comes from the cache."""
    commit = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
    cache_model("Qwen/Qwen3-1.7B", commit)
    monkeypatch.chdir(REPO)  # the smoke config names its data files from the repo folder
    config = train_sft.load_config("configs/sft_smoke.yaml")
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    train_sft._record_start(run_dir, config, runs.RunChoice(run_dir), "bf16")
    assert f"base_model_revision: {commit}\n" in (run_dir / "env.txt").read_text(encoding="utf-8")


class FakeCuda:
    """torch.cuda's answers for a card of a given generation: Ampere (8) and newer have
    BF16; older cards only emulate it, which torch reports unless asked not to."""

    def __init__(self, major):
        self.major = major

    def is_available(self):
        return True

    def is_bf16_supported(self, including_emulation=True):
        return self.major >= 8 or including_emulation


@pytest.mark.parametrize("major, expected", [(8, "bf16"), (12, "bf16"), (7, "fp16")])
def test_auto_precision_uses_bf16_only_on_gpus_that_have_it(major, expected):
    import torch

    fake = SimpleNamespace(cuda=FakeCuda(major), bfloat16=torch.bfloat16, float16=torch.float16, float32=torch.float32)
    assert train_sft._precision("auto", fake)[0] == expected


def write_train_log(run_dir, gpus):
    """A two-start train_log.jsonl: 10 s on the first GPU, then a resume that the end record says took 5 s."""
    records = [
        {"type": "meta", "time": "2026-10-25T10:00:00+00:00", "gpu_name": gpus[0]},
        {"type": "train", "time": "2026-10-25T10:00:10+00:00", "step": 1, "loss": 2.0, "sec_per_step": 1.0},
        {"type": "meta", "time": "2026-10-25T11:00:00+00:00", "gpu_name": gpus[1], "resumed_from_step": 1},
        {"type": "train", "time": "2026-10-25T11:00:04+00:00", "step": 2, "loss": 1.5, "sec_per_step": 0.5},
        {"type": "end", "time": "2026-10-25T11:00:05+00:00", "step": 2, "train_runtime": 5.0},
    ]
    (run_dir / "train_log.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")


def finished_trainer():
    state = SimpleNamespace(global_step=2, best_metric=1.25, best_model_checkpoint="x/checkpoints/checkpoint-2",
                            log_history=[{"step": 1, "loss": 2.0}, {"step": 2, "loss": 1.5}, {"step": 2, "eval_loss": 1.25}])
    return SimpleNamespace(state=state, model=SimpleNamespace(get_nb_trainable_parameters=lambda: (5, 1000)))


def test_metrics_of_a_run_that_stayed_on_one_gpu(tmp_path):
    write_train_log(tmp_path, ["NVIDIA GeForce RTX 3090", "NVIDIA GeForce RTX 3090"])
    values = train_sft.load_config(write_config(tmp_path, MINIMAL)).values
    metrics = train_sft._metrics(finished_trainer(), tmp_path, values, {"gpu_name": "NVIDIA GeForce RTX 3090"},
                                 Path("models/adapters/x"), (10, 2))
    assert metrics["gpu_name"] == "NVIDIA GeForce RTX 3090"
    assert metrics["resumed_at_steps"] == [1]
    numbers = {key: item["value"] for key, item in metrics["metrics"].items()}
    assert numbers["val_loss"] == 1.25 and numbers["train_loss"] == 1.5 and numbers["trainable_pct"] == 0.5
    assert numbers["step_time_s"] == 0.75  # the median of 1.0 and 0.5
    assert numbers["train_runtime_s"] == 15.0  # 10 s before the pause, then the 5 s the end record gives


def test_speed_and_memory_are_left_out_when_a_run_moved_between_gpus(tmp_path):
    """Step time and memory are only comparable on one GPU type (doc 04 §9)."""
    write_train_log(tmp_path, ["NVIDIA GeForce RTX 3090", "NVIDIA A40"])
    values = train_sft.load_config(write_config(tmp_path, MINIMAL)).values
    metrics = train_sft._metrics(finished_trainer(), tmp_path, values, {"gpu_name": "NVIDIA A40"},
                                 Path("models/adapters/x"), (10, 2))
    assert metrics["gpu_name"] == "NVIDIA GeForce RTX 3090 + NVIDIA A40"
    assert "step_time_s" not in metrics["metrics"] and "peak_gpu_mem_gb" not in metrics["metrics"]
    assert metrics["metrics"]["val_loss"]["value"] == 1.25


def test_missing_data_file_stops_before_loading_the_model(tmp_path, capsys):
    path = write_config(tmp_path, MINIMAL.replace("data/sft/train.jsonl", (tmp_path / "nope.jsonl").as_posix()))
    assert train_sft.main(["--config", str(path)]) == 2
    assert "nope.jsonl" in capsys.readouterr().err


# --- answering the fixed prompts ----------------------------------------------------------------------


class ScriptedModel:
    """Stands in for a model: generate() adds set replies after each prompt and pads the
    batch, the way Hugging Face's generate() returns finished replies."""

    device = "cpu"

    def __init__(self, tokenizer, replies):
        self.tokenizer, self.replies, self.training, self.prompts = tokenizer, replies, True, []

    def eval(self):
        self.training = False

    def train(self, mode=True):
        self.training = mode

    def generate(self, input_ids, attention_mask, generation_config):
        import torch

        pad = self.tokenizer.pad_token_id
        self.prompts = [self.tokenizer.decode([t for t in row.tolist() if t != pad]) for row in input_ids]
        ends = [self.tokenizer(r, add_special_tokens=False)["input_ids"] + [self.tokenizer.eos_token_id]
                for r in self.replies]
        rows = [row.tolist() + end for row, end in zip(input_ids, ends)]
        width = max(len(row) for row in rows)
        return torch.tensor([row + [pad] * (width - len(row)) for row in rows])


def test_fixed_prompts_are_answered_with_thinking_off_up_to_the_end_of_turn(tiny_tokenizer):
    record = json.loads((SMOKE_DATA / "sft_train.jsonl").read_text(encoding="utf-8").splitlines()[0])
    model = ScriptedModel(tiny_tokenizer, ["Rest it.", '{"triage": "ROUTINE", "steps": ["Rest."]}'])
    answers = train_sft.generate_answers(model, tiny_tokenizer, ["Sore knee?", "My ankle hurts after a long fall."], record)
    assert answers == ["Rest it.", '{"triage": "ROUTINE", "steps": ["Rest."]}']
    for prompt, question in zip(model.prompts, ["Sore knee?", "My ankle hurts after a long fall."]):
        assert prompt.startswith("<|im_start|>system\n" + record["messages"][0]["content"])
        assert prompt.endswith(f"<|im_start|>user\n{question}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
    assert model.training is True and tiny_tokenizer.padding_side == "right"


# --- a whole run on CPU -------------------------------------------------------------------------------

TINY = """\
# A tiny run for the tests.
experiment: tiny
seed: 42
base_model: {model}
lora: {{r: 4, alpha: 8, dropout: 0.0, target_modules: all-linear}}
sft: {{max_seq_length: 4096, completion_only_loss: true, packing: false}}
train: {{lr: 5.0e-3, scheduler: cosine, warmup_ratio: 0.1, epochs: 2,
        per_device_batch: 2, grad_accum: 1, max_grad_norm: 1.0, weight_decay: 0.0,
        precision: auto, gradient_checkpointing: false}}
data: {{train: train.jsonl, val: val.jsonl}}
log_every_steps: 1
eval_every_steps: 2
fixed_prompts: ["How do I treat a blister?"]
"""
TRAIN_IDS = {"smoke-001", "smoke-004", "smoke-014", "smoke-017"}  # 9 examples: 5 steps an epoch at batch 2, so the pause at step 6 is inside the second epoch
VAL_IDS = {"smoke-021", "smoke-024"}


def subset(source, ids, target):
    lines = [line for line in source.read_text(encoding="utf-8").splitlines() if json.loads(line)["id"] in ids]
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_main(config_path):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        code = train_sft.main(["--config", str(config_path), "--resume", "auto"])
    return code, out.getvalue()


def read_log(run_dir):
    return [json.loads(line) for line in (run_dir / "train_log.jsonl").read_text(encoding="utf-8").splitlines()]


def by_step(records, kind, key):
    """The last value of `key` per step, as the console reads the log (a resumed job repeats steps)."""
    return {r["step"]: r[key] for r in records if r["type"] == kind and key in r}


@pytest.fixture(scope="module")
def tiny_runs(tmp_path_factory, tiny_model_dir):
    work = tmp_path_factory.mktemp("work")
    subset(SMOKE_DATA / "sft_train.jsonl", TRAIN_IDS, work / "train.jsonl")
    subset(SMOKE_DATA / "sft_val.jsonl", VAL_IDS, work / "val.jsonl")
    tiny = TINY.format(model=Path(tiny_model_dir).as_posix())
    paused = write_config(work, tiny + "pretend_pause_at_step: 6\n", "paused.yaml")
    straight = write_config(work, tiny.replace("experiment: tiny", "experiment: tiny-straight"), "straight.yaml")

    result = SimpleNamespace(work=work, paused_config=paused)
    with contextlib.chdir(work):
        result.first = run_main(paused)
        [result.run_dir] = (work / "results" / "runs").iterdir()
        result.after_first = {
            "log": read_log(result.run_dir),
            "fixed": (result.run_dir / "fixed_prompts.jsonl").read_text(encoding="utf-8"),
            "checkpoints": sorted(p.name for p in (result.run_dir / "checkpoints").glob("checkpoint-*")),
            "metrics": (result.run_dir / "metrics.json").exists(),
        }
        result.second = run_main(paused)
        result.straight = run_main(straight)
    result.runs = sorted(p.name for p in (work / "results" / "runs").iterdir())
    result.straight_dir = next(work / "results" / "runs" / n for n in result.runs if "_tiny-straight_" in n)
    return result


def test_pretend_pause_stops_after_its_checkpoint_and_leaves_the_run_unfinished(tiny_runs):
    code, out = tiny_runs.first
    assert code == 0
    assert re.fullmatch(r"\d{8}_tiny_[0-9a-f]{6}", tiny_runs.run_dir.name)
    assert f"Run folder: results/runs/{tiny_runs.run_dir.name} (new run)" in out
    assert "Pretend pause" in out and "checkpoint-6" in out
    assert f"OTA_TRAIN_LOG={(tiny_runs.run_dir / 'train_log.jsonl').resolve()}" in out
    first = tiny_runs.after_first
    assert "checkpoint-6" in first["checkpoints"]
    assert first["metrics"] is False
    assert sorted(by_step(first["log"], "train", "loss")) == [1, 2, 3, 4, 5, 6]
    assert not [r for r in first["log"] if r["type"] == "end"]
    [fixed] = [json.loads(line) for line in first["fixed"].splitlines()]
    assert fixed["prompt"] == "How do I treat a blister?"
    assert isinstance(fixed["before"], str) and fixed["after"] == ""  # a random model's words can't be predicted


def test_run_again_continues_from_the_checkpoint_and_finishes(tiny_runs):
    code, out = tiny_runs.second
    assert code == 0
    assert "Resuming from checkpoint-6" in out
    assert f"Run folder: results/runs/{tiny_runs.run_dir.name} (continuing)" in out
    log = read_log(tiny_runs.run_dir)
    metas = [r for r in log if r["type"] == "meta"]
    assert [m.get("resumed_from_step") for m in metas] == [None, 6]
    assert sorted(by_step(log, "train", "loss")) == list(range(1, 11))
    assert [r["step"] for r in log if r["type"] == "end"] == [10]


def test_finished_run_has_every_file_the_console_reads(tiny_runs):
    run_dir = tiny_runs.run_dir
    assert (run_dir / "config.yaml").read_text(encoding="utf-8") == tiny_runs.paused_config.read_text(encoding="utf-8")
    env = (run_dir / "env.txt").read_text(encoding="utf-8")
    for key in ("python:", "torch:", "transformers:", "peft:", "trl:", "gpu_name:", "git_commit:",
                "base_model:", "train_data_sha256:", "val_data_sha256:"):
        assert key in env, key
    assert re.search(r"^resume_1: from checkpoint-6 ", env, re.MULTILINE)

    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    assert (metrics["kind"], metrics["run_id"], metrics["resumed_at_steps"]) == ("training", run_dir.name, [6])
    for key in ("val_loss", "train_loss", "step_time_s", "train_runtime_s", "trainable_pct"):
        assert isinstance(metrics["metrics"][key]["value"], float), key
    assert metrics["n_train_examples"] == 9 and metrics["n_val_examples"] == 4

    adapter = tiny_runs.work / "models" / "adapters" / run_dir.name
    assert metrics["adapter_dir"] == f"models/adapters/{run_dir.name}"
    assert json.loads((adapter / "adapter_config.json").read_text(encoding="utf-8"))["r"] == 4
    assert (adapter / "adapter_model.safetensors").stat().st_size > 0

    first_fixed = json.loads(tiny_runs.after_first["fixed"])
    [fixed] = [json.loads(line) for line in (run_dir / "fixed_prompts.jsonl").read_text(encoding="utf-8").splitlines()]
    assert fixed["before"] == first_fixed["before"]  # answered once, when the run started
    assert isinstance(fixed["after"], str)


def test_resumed_run_matches_a_run_that_never_stopped(tiny_runs):
    code, out = tiny_runs.straight
    assert code == 0 and "Pretend pause" not in out
    assert len(tiny_runs.runs) == 2
    resumed, straight = read_log(tiny_runs.run_dir), read_log(tiny_runs.straight_dir)
    for kind, key in (("train", "loss"), ("eval", "eval_loss")):
        a, b = by_step(resumed, kind, key), by_step(straight, kind, key)
        assert sorted(a) == sorted(b)
        for step in a:
            assert a[step] == pytest.approx(b[step], rel=1e-5, abs=1e-6), (kind, step)


# --- bases other than Qwen3 (project log rows 83 and 84) ----------------------------------------------


def tiny_run(work, model_dir):
    subset(SMOKE_DATA / "sft_train.jsonl", TRAIN_IDS, work / "train.jsonl")
    subset(SMOKE_DATA / "sft_val.jsonl", VAL_IDS, work / "val.jsonl")
    config = write_config(work, TINY.format(model=Path(model_dir).as_posix()))
    with contextlib.chdir(work):
        return run_main(config)


def test_a_template_with_no_thinking_mode_trains_and_says_so(tmp_path, tiny_model_dir):
    """Job 344707 (Granite-4.0-1B) stopped here: its template never mentions thinking, so nothing can be turned off."""
    folder = tmp_path / "no-thinking"
    shutil.copytree(tiny_model_dir, folder)
    tokenizer = AutoTokenizer.from_pretrained(folder)
    tokenizer.chat_template = ("{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}"
                               "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}")
    tokenizer.save_pretrained(folder)
    code, out = tiny_run(tmp_path, folder)
    assert code == 0 and "no thinking mode" in out


def test_a_model_with_no_experts_trains_though_its_config_names_their_loss(tmp_path, tiny_granite_dir):
    """Job 345172 (Granite-4.0-1B) stopped at the first validation: its config keeps the family's
    router_aux_loss_coef, so TRL turned on a loss for experts the model doesn't have, and crashed."""
    code, out = tiny_run(tmp_path, tiny_granite_dir)
    [run_dir] = (tmp_path / "results" / "runs").iterdir()
    assert code == 0 and "Model: " in out and (run_dir / "metrics.json").exists()


def test_a_template_with_a_thinking_switch_says_nothing_about_it(tiny_runs):
    assert "no thinking mode" not in tiny_runs.first[1]


def test_a_reviewed_model_that_ships_code_trains(tmp_path, custom_code_model_dir, monkeypatch):
    """Job 344708 (LFM3-1.7B) would have stopped at the model load, once past the thinking check."""
    monkeypatch.setitem(runs.REVIEWED_CODE, Path(custom_code_model_dir).as_posix(), "main")
    code, out = tiny_run(tmp_path, custom_code_model_dir)
    assert code == 0 and "Model: " in out


def test_a_model_that_ships_code_and_was_never_reviewed_stops_at_the_load(tmp_path, custom_code_model_dir):
    with pytest.raises(ValueError, match="trust_remote_code"):
        tiny_run(tmp_path, custom_code_model_dir)


# --- stopping when it overfits, and answers from a saved checkpoint ---------------------------------------


def fake_state(evals, step=None):
    history = [{"step": s, "eval_loss": v} for s, v in evals]
    return SimpleNamespace(log_history=history, global_step=step if step is not None else evals[-1][0],
                           is_world_process_zero=True)


def evaluate(stopper, evals):
    control = SimpleNamespace(should_training_stop=False)
    stopper.on_evaluate(None, fake_state(evals), control, metrics={})
    return control.should_training_stop


@pytest.mark.parametrize("extra, problem", [
    ("stop_on_overfit: {enabled: yes please}\n", "stop_on_overfit.enabled"),
    ("stop_on_overfit: {enabled: true, checkpoints: 0}\n", "stop_on_overfit.checkpoints"),
    ("stop_on_overfit: {enabled: true, patience: 3}\n", "unknown setting 'stop_on_overfit.patience'"),
])
def test_bad_stop_on_overfit_is_explained(tmp_path, extra, problem):
    with pytest.raises(train_sft.ConfigError, match=re.escape(problem)):
        train_sft.load_config(write_config(tmp_path, MINIMAL + extra))


def test_stop_on_overfit_is_off_unless_asked(tmp_path):
    assert train_sft.load_config(write_config(tmp_path, MINIMAL)).values["stop_on_overfit"]["enabled"] is False


def test_it_stops_after_that_many_checkpoints_with_no_new_best():
    stopper = train_sft.StopWhenOverfitting(checkpoints=2)
    assert not evaluate(stopper, [(25, 1.0), (50, 0.8)])
    assert not evaluate(stopper, [(25, 1.0), (50, 0.8), (75, 0.9)])
    assert evaluate(stopper, [(25, 1.0), (50, 0.8), (75, 0.9), (100, 0.85)])
    assert (stopper.stopped_at, stopper.best_step) == (100, 50)


def test_a_new_best_starts_the_count_again():
    stopper = train_sft.StopWhenOverfitting(checkpoints=2)
    assert not evaluate(stopper, [(25, 1.0), (50, 0.8), (75, 0.9), (100, 0.7), (125, 0.75)])


def test_the_count_survives_a_resume_because_it_reads_the_saved_history():
    stopper = train_sft.StopWhenOverfitting(checkpoints=3)  # a new object, as after a requeue
    assert evaluate(stopper, [(25, 0.5), (50, 0.6), (75, 0.7), (100, 0.8)])


def test_changing_the_toggle_keeps_the_same_run_folder():
    plain, toggled = {"seed": 1}, {"seed": 1, "stop_on_overfit": {"enabled": True, "checkpoints": 3}}
    assert train_sft.hashed_settings(toggled) == train_sft.hashed_settings(plain)


@pytest.fixture(scope="module")
def stopped_run(tmp_path_factory, tiny_model_dir):
    """A whole run told that it has overfitted at step 4: everything after that point is
    what a real stop does."""
    work = tmp_path_factory.mktemp("stopped")
    subset(SMOKE_DATA / "sft_train.jsonl", TRAIN_IDS, work / "train.jsonl")
    subset(SMOKE_DATA / "sft_val.jsonl", VAL_IDS, work / "val.jsonl")
    tiny = TINY.format(model=Path(tiny_model_dir).as_posix())
    config = write_config(work, tiny + "stop_on_overfit: {enabled: true, checkpoints: 1}\n", "stopping.yaml")
    original = train_sft.StopWhenOverfitting._since_best
    train_sft.StopWhenOverfitting._since_best = lambda self, evals: 1 if evals and evals[-1]["step"] >= 4 else 0
    try:
        with contextlib.chdir(work):
            code, out = run_main(config)
    finally:
        train_sft.StopWhenOverfitting._since_best = original
    [run_dir] = (work / "results" / "runs").iterdir()
    return SimpleNamespace(work=work, code=code, out=out, run_dir=run_dir)


def test_a_stopped_run_ends_cleanly_with_everything_a_finished_run_has(stopped_run):
    assert stopped_run.code == 0
    assert "OTA_STOPPED_OVERFITTING checkpoints=1" in stopped_run.out
    log = read_log(stopped_run.run_dir)
    [end] = [r for r in log if r["type"] == "end"]
    assert end["step"] == 4 and end["stopped_overfitting"] is True and end["stopped_after_checkpoints"] == 1
    metrics = json.loads((stopped_run.run_dir / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["stopped_overfitting"]["at_step"] == 4
    assert (stopped_run.work / metrics["adapter_dir"] / "adapter_model.safetensors").exists()
    [fixed] = [json.loads(line) for line in (stopped_run.run_dir / "fixed_prompts.jsonl").read_text(encoding="utf-8").splitlines()]
    assert isinstance(fixed["after"], str)


def test_a_paused_runs_checkpoint_can_answer_the_fixed_prompts(tiny_runs):
    from ota.training import fixed_answers

    with contextlib.chdir(tiny_runs.work):
        path = fixed_answers.answer(Path("results/runs") / tiny_runs.run_dir.name, "checkpoint-6")
    assert path == Path("results/runs") / tiny_runs.run_dir.name / "fixed_answers" / "checkpoint-6.jsonl"
    [row] = [json.loads(line) for line in (tiny_runs.work / path).read_text(encoding="utf-8").splitlines()]
    assert row["prompt"] == "How do I treat a blister?"
    assert isinstance(row["after"], str)
    assert row["before"] == json.loads(tiny_runs.after_first["fixed"])["before"]


def test_a_missing_checkpoint_is_explained(tmp_path):
    from ota.training import fixed_answers

    assert fixed_answers.main(["--run", str(tmp_path), "--checkpoint", "checkpoint-9"]) == 2


def test_a_checkpoint_name_cant_leave_the_run_folder(tmp_path):
    from ota.training import fixed_answers

    assert fixed_answers.main(["--run", str(tmp_path), "--checkpoint", "../../x"]) == 2
