"""The GGUF export, with stand-ins for llama.cpp's two tools and a two-layer model, so that it needs neither
llama.cpp nor real weights. The merge runs for real: PEFT, on that model, with an adapter made here."""
import hashlib
import json
import os
import subprocess
import sys
import types
from pathlib import Path

import huggingface_hub.constants
import pytest
import torch
from safetensors.torch import load_file, save_file

from ota import runs
from ota.training import export_gguf
from ota.training.export_gguf import ExportError

REPO = Path(__file__).resolve().parents[1]
QWEN3, GRANITE, QWEN35 = "Qwen/Qwen3-1.7B", "ibm-granite/granite-4.0-1b", "Qwen/Qwen3.5-2B"
COMMIT, OTHER = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e", "b" * 40
RUN = "20261101_e1-sft_ea67f0"
SHARDS = ("model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors")
Q_PROJ = "model.layers.0.self_attn.q_proj.weight"


def training_output(root: Path, model: str = QWEN3, commit: str = COMMIT, revision: str | None = None) -> Path:
    """What a training run leaves behind: the adapter in models/adapters/<run>, env.txt in results/runs/<run>."""
    adapter = root / "models" / "adapters" / RUN
    adapter.mkdir(parents=True)
    config = {"base_model_name_or_path": model, "revision": revision}
    (adapter / "adapter_config.json").write_text(json.dumps(config), encoding="utf-8")
    run_dir = root / "results" / "runs" / RUN
    run_dir.mkdir(parents=True)
    runs.write_env(run_dir, {"run_id": RUN, "base_model": model, "base_model_revision": commit})
    return adapter


def add_weights(repo: str, commit: str, *names: str) -> None:
    """Weight files in a commit's snapshot, as a download leaves them."""
    folder = snapshot(repo, commit)
    for name in names:
        (folder / name).write_bytes(b"weights")


def add_index(repo: str, commit: str, *shards: str) -> None:
    """The file that lists a commit's shards, which is how Qwen3-1.7B's weights come."""
    weight_map = {f"layer.{number}": shard for number, shard in enumerate(shards)}
    index = snapshot(repo, commit) / "model.safetensors.index.json"
    index.write_text(json.dumps({"weight_map": weight_map}), encoding="utf-8")


def snapshot(repo: str, commit: str) -> Path:
    folder = Path(huggingface_hub.constants.HF_HUB_CACHE) / f"models--{repo.replace('/', '--')}" / "snapshots" / commit
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def llama_folder(root: Path, *where: str) -> Path:
    """A folder shaped like llama.cpp: the converter at the top, llama-quantize in ``where``, nothing that runs."""
    folder = root / "llama"
    tool = folder.joinpath(*where, "llama-quantize.exe" if os.name == "nt" else "llama-quantize")
    tool.parent.mkdir(parents=True, exist_ok=True)
    tool.write_bytes(b"")
    tool.chmod(0o755)
    (folder / "convert_hf_to_gguf.py").write_text("", encoding="utf-8")
    return folder


class FakeTools:
    """Stands in for the converter and llama-quantize: keeps each command and writes the file it names."""

    def __init__(self, fail: str | None = None):
        self.calls: list[list[str]] = []
        self.fail = fail  # "convert" or "quantize": that step exits with an error, leaving half a file

    def __call__(self, argv: list) -> None:
        argv = [str(part) for part in argv]
        self.calls.append(argv)
        step, output = ("convert", argv[argv.index("--outfile") + 1]) if "--outfile" in argv else ("quantize", argv[2])
        Path(output).write_bytes(b"GGUF " + step.encode("ascii"))
        if step == self.fail:
            raise subprocess.CalledProcessError(1, argv)


class FakeMerge:
    def __init__(self):
        self.calls: list[tuple] = []

    def __call__(self, model: str, commit: str, adapter: Path, into: Path) -> None:
        self.calls.append((model, commit, adapter, into))
        into.mkdir(parents=True)
        (into / "model.safetensors").write_bytes(b"merged")


@pytest.fixture
def ready(tmp_path, cache_model, monkeypatch):
    """Everything an export needs, with the tools faked: returns (adapter, models folder)."""
    cache_model(QWEN3, COMMIT)
    add_weights(QWEN3, COMMIT, "model.safetensors")
    monkeypatch.setenv("LLAMA_CPP_DIR", str(llama_folder(tmp_path, "bin")))
    monkeypatch.setitem(sys.modules, "sentencepiece", types.ModuleType("sentencepiece"))
    return training_output(tmp_path / "backup"), tmp_path / "repo" / "models"


# --- what the adapter was trained on ------------------------------------------------------------------
@pytest.mark.parametrize("model, commit", [(QWEN3, COMMIT), (GRANITE, "6a7381ba1f54d684ff508d991aeb7dc580157103"),
                                           (QWEN35, "15852e8c16360a2fea060d615a32b45270f8a8fc")])
def test_the_base_comes_from_the_adapter_and_its_commit_from_the_training_run(tmp_path, model, commit):
    assert export_gguf.training_base(training_output(tmp_path, model, commit)) == (model, commit)


def test_a_relative_adapter_path_finds_its_run_as_on_the_cluster(tmp_path, monkeypatch):
    training_output(tmp_path)
    monkeypatch.chdir(tmp_path)
    assert export_gguf.training_base(Path("models/adapters") / RUN) == (QWEN3, COMMIT)


def test_a_folder_with_no_adapter_is_refused(tmp_path):
    with pytest.raises(ExportError, match="adapter_config.json"):
        export_gguf.training_base(tmp_path / "nothing")


def test_an_adapter_with_no_training_run_is_refused_naming_where_it_looked(tmp_path):
    adapter = training_output(tmp_path)
    (tmp_path / "results" / "runs" / RUN / "env.txt").unlink()
    with pytest.raises(ExportError, match=r"env\.txt"):
        export_gguf.training_base(adapter)


@pytest.mark.parametrize("commit", ["unknown", "main", "70d244c"])
def test_a_run_that_did_not_record_a_full_commit_is_refused(tmp_path, commit):
    with pytest.raises(ExportError, match="commit"):
        export_gguf.training_base(training_output(tmp_path, commit=commit))


def test_a_run_that_trained_another_base_is_refused(tmp_path):
    adapter = training_output(tmp_path)
    runs.write_env(tmp_path / "results" / "runs" / RUN, {"base_model": GRANITE, "base_model_revision": COMMIT})
    with pytest.raises(ExportError, match="granite"):
        export_gguf.training_base(adapter)


def test_an_adapter_pinned_to_another_commit_than_the_run_is_refused(tmp_path):
    with pytest.raises(ExportError, match=OTHER):
        export_gguf.training_base(training_output(tmp_path, revision=OTHER))


def test_an_adapter_pinned_to_the_run_s_commit_is_fine(tmp_path):
    assert export_gguf.training_base(training_output(tmp_path, revision=COMMIT)) == (QWEN3, COMMIT)


# --- the weights it would use ------------------------------------------------------------------------
def test_a_single_weights_file_at_the_training_commit_passes(cache_model):
    cache_model(QWEN3, COMMIT)
    add_weights(QWEN3, COMMIT, "model.safetensors")
    export_gguf.check_weights(QWEN3, COMMIT)


def test_shards_at_the_training_commit_pass(cache_model):
    cache_model(QWEN3, COMMIT)
    add_index(QWEN3, COMMIT, *SHARDS)
    add_weights(QWEN3, COMMIT, *SHARDS)
    export_gguf.check_weights(QWEN3, COMMIT)


def test_a_commit_s_config_without_its_weights_is_refused(cache_model):
    """The laptop's cache on 3 Nov: config and tokenizer at the right commit, no weights."""
    cache_model(QWEN3, COMMIT)
    with pytest.raises(ExportError, match=f"--revision {COMMIT}"):
        export_gguf.check_weights(QWEN3, COMMIT)


def test_weights_from_another_commit_are_refused_naming_both(cache_model):
    cache_model(QWEN3, OTHER)  # main has moved on; a load with no commit would take these weights without a word
    add_weights(QWEN3, OTHER, "model.safetensors")
    with pytest.raises(ExportError) as refused:
        export_gguf.check_weights(QWEN3, COMMIT)
    assert COMMIT in str(refused.value) and OTHER in str(refused.value)


def test_a_missing_shard_is_refused_naming_it(cache_model):
    cache_model(QWEN3, COMMIT)
    add_index(QWEN3, COMMIT, *SHARDS)
    add_weights(QWEN3, COMMIT, SHARDS[0])
    with pytest.raises(ExportError, match=SHARDS[1]):
        export_gguf.check_weights(QWEN3, COMMIT)


def test_a_model_that_is_not_in_the_cache_is_refused(cache_model):
    with pytest.raises(ExportError, match=f"--revision {COMMIT}"):
        export_gguf.check_weights(QWEN3, COMMIT)


# --- finding llama.cpp -------------------------------------------------------------------------------
@pytest.mark.parametrize("where", [("build", "bin"), ("bin",), ()])
def test_llama_cpp_is_found_in_a_built_tree_or_with_a_release_s_binaries(tmp_path, where):
    folder = llama_folder(tmp_path, *where)
    convert, quantize = export_gguf.llama_tools(str(folder))
    assert convert == folder / "convert_hf_to_gguf.py"
    assert quantize.parent == folder.joinpath(*where) and quantize.stem == "llama-quantize"


@pytest.mark.parametrize("value", [None, ""])
def test_no_llama_cpp_folder_is_refused_naming_the_setting(value):
    with pytest.raises(ExportError, match="LLAMA_CPP_DIR"):
        export_gguf.llama_tools(value)


def test_a_folder_without_the_converter_is_refused(tmp_path):
    folder = llama_folder(tmp_path, "bin")
    (folder / "convert_hf_to_gguf.py").unlink()
    with pytest.raises(ExportError, match="convert_hf_to_gguf.py"):
        export_gguf.llama_tools(str(folder))


def test_a_folder_without_llama_quantize_is_refused(tmp_path):
    (tmp_path / "convert_hf_to_gguf.py").write_text("", encoding="utf-8")
    with pytest.raises(ExportError, match="llama-quantize"):
        export_gguf.llama_tools(str(tmp_path))


# --- the export, step by step ------------------------------------------------------------------------
@pytest.mark.parametrize("quant, name", [("q4_k_m", "Q4_K_M"), ("q8_0", "Q8_0")])
def test_an_export_merges_converts_to_f16_and_quantises(ready, quant, name):
    adapter, models = ready
    tools, merge = FakeTools(), FakeMerge()
    output = export_gguf.export(adapter, quant, models_dir=models, merge=merge, run=tools)

    assert output == models / f"ota-{quant}.gguf" and output.read_bytes() == b"GGUF quantize"
    assert merge.calls[0][:3] == (QWEN3, COMMIT, adapter)
    convert, quantize = tools.calls
    assert convert[0] == sys.executable and convert[1].endswith("convert_hf_to_gguf.py")
    assert convert[2] == str(merge.calls[0][3])  # the converter reads what the merge wrote
    assert convert[convert.index("--outtype") + 1] == "f16"
    assert Path(quantize[0]).stem == "llama-quantize"
    assert quantize[1] == convert[convert.index("--outfile") + 1]  # and llama-quantize reads what the converter wrote
    assert quantize[3] == name


def test_f16_stops_at_the_converter(ready):
    adapter, models = ready
    tools = FakeTools()
    output = export_gguf.export(adapter, "f16", models_dir=models, merge=FakeMerge(), run=tools)
    assert len(tools.calls) == 1 and output == models / "ota-f16.gguf" and output.read_bytes() == b"GGUF convert"


def test_the_file_s_size_and_sha256_are_printed(ready, capsys):
    adapter, models = ready
    export_gguf.export(adapter, "q4_k_m", models_dir=models, merge=FakeMerge(), run=FakeTools())
    printed = capsys.readouterr().out
    assert hashlib.sha256(b"GGUF quantize").hexdigest() in printed
    assert f"{len(b'GGUF quantize')} bytes" in printed and "ota-q4_k_m.gguf" in printed


def test_the_work_folder_is_gone_afterwards(ready):
    adapter, models = ready
    export_gguf.export(adapter, "q4_k_m", models_dir=models, merge=FakeMerge(), run=FakeTools())
    assert [path.name for path in models.iterdir()] == ["ota-q4_k_m.gguf"]


def test_a_stopped_job_s_leftovers_are_cleared_by_the_next_run(ready):
    """The cluster can stop a job at any point and start it again from the top."""
    adapter, models = ready
    leftovers = models / "export-ota-q4_k_m" / "merged"
    leftovers.mkdir(parents=True)
    (leftovers / "half-written.safetensors").write_bytes(b"half")
    export_gguf.export(adapter, "q4_k_m", models_dir=models, merge=FakeMerge(), run=FakeTools())
    assert [path.name for path in models.iterdir()] == ["ota-q4_k_m.gguf"]


@pytest.mark.parametrize("step", ["convert", "quantize"])
def test_a_tool_that_fails_leaves_the_earlier_file_whole_and_no_half_file(ready, step):
    adapter, models = ready
    models.mkdir(parents=True)
    (models / "ota-q4_k_m.gguf").write_bytes(b"the earlier export")
    with pytest.raises(subprocess.CalledProcessError):
        export_gguf.export(adapter, "q4_k_m", models_dir=models, merge=FakeMerge(), run=FakeTools(fail=step))
    assert [path.name for path in models.iterdir()] == ["ota-q4_k_m.gguf"]
    assert (models / "ota-q4_k_m.gguf").read_bytes() == b"the earlier export"


def test_a_name_gives_another_base_its_own_file_and_leaves_the_first_alone(ready):
    """Granite's and Qwen3.5-2B's exports would otherwise replace Qwen3-1.7B's ota-q4_k_m.gguf (3 Nov)."""
    adapter, models = ready
    models.mkdir(parents=True)
    (models / "ota-q4_k_m.gguf").write_bytes(b"the first base")
    output = export_gguf.export(adapter, "q4_k_m", name="ota-granite", models_dir=models, merge=FakeMerge(), run=FakeTools())
    assert output == models / "ota-granite-q4_k_m.gguf" and output.read_bytes() == b"GGUF quantize"
    assert (models / "ota-q4_k_m.gguf").read_bytes() == b"the first base"
    assert sorted(path.name for path in models.iterdir()) == ["ota-granite-q4_k_m.gguf", "ota-q4_k_m.gguf"]


@pytest.mark.parametrize("name", ["../ota", "models/ota", "", "-ota", "ota q4"])
def test_a_name_that_is_not_a_plain_file_name_is_refused_before_anything_loads(ready, name):
    adapter, models = ready
    merge = FakeMerge()
    with pytest.raises(ExportError, match="plain file name"):
        export_gguf.export(adapter, "q4_k_m", name=name, models_dir=models, merge=merge, run=FakeTools())
    assert merge.calls == [] and not models.exists()


def test_a_tool_that_writes_nothing_is_an_error_not_a_success(ready):
    adapter, models = ready
    with pytest.raises(ExportError, match="no file"):
        export_gguf.export(adapter, "q4_k_m", models_dir=models, merge=FakeMerge(), run=lambda argv: None)


def test_nothing_loads_when_the_weights_are_from_another_commit(tmp_path, cache_model, monkeypatch):
    cache_model(QWEN3, OTHER)
    add_weights(QWEN3, OTHER, "model.safetensors")
    monkeypatch.setenv("LLAMA_CPP_DIR", str(llama_folder(tmp_path, "bin")))
    merge = FakeMerge()
    with pytest.raises(ExportError, match=OTHER):
        export_gguf.export(training_output(tmp_path), "q4_k_m", models_dir=tmp_path / "out", merge=merge, run=FakeTools())
    assert merge.calls == []


def test_nothing_loads_without_llama_cpp(ready, monkeypatch):
    adapter, models = ready
    monkeypatch.delenv("LLAMA_CPP_DIR")
    merge = FakeMerge()
    with pytest.raises(ExportError, match="LLAMA_CPP_DIR"):
        export_gguf.export(adapter, "q4_k_m", models_dir=models, merge=merge, run=FakeTools())
    assert merge.calls == []


def test_nothing_loads_without_the_package_the_converter_imports(ready, monkeypatch):
    """On 3 Nov this stopped the first real export only after the merge, with a traceback from inside llama.cpp."""
    adapter, models = ready
    monkeypatch.setitem(sys.modules, "sentencepiece", None)  # how Python sees a package that isn't installed
    merge = FakeMerge()
    with pytest.raises(ExportError, match="sentencepiece"):
        export_gguf.export(adapter, "q4_k_m", models_dir=models, merge=merge, run=FakeTools())
    assert merge.calls == []


# --- the merge, for real, on a two-layer model --------------------------------------------------------
def make_adapter(path: Path, tiny_model_dir: Path, tiny_tokenizer, *, change: float | None = None) -> Path:
    """A real LoRA adapter on the two-layer model. ``change`` makes every weight of q_proj move by exactly that much;
    without it the adapter's weights are random, as a trained adapter's are."""
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM

    torch.manual_seed(1)
    config = LoraConfig(r=2, lora_alpha=4, target_modules=["q_proj", "o_proj"], task_type="CAUSAL_LM")
    model = get_peft_model(AutoModelForCausalLM.from_pretrained(tiny_model_dir), config)
    for name, weight in model.named_parameters():
        if change is not None and "lora_A" in name:
            weight.data.fill_(1.0)
        elif change is not None and "lora_B" in name:
            weight.data.fill_(change / (2 * config.lora_alpha / config.r))  # B @ A adds the two columns; the scale is alpha / r
        elif "lora_B" in name:
            torch.nn.init.normal_(weight, std=0.1)
    model.save_pretrained(path)
    tiny_tokenizer.save_pretrained(path)
    return path


def test_the_merge_adds_the_adapter_to_the_base_weights(tmp_path, tiny_model_dir, tiny_tokenizer):
    adapter = make_adapter(tmp_path / "adapter", tiny_model_dir, tiny_tokenizer)
    export_gguf.merge_adapter(str(tiny_model_dir), COMMIT, adapter, tmp_path / "merged")

    base = load_file(tiny_model_dir / "model.safetensors")
    lora = load_file(adapter / "adapter_model.safetensors")
    stem = "base_model.model.model.layers.0.self_attn.q_proj"
    expected = base[Q_PROJ] + 2 * lora[f"{stem}.lora_B.weight"] @ lora[f"{stem}.lora_A.weight"]  # alpha / r = 2
    merged = load_file(tmp_path / "merged" / "model.safetensors")[Q_PROJ]
    assert not torch.equal(expected, base[Q_PROJ])
    assert merged.float() == pytest.approx(expected, abs=1e-4)


def test_the_merge_keeps_a_change_too_small_for_bf16(tmp_path, tiny_model_dir, tiny_tokenizer):
    """Rounded to bf16 at the merge, 30% of the real adapter's weights didn't move at all (3 Nov, project log row 111)."""
    change = 2e-5  # under half of bf16's step at this size of weight, over half of f16's
    adapter = make_adapter(tmp_path / "adapter", tiny_model_dir, tiny_tokenizer, change=change)
    export_gguf.merge_adapter(str(tiny_model_dir), COMMIT, adapter, tmp_path / "merged")
    base = load_file(tiny_model_dir / "model.safetensors")[Q_PROJ].to(torch.float16)
    merged = load_file(tmp_path / "merged" / "model.safetensors")[Q_PROJ]
    assert (merged.float() - base.float()).mean().item() == pytest.approx(change, rel=0.3)


def test_the_tokenizer_goes_with_the_weights(tmp_path, tiny_model_dir, tiny_tokenizer):
    from transformers import AutoTokenizer

    adapter = make_adapter(tmp_path / "adapter", tiny_model_dir, tiny_tokenizer)
    export_gguf.merge_adapter(str(tiny_model_dir), COMMIT, adapter, tmp_path / "merged")
    saved = AutoTokenizer.from_pretrained(tmp_path / "merged")
    assert saved.eos_token == "<|im_end|>" and saved.chat_template == tiny_tokenizer.chat_template


def configs(tmp_path: Path, published: dict, saved: dict) -> tuple[Path, Path]:
    """A base's config.json as published, and a merged folder whose config.json is what Transformers saved."""
    (tmp_path / "base").mkdir()
    (tmp_path / "base" / "config.json").write_text(json.dumps(published), encoding="utf-8")
    (tmp_path / "merged").mkdir()
    (tmp_path / "merged" / "config.json").write_text(json.dumps(saved), encoding="utf-8")
    return tmp_path / "base" / "config.json", tmp_path / "merged"


def test_the_merged_config_keeps_the_base_s_published_layer_types(tmp_path):
    """Transformers 5.20 saves Granite-4.0-1B's "attention" layers as "full_attention", and llama.cpp's converter then
    took all 40 for Mamba layers: Ollama refused the file, missing blk.0.ssm_in.weight (3 Nov, project log row 123)."""
    published, merged = configs(tmp_path, {"layer_types": ["attention"] * 3, "hidden_size": 8},
                                {"layer_types": ["full_attention"] * 3, "hidden_size": 8, "dtype": "float16"})
    export_gguf.keep_published_layer_types(published, merged)
    assert json.loads((merged / "config.json").read_text(encoding="utf-8")) == \
        {"layer_types": ["attention"] * 3, "hidden_size": 8, "dtype": "float16"}


@pytest.mark.parametrize("published", [
    {"hidden_size": 8},                                                        # Qwen3-1.7B publishes no list
    {"text_config": {"layer_types": ["linear_attention", "full_attention"]}},  # Qwen3.5-2B's is inside text_config
])
def test_a_base_with_no_published_layer_types_keeps_what_was_saved(tmp_path, published):
    saved = {"layer_types": ["linear_attention", "full_attention"], "hidden_size": 8}
    published_path, merged = configs(tmp_path, published, saved)
    export_gguf.keep_published_layer_types(published_path, merged)
    assert json.loads((merged / "config.json").read_text(encoding="utf-8")) == saved


def test_a_saved_layer_list_of_another_length_is_refused(tmp_path):
    published, merged = configs(tmp_path, {"layer_types": ["attention"] * 3}, {"layer_types": ["full_attention"] * 2})
    with pytest.raises(ExportError, match="3 layers"):
        export_gguf.keep_published_layer_types(published, merged)


def test_an_adapter_that_does_not_load_into_the_base_is_refused(tmp_path, tiny_model_dir, tiny_tokenizer):
    """Names that don't match leave the new layers empty, and PEFT only warns: the export would be the base model."""
    adapter = make_adapter(tmp_path / "adapter", tiny_model_dir, tiny_tokenizer)
    path = adapter / "adapter_model.safetensors"
    save_file({name.replace("q_proj", "x_proj"): weight for name, weight in load_file(path).items()}, path)
    with pytest.raises(ExportError, match="didn't load"):
        export_gguf.merge_adapter(str(tiny_model_dir), COMMIT, adapter, tmp_path / "merged")
    assert not (tmp_path / "merged").exists()


# --- the command -------------------------------------------------------------------------------------
@pytest.mark.parametrize("quant", ["q4_k_m", "q8_0", "f16"])
def test_the_console_s_command_takes_all_three(monkeypatch, quant):
    seen = []
    monkeypatch.setattr(export_gguf, "export", lambda adapter, chosen, name: seen.append((adapter, chosen, name)))
    assert export_gguf.main(["--adapter", f"models/adapters/{RUN}", "--quant", quant]) == 0
    assert seen == [(Path("models/adapters") / RUN, quant, "ota")]


def test_the_command_passes_a_name_on(monkeypatch):
    seen = []
    monkeypatch.setattr(export_gguf, "export", lambda adapter, chosen, name: seen.append(name))
    assert export_gguf.main(["--adapter", "x", "--quant", "q4_k_m", "--name", "ota-qwen35"]) == 0
    assert seen == ["ota-qwen35"]


def test_any_other_quant_is_refused_by_the_command():
    with pytest.raises(SystemExit) as stopped:
        export_gguf.main(["--adapter", "x", "--quant", "q5_k_m"])
    assert stopped.value.code == 2


def test_a_refusal_is_one_line_on_stderr(ready, capsys, monkeypatch):
    adapter, _ = ready
    monkeypatch.delenv("LLAMA_CPP_DIR")
    assert export_gguf.main(["--adapter", str(adapter), "--quant", "q4_k_m"]) == 2
    error = capsys.readouterr().err
    assert error.startswith("Error: ") and "LLAMA_CPP_DIR" in error and len(error.strip().splitlines()) == 1


def test_a_tool_that_fails_is_reported_as_a_refusal_is(monkeypatch, capsys):
    def failed(adapter, quant, name):
        raise subprocess.CalledProcessError(3, ["llama-quantize", "in.gguf"])

    monkeypatch.setattr(export_gguf, "export", failed)
    assert export_gguf.main(["--adapter", "x", "--quant", "q4_k_m"]) == 2
    assert capsys.readouterr().err.startswith("Error: ")


# --- the Modelfiles ----------------------------------------------------------------------------------
def directives(path: Path) -> list[str]:
    lines = (line.strip() for line in path.read_text(encoding="utf-8").splitlines())
    return [line for line in lines if line and not line.startswith("#")]


MODELFILES = {"Modelfile.q4_k_m": "ota-q4_k_m.gguf", "Modelfile.q8_0": "ota-q8_0.gguf"} | {
    f"Modelfile.{base}.{quant}": f"ota-{base}-{quant}.gguf" for base in ("granite", "qwen35") for quant in ("q4_k_m", "q8_0")}


@pytest.mark.parametrize("name, gguf", MODELFILES.items())
def test_the_phone_modelfile_is_the_laptop_one_plus_four_threads(name, gguf):
    laptop = directives(REPO / "models" / name)
    phone = directives(REPO / "models" / f"{name}.phone")
    assert sorted(phone) == sorted(laptop + ["PARAMETER num_thread 4"])
    assert "PARAMETER num_ctx 8192" in phone and f"FROM ./{gguf}" in phone


@pytest.mark.parametrize("name", list(MODELFILES)[1:])
def test_each_level_and_base_runs_with_the_same_settings_and_only_the_file_differs(name):
    q4, other = (directives(REPO / "models" / file) for file in ("Modelfile.q4_k_m", name))
    assert [line for line in other if not line.startswith("FROM")] == [line for line in q4 if not line.startswith("FROM")]


@pytest.mark.parametrize("name", [file + phone for file in MODELFILES for phone in ("", ".phone")])
def test_a_modelfile_leaves_the_prompt_to_the_app(name):
    assert not [line for line in directives(REPO / "models" / name) if line.split()[0].upper() in ("TEMPLATE", "SYSTEM")]
