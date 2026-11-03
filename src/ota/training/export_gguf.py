"""A trained adapter as the GGUF file Ollama runs: the console's GGUF export job (owner: M).

    python -m ota.training.export_gguf --adapter models/adapters/<run> --quant q4_k_m [--name ota-granite]

1. Find the base the adapter was trained on: its name is in ``adapter_config.json``, its commit in the
   training run's ``env.txt``. An adapter's changes mean nothing on any other weights, so the export stops
   unless this machine's Hugging Face cache holds that commit's weights.
2. Merge the adapter into the base on the CPU (``merge_adapter``).
3. Convert the result to a GGUF at f16 with llama.cpp's ``convert_hf_to_gguf.py``.
4. Quantise that with llama.cpp's ``llama-quantize``, unless the quant is f16, and write
   ``models/<name>-<quant>.gguf``. Its size and sha256 are printed, to check a copy against. The name is ``ota``
   unless ``--name`` gives another, so a second base's export doesn't replace the first's file.

Every check runs before step 2, since loading a model takes minutes.

llama.cpp comes from the folder in ``LLAMA_CPP_DIR``: the source tree of one release tag, with that tag's
``llama-quantize`` in ``build/bin`` when built or in ``bin`` from a release's binaries. The converter
imports its own ``conversion`` and ``gguf-py`` from the tree, so the only package it adds to
``requirements.txt`` is sentencepiece (``check_converter_package``).

The work happens in ``models/export-<name>-<quant>/`` and the file moves into place once whole, so a job that
stops leaves any earlier file alone. A requeued job starts again from the top and clears that folder.
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Callable, Sequence

from ota import runs

QUANTS = {"q4_k_m": "Q4_K_M", "q8_0": "Q8_0", "f16": None}  # llama-quantize's name for each; f16 is the converter's own output
MODELS_DIR = Path("models")
DEFAULT_NAME = "ota"
NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")  # a file name, never a path
LLAMA_DIR = "LLAMA_CPP_DIR"
CONVERTER = "convert_hf_to_gguf.py"
QUANTIZER = "llama-quantize"
SENTENCEPIECE = "sentencepiece"
TOOL_FOLDERS = ("build/bin", "bin", ".")  # where a built tree, a release's binaries or a flat folder keep llama-quantize
WEIGHTS, WEIGHTS_INDEX = "model.safetensors", "model.safetensors.index.json"
SHARD_SIZE = "1GB"  # saving copies a whole shard in memory first, so a small shard keeps the laptop's peak down
COMMIT = re.compile(r"[0-9a-f]{40}")


class ExportError(RuntimeError):
    """The export can't go on; the message says what to do."""


def training_base(adapter: Path) -> tuple[str, str]:
    """The base model an adapter was trained on, and that base's commit. train_sft names an adapter's folder after
    its run, so ``<root>/models/adapters/<run>`` finds its ``env.txt`` in ``<root>/results/runs/<run>``."""
    try:
        config = json.loads((adapter / "adapter_config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise ExportError(f"{adapter.as_posix()} isn't an adapter folder: it has no readable adapter_config.json") from None
    model = config.get("base_model_name_or_path")

    folder = adapter.resolve()
    run_dir = folder.parent.parent.parent / runs.RUNS_DIR / folder.name
    env_file = (run_dir / runs.ENV).as_posix()
    try:
        env = runs.read_env(run_dir)
    except OSError:
        raise ExportError(f"no training run for this adapter: {env_file} says which commit it was trained on, and it can't be read") from None
    if env.get("base_model") != model:
        raise ExportError(f"the adapter was trained on {model}, but {env_file} says {env.get('base_model')}")
    commit = env.get("base_model_revision", "")
    if not COMMIT.fullmatch(commit):
        raise ExportError(f"{env_file} has no full commit for the base (base_model_revision: {commit or 'missing'}), "
                          "so there is no telling which weights the adapter belongs on")
    if config.get("revision") not in (None, commit):
        raise ExportError(f"adapter_config.json says commit {config['revision']}, but the training run used {commit}")
    return model, commit


def _commits_with_weights(model: str) -> list[str]:
    """The commits of ``model`` whose snapshots in this machine's cache hold weight files."""
    from huggingface_hub import constants

    snapshots = Path(constants.HF_HUB_CACHE) / f"models--{model.replace('/', '--')}" / "snapshots"
    return sorted(folder.name for folder in snapshots.glob("*") if any(folder.glob("*.safetensors")))


def check_weights(model: str, commit: str) -> None:
    """Stop unless the cache holds all of the base's weights at exactly ``commit``, the commit ``merge_adapter``
    loads. The config alone proves nothing: a commit's config and tokenizer can be there without its weights."""
    from huggingface_hub import try_to_load_from_cache

    def cached(name: str) -> Path | None:
        found = try_to_load_from_cache(model, name, revision=commit)
        return Path(found) if isinstance(found, str) else None

    index = cached(WEIGHTS_INDEX)
    files = sorted(set(json.loads(index.read_text(encoding="utf-8"))["weight_map"].values())) if index else [WEIGHTS]
    missing = [name for name in files if cached(name) is None]
    if missing:
        others = [found for found in _commits_with_weights(model) if found != commit]
        held = f" (it has weights at {', '.join(others)})" if others else ""
        raise ExportError(f"the adapter was trained on {model} at commit {commit}, but this machine's Hugging Face cache "
                          f"has no {missing[0]} at that commit{held}: hf download {model} --revision {commit}")


def llama_tools(folder: str | None) -> tuple[Path, Path]:
    """llama.cpp's converter and ``llama-quantize`` in ``folder``."""
    if not folder:
        raise ExportError(f"{LLAMA_DIR} isn't set: point it at a llama.cpp source tree, with the same release's "
                          f"{QUANTIZER} in bin/ or build/bin/")
    root = Path(folder)
    converter = root / CONVERTER
    if not converter.is_file():
        raise ExportError(f"{LLAMA_DIR} is {folder}, which has no {CONVERTER}: it must be a llama.cpp source tree")
    quantizer = shutil.which(QUANTIZER, path=os.pathsep.join(str(root / place) for place in TOOL_FOLDERS))
    if quantizer is None:
        raise ExportError(f"no {QUANTIZER} in {folder}: put the same release's binaries in bin/, or build it into build/bin/")
    return converter, Path(quantizer)


def check_converter_package() -> None:
    """Stop before the merge if the converter would stop after it: it imports sentencepiece for every Qwen model,
    and only then looks for a sentencepiece file, so Qwen3, which has none, still needs the package installed."""
    try:
        importlib.import_module(SENTENCEPIECE)
    except ImportError:
        raise ExportError(f"llama.cpp's converter needs {SENTENCEPIECE}, which isn't installed: pip install -r requirements.txt "
                          "(on the cluster, console → Setup actions → Set up the environment)") from None


def keep_published_layer_types(published: Path, merged: Path) -> None:
    """Put the base's published ``layer_types`` back into the merged folder's config. Transformers 5 renames them
    when it saves (Granite-4.0-1B's "attention" becomes "full_attention"), and llama.cpp's converter reads the
    published names only: on 3 Nov it took all 40 of Granite's attention layers for Mamba layers, and Ollama
    refused the file (project log row 123). A base that publishes no top-level list keeps what was saved."""
    layer_types = json.loads(published.read_text(encoding="utf-8")).get("layer_types")
    if not layer_types:
        return
    path = merged / "config.json"
    saved = json.loads(path.read_text(encoding="utf-8"))
    if len(saved.get("layer_types") or layer_types) != len(layer_types):
        raise ExportError(f"the base publishes {len(layer_types)} layers, but the merged model saved "
                          f"{len(saved['layer_types'])}: the merge changed the model's shape")
    saved["layer_types"] = layer_types
    path.write_text(json.dumps(saved, indent=2) + "\n", encoding="utf-8")


def merge_adapter(model: str, commit: str, adapter: Path, into: Path) -> None:
    """Merge the adapter into the base at ``commit`` on the CPU, and save the result and its tokenizer in ``into``.

    The weights load as f16, not the bf16 they are stored in, because bf16 has too few digits to take a small
    change: on the first adapter a bf16 merge left 30% of the sampled weights unmoved and missed the trained change
    by 19%, against 4% and 2.5% at f16 (project log row 111). float32 would take twice the memory for nothing that
    survives quantising. PEFT only warns when an adapter's names don't match the model, which leaves those new
    layers empty and the merge doing nothing there, so empty layers stop the export. The saved config keeps the
    base's published layer list (``keep_published_layer_types``).
    """
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from transformers.utils import cached_file

    tokenizer = AutoTokenizer.from_pretrained(adapter)
    base = AutoModelForCausalLM.from_pretrained(model, dtype=torch.float16, local_files_only=True,
                                                **runs.load_settings(model, commit))
    with_adapter = PeftModel.from_pretrained(base, str(adapter), torch_device="cpu")
    empty = sum(1 for name, weight in with_adapter.named_parameters() if "lora_B" in name and not weight.any())
    if empty:
        raise ExportError(f"{empty} layers of the adapter in {adapter.as_posix()} didn't load into {model}: "
                          "its names don't match this model, so the export would be the base model")
    with_adapter.merge_and_unload().save_pretrained(into, max_shard_size=SHARD_SIZE)
    tokenizer.save_pretrained(into)
    keep_published_layer_types(Path(cached_file(model, "config.json", revision=commit, local_files_only=True)), into)


def _run(argv: list) -> None:
    subprocess.run([str(part) for part in argv], check=True)


def export(adapter: Path, quant: str, *, name: str = DEFAULT_NAME, models_dir: Path = MODELS_DIR,
           merge: Callable = merge_adapter, run: Callable = _run) -> Path:
    """Write ``<name>-<quant>.gguf`` in ``models_dir`` and print its size and sha256. ``merge`` and ``run`` are the
    two steps that need a real model and llama.cpp; tests pass stand-ins for them."""
    if not NAME.fullmatch(name):
        raise ExportError(f"--name {name} isn't a plain file name: use letters, digits, '.', '_' and '-'")
    converter, quantizer = llama_tools(os.environ.get(LLAMA_DIR))
    model, commit = training_base(adapter)
    check_weights(model, commit)
    check_converter_package()

    output = models_dir / f"{name}-{quant}.gguf"
    work = models_dir / f"export-{name}-{quant}"
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    try:
        merged, f16, quantised = work / "merged", work / "f16.gguf", work / f"{quant}.gguf"
        print(f"Merging the LoRA adapter into the base model: {model} at {commit}", flush=True)
        merge(model, commit, adapter, merged)
        print("Converting to GGUF (f16)", flush=True)
        run([sys.executable, converter, merged, "--outfile", f16, "--outtype", "f16"])
        finished = f16
        if QUANTS[quant]:
            print(f"Quantising to {quant}", flush=True)
            run([quantizer, f16, quantised, QUANTS[quant]])
            finished = quantised
        if not finished.is_file():
            raise ExportError(f"llama.cpp finished without an error but left no file at {finished.as_posix()}")
        os.replace(finished, output)
    finally:
        shutil.rmtree(work, ignore_errors=True)

    size = output.stat().st_size
    print(f"Wrote {output.as_posix()}")
    print(f"Size: {size} bytes ({size / 1024 ** 3:.2f} GiB)")
    print(f"sha256: {runs.file_sha256(output)}", flush=True)
    return output


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command; returns 0, or 2 (with one sentence on stderr) when a check refuses or a step fails."""
    parser = argparse.ArgumentParser(prog="python -m ota.training.export_gguf",
                                     description="Merge a trained adapter into its base and write models/<name>-<quant>.gguf.")
    parser.add_argument("--adapter", type=Path, required=True, help="the adapter's folder, e.g. models/adapters/<run>")
    parser.add_argument("--quant", required=True, choices=list(QUANTS), help="the GGUF's number format")
    parser.add_argument("--name", default=DEFAULT_NAME, help="the file's name before the quant (default: ota)")
    args = parser.parse_args(argv)
    try:
        export(args.adapter, args.quant, name=args.name)
    except (ExportError, OSError, subprocess.CalledProcessError) as err:
        print("Error: " + " ".join(str(err).split()), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
