"""The model behind the assistant loop: one turn at a time, and a scripted stand-in for tests (owner: M).

The loop asks a backend for one model turn (``complete``) and gets back a ``Turn``: what the
model wrote, the tool calls it asked for, and its token counts and timings. This file holds
that shared shape, the reader for ``<tool_call>`` blocks and the three backends:
``FakeBackend`` plays a fixed script so the tests of everything above it need no model,
``HFBackend`` runs a model through transformers on the cluster, and ``OllamaBackend`` runs
one through Ollama on the laptop.
"""

from __future__ import annotations

import copy
import json
import re
from dataclasses import dataclass
from typing import Protocol

from ota.agent import prompt


class BackendError(RuntimeError):
    """A model backend that can't run; the message says what to do."""


@dataclass
class ToolCall:
    name: str | None          # None when the block gave no readable name
    arguments: dict | None    # None when the block was broken
    error: str | None = None  # why it couldn't be read; None for a good call
    raw: str = ""             # the block's text, for the trace


@dataclass
class Turn:
    text: str                 # what the model wrote outside <tool_call> blocks (the answer when there are no calls), stripped
    raw_text: str             # exactly what the model wrote, up to and excluding its end-of-turn token
    tool_calls: list[ToolCall]
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    ttft_s: float | None = None     # time to read the prompt (Ollama's prompt_eval_duration); None on HF
    gen_s: float | None = None      # time spent writing the answer (Ollama's eval_duration); None on HF (see HFBackend.complete)
    truncated: bool = False         # Ollama: the prompt filled num_ctx, so its start was cut


class ChatBackend(Protocol):
    def complete(self, messages: list[dict]) -> Turn: ...

    def describe(self) -> dict[str, str]: ...   # key: value lines for env.txt


TOOL_CALL = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.S)
NAME_IN_TEXT = re.compile(r'(?:"name"\s*:\s*"|<function=)([^">\n]+)')
XML_OPENER = "<function="
XML_FUNCTION = re.compile(r"<function=([^>\n]+)>(.*)</function>", re.S)
XML_PARAMETER = re.compile(r"<parameter=([^>\n]+)>\n?(.*?)\n?</parameter>", re.S)
THINK_BLOCK = re.compile(r"\A\s*<think>.*?</think>", re.S)
OPENER = "<tool_call>"
OLLAMA_TOKENIZER = "Qwen/Qwen3-1.7B"  # the tokenizer whose chat template renders the prompt for Ollama, unless a row names its own
PARAMETERS = {tool["function"]["name"]: tool["function"]["parameters"]["properties"] for tool in prompt.TOOLS}


def render(tokenizer, messages: list[dict], thinking_switch: bool | None = None) -> str:
    """The prompt as the model was trained to read it: the tokenizer's chat template with the tool table,
    the generation prompt and thinking off (when the template has the switch; None: look)."""
    if thinking_switch is None:
        thinking_switch = "enable_thinking" in (tokenizer.chat_template or "")
    extra = {"enable_thinking": False} if thinking_switch else {}
    return tokenizer.apply_chat_template(messages, tools=prompt.TOOLS, add_generation_prompt=True, tokenize=False, **extra)


def _typed(tool: str, parameter: str, text: str):
    """An XML value as the type the tool table gives it: text stays text, a number or a list is JSON. A value
    that won't read stays as written, for the tool's own check to refuse with the reason."""
    if PARAMETERS.get(tool, {}).get(parameter, {}).get("type", "string") == "string":
        return text
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text


def _read_xml_block(raw: str) -> ToolCall:
    """A block as Qwen3.5's and LFM3's chat templates write it, every value as text between tags."""
    function = XML_FUNCTION.fullmatch(raw)
    if function is None:
        found = NAME_IN_TEXT.search(raw)
        return ToolCall(found.group(1) if found else None, None, "the tool call's <function> tag isn't closed", raw)
    name, body = function.groups()
    if XML_PARAMETER.sub("", body).strip():
        return ToolCall(name, None, "the tool call has text outside its <parameter> tags", raw)
    return ToolCall(name, {key: _typed(name, key, value) for key, value in XML_PARAMETER.findall(body)}, None, raw)


def _read_block(raw: str) -> ToolCall:
    """One block's text as a call: a good one, or a broken one that says why. Qwen3 and Granite write JSON."""
    if raw.startswith(XML_OPENER):
        return _read_xml_block(raw)
    found = NAME_IN_TEXT.search(raw)
    guess = found.group(1) if found else None
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as problem:
        message = " ".join(str(problem).split())
        return ToolCall(guess, None, f"the tool call isn't valid JSON: {message}", raw)
    name = data.get("name") if isinstance(data, dict) else None
    if not isinstance(name, str) or not name:
        return ToolCall(guess, None, "the tool call has no name", raw)
    arguments = data.get("arguments")
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except json.JSONDecodeError:
            arguments = None
    if not isinstance(arguments, dict):
        return ToolCall(name, None, "the tool call has no arguments object", raw)
    return ToolCall(name, arguments, None, raw)


def parse_tool_calls(raw_text: str) -> tuple[str, list[ToolCall]]:
    """Split what the model wrote into its text and its tool calls, in the order written.

    The text is everything outside the ``<tool_call>`` blocks, minus a leading ``<think>`` block,
    stripped. A block that can't be read comes back as a broken call, not an exception; so does an
    opening tag with no closing one (the model ran out of tokens).
    """
    calls = [_read_block(match.group(1)) for match in TOOL_CALL.finditer(raw_text)]
    text = TOOL_CALL.sub("", raw_text)
    if OPENER in text:
        text, _, rest = text.partition(OPENER)
        found = NAME_IN_TEXT.search(rest)
        calls.append(ToolCall(found.group(1) if found else None, None, "the tool call was cut off", rest.strip()))
    return THINK_BLOCK.sub("", text).strip(), calls


CANNED_ANSWER = prompt.answer_text({
    "triage": "ROUTINE", "steps": ["Rest and drink water."], "warnings": [], "citations": [],
    "evacuate": {"recommended": False, "reason": "No danger signs."}, "casualty_report": None,
})


def _canned_answer(chunk_id: str | None) -> str:
    answer = json.loads(CANNED_ANSWER)
    answer["citations"] = [chunk_id] if chunk_id else []
    return prompt.answer_text(answer)


def _first_chunk_id(content: str) -> str | None:
    try:
        pieces = json.loads(content)
    except json.JSONDecodeError:
        return None
    if isinstance(pieces, list) and pieces and isinstance(pieces[0], dict):
        return pieces[0].get("chunk_id")
    return None


class FakeBackend:
    """Plays a script of turns, or by default searches once and then answers, for every item."""

    def __init__(self, turns: list[Turn] | None = None) -> None:
        self.turns = None if turns is None else list(turns)
        self.seen: list[list[dict]] = []

    def complete(self, messages: list[dict]) -> Turn:
        self.seen.append(copy.deepcopy(messages))
        if self.turns is not None:
            if not self.turns:
                raise BackendError("the fake backend's script ran out")
            return self.turns.pop(0)
        last = messages[-1] if messages else {}
        if last.get("role") == "tool" and last.get("name") == "search_manuals":
            text = _canned_answer(_first_chunk_id(last.get("content", "")))
            return Turn(text=text, raw_text=text, tool_calls=[], prompt_tokens=100, completion_tokens=20)
        users = [m["content"] for m in messages if m.get("role") == "user"]
        question = users[-1].splitlines()[-1][:60] if users and users[-1].strip() else ""
        call = ToolCall("search_manuals", {"query": question, "k": 3})
        return Turn(text="", raw_text="", tool_calls=[call], prompt_tokens=100, completion_tokens=20)

    def describe(self) -> dict[str, str]:
        return {"model": "fake"}


class HFBackend:
    """A model through transformers (the cluster): thinking off, greedy, an optional LoRA adapter merged in."""

    def __init__(self, model: str, *, adapter: str | None = None, max_new_tokens: int = 600,
                 device: str | None = None) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        from ota import runs

        self.model_name = model
        self.adapter = adapter
        self.max_new_tokens = max_new_tokens
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        load = runs.load_settings(model)
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model, **load)
            dtype = torch.bfloat16 if self.device.startswith("cuda") else torch.float32
            self.model = AutoModelForCausalLM.from_pretrained(model, dtype=dtype, **load)
        except OSError as problem:
            raise BackendError(f"{model} isn't in the Hugging Face cache on this machine: "
                               "console → Setup actions → Download a Hugging Face model") from problem
        self.thinking_switch = "enable_thinking" in (self.tokenizer.chat_template or "")
        if adapter:
            from peft import PeftModel

            self.model = PeftModel.from_pretrained(self.model, adapter).merge_and_unload()
        self.model.to(self.device)
        self.model.eval()

    def render(self, messages: list[dict]) -> str:
        return render(self.tokenizer, messages, self.thinking_switch)

    def complete(self, messages: list[dict]) -> Turn:
        """One turn. ``gen_s`` stays None: generate's wall time includes reading the prompt, so dividing
        by it would understate the writing speed (``gen_tokens_per_s`` is measured on Ollama only)."""
        import torch
        from transformers import GenerationConfig

        tokenizer = self.tokenizer
        batch = tokenizer(self.render(messages), return_tensors="pt", add_special_tokens=False).to(self.device)
        settings = GenerationConfig(max_new_tokens=self.max_new_tokens, do_sample=False,
                                    pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id)
        with torch.no_grad():
            output = self.model.generate(**batch, generation_config=settings)
        prompt_tokens = batch["input_ids"].shape[1]
        new = output[0, prompt_tokens:].tolist()
        if tokenizer.eos_token_id in new:
            new = new[:new.index(tokenizer.eos_token_id) + 1]
        raw_text = tokenizer.decode(new, skip_special_tokens=False).split(tokenizer.eos_token)[0]
        text, calls = parse_tool_calls(raw_text)
        return Turn(text=text, raw_text=raw_text, tool_calls=calls, prompt_tokens=prompt_tokens,
                    completion_tokens=len(new))

    def describe(self) -> dict[str, str]:
        from ota import runs

        weights = f"{self.adapter}/adapter_model.safetensors" if self.adapter else None
        return {
            "model": self.model_name,
            "base_model_revision": runs.model_revision(self.model_name),
            "adapter": self.adapter or "none",
            "adapter_sha256": runs.file_sha256(weights) if weights else "none",
            "thinking_switch": str(self.thinking_switch),
        }


class OllamaBackend:
    """A model through Ollama (the laptop): the training render sent in raw mode, thinking off, greedy, a fixed context size.

    Ollama's own chat template isn't what the model was trained on (30 Oct, debug log): with the stock
    qwen3:1.7b it wrote the tool list as a Go struct, added a /no_think marker, merged the calls of a turn
    into one block and made each tool reply a user turn, so the model read 2,748 tokens where the training
    render has 3,037. So the prompt is rendered here, with the model's Hugging Face tokenizer, exactly as
    ``HFBackend`` and the training data render it (``render``), and sent with ``raw=True``; the reply stops
    at that tokenizer's end-of-turn token and its ``<tool_call>`` blocks are read as ``HFBackend`` reads them.
    A model's repository code never runs here: the tokenizer loads without it, and the weights are a GGUF.
    """

    def __init__(self, model: str, *, num_ctx: int = 8192, max_new_tokens: int = 600,
                 temperature: float = 0.0, client=None, tokenizer=None, tokenizer_name: str = OLLAMA_TOKENIZER) -> None:
        if client is None:
            import ollama

            client = ollama.Client()
        if tokenizer is None:
            from transformers import AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        self.model = model
        self.num_ctx = num_ctx
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.client = client
        self.tokenizer, self.tokenizer_name = tokenizer, tokenizer_name
        self.thinking_switch = "enable_thinking" in (tokenizer.chat_template or "")

    def complete(self, messages: list[dict]) -> Turn:
        import httpx
        import ollama

        end_of_turn = self.tokenizer.eos_token
        options = {"temperature": self.temperature, "num_ctx": self.num_ctx, "num_predict": self.max_new_tokens,
                   "stop": [end_of_turn]}
        try:
            reply = self.client.generate(model=self.model, prompt=render(self.tokenizer, messages, self.thinking_switch),
                                         raw=True, stream=False, options=options)
        except (httpx.ConnectError, ConnectionError) as problem:
            raise BackendError("Ollama isn't running on this machine: start it (ollama serve) and try again") from problem
        except ollama.ResponseError as problem:
            if problem.status_code == 404:
                raise BackendError(f"Ollama has no model {self.model!r}: run ollama pull {self.model}") from problem
            raise
        raw_text = (reply.response or "").split(end_of_turn)[0]
        text, calls = parse_tool_calls(raw_text)
        prompt_tokens = reply.prompt_eval_count
        return Turn(text=text, raw_text=raw_text, tool_calls=calls, prompt_tokens=prompt_tokens,
                    completion_tokens=reply.eval_count,
                    ttft_s=(reply.prompt_eval_duration or 0) / 1e9, gen_s=(reply.eval_duration or 0) / 1e9,
                    truncated=prompt_tokens is not None and prompt_tokens >= self.num_ctx)

    def describe(self) -> dict[str, str]:
        import subprocess

        try:
            done = subprocess.run(["ollama", "--version"], capture_output=True, text=True, timeout=10)
            version = done.stdout.strip() or "unknown"
        except (OSError, subprocess.SubprocessError):
            version = "unknown"
        return {"ollama_model": self.model, "ollama_version": version, "num_ctx": str(self.num_ctx),
                "render": f"raw, {self.tokenizer_name}"}
