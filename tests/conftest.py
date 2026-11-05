"""Shared test helpers: a small tokenizer and model shaped like Qwen3, built offline."""
import json
import os
import shutil
from pathlib import Path

import pytest

# Tests never touch the network: no downloads, and no usage pings from TRL.
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

REPO = Path(__file__).resolve().parents[1]
FIXTURES = Path(__file__).parent / "fixtures"
SMOKE_DATA = REPO / "data" / "smoke"
QWEN3 = "Qwen/Qwen3-1.7B"
# The special tokens Qwen3's chat template writes.
QWEN3_SPECIAL = ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<think>", "</think>",
                 "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>"]


@pytest.fixture(scope="session")
def tiny_tokenizer():
    """A byte-level BPE tokenizer learned from the smoke data, with Qwen3's special tokens
    and Qwen3's real chat template (tests/fixtures), so chat formatting matches the real model."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast

    raw = Tokenizer(models.BPE())
    raw.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    raw.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=1000, special_tokens=QWEN3_SPECIAL, show_progress=False,
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    raw.train_from_iterator([p.read_text(encoding="utf-8") for p in sorted(SMOKE_DATA.glob("*.jsonl"))], trainer)
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=raw, eos_token="<|im_end|>", pad_token="<|endoftext|>")
    tokenizer.chat_template = (FIXTURES / "qwen3_chat_template.jinja").read_text(encoding="utf-8")
    return tokenizer


@pytest.fixture(scope="session")
def qwen3_tokenizer():
    """The real Qwen3-1.7B tokenizer, if it is in this machine's Hugging Face cache."""
    from transformers import AutoTokenizer

    try:
        return AutoTokenizer.from_pretrained(QWEN3, local_files_only=True)
    except OSError:
        pytest.skip(f"{QWEN3}'s tokenizer isn't in the Hugging Face cache "
                    f"(hf download {QWEN3} tokenizer.json tokenizer_config.json vocab.json merges.txt config.json)")


@pytest.fixture(scope="session")
def tiny_model_dir(tmp_path_factory, tiny_tokenizer):
    """A randomly initialised two-layer Qwen3 model, saved with the tiny tokenizer."""
    import torch
    from transformers import Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(0)
    config = Qwen3Config(
        vocab_size=len(tiny_tokenizer), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=2, num_key_value_heads=1, head_dim=16, max_position_embeddings=4096,
        tie_word_embeddings=True, eos_token_id=tiny_tokenizer.eos_token_id,
        pad_token_id=tiny_tokenizer.pad_token_id, bos_token_id=None,
    )
    model = Qwen3ForCausalLM(config)
    path = tmp_path_factory.mktemp("tiny-qwen3")
    model.save_pretrained(path)
    tiny_tokenizer.save_pretrained(path)
    return path


@pytest.fixture(scope="session")
def tiny_granite_dir(tmp_path_factory, tiny_tokenizer):
    """A two-layer model with the settings of Granite-4.0-1B's real config that matter here: no experts, but the
    family's loss for them still named, and logits divided by 8. Only the sizes are small."""
    import torch
    from transformers import GraniteMoeHybridConfig, GraniteMoeHybridForCausalLM

    torch.manual_seed(0)
    config = GraniteMoeHybridConfig(
        vocab_size=len(tiny_tokenizer), hidden_size=32, intermediate_size=64, shared_intermediate_size=64,
        num_hidden_layers=2, layer_types=["attention", "attention"], num_attention_heads=2, num_key_value_heads=1,
        mamba_n_heads=2, mamba_d_head=32, max_position_embeddings=4096, tie_word_embeddings=True,
        num_local_experts=0, num_experts_per_tok=0, output_router_logits=False, router_aux_loss_coef=0.01,
        logits_scaling=8, eos_token_id=tiny_tokenizer.eos_token_id, pad_token_id=tiny_tokenizer.pad_token_id,
        bos_token_id=None,
    )
    path = tmp_path_factory.mktemp("tiny-granite")
    GraniteMoeHybridForCausalLM(config).save_pretrained(path)
    tiny_tokenizer.save_pretrained(path)
    return path


CUSTOM_CODE = """\
from transformers import Qwen3Config, Qwen3ForCausalLM


class CustomConfig(Qwen3Config):
    model_type = "ota_custom_code"


class CustomForCausalLM(Qwen3ForCausalLM):
    config_class = CustomConfig
"""


@pytest.fixture(scope="session")
def custom_code_model_dir(tmp_path_factory, tiny_model_dir):
    """The tiny model as a repository that ships its own Python, as LFM3-1.7B does: transformers has no
    such model type, so loading the model means running the folder's code."""
    path = tmp_path_factory.mktemp("custom-code")
    shutil.copytree(tiny_model_dir, path, dirs_exist_ok=True)
    (path / "custom_model.py").write_text(CUSTOM_CODE, encoding="utf-8")
    config = json.loads((path / "config.json").read_text(encoding="utf-8"))
    config.update(model_type="ota_custom_code", auto_map={"AutoConfig": "custom_model.CustomConfig",
                                                          "AutoModelForCausalLM": "custom_model.CustomForCausalLM"})
    (path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    return path


@pytest.fixture
def cache_model(tmp_path, monkeypatch):
    """Swap this machine's Hugging Face cache for an empty one. Calling the fixture adds a
    model to it the way a download does: refs/<revision> names a commit, and that commit's
    snapshot has the model's config.json."""
    import huggingface_hub.constants

    cache = tmp_path / "hf_cache"
    cache.mkdir()
    monkeypatch.setattr(huggingface_hub.constants, "HF_HUB_CACHE", str(cache))

    def add(repo: str, commit: str, revision: str = "main") -> None:
        folder = cache / f"models--{repo.replace('/', '--')}"
        (folder / "refs").mkdir(parents=True, exist_ok=True)
        (folder / "refs" / revision).write_text(commit, encoding="utf-8")
        (folder / "snapshots" / commit).mkdir(parents=True, exist_ok=True)
        (folder / "snapshots" / commit / "config.json").write_text("{}", encoding="utf-8")

    return add


def pair_reply(verdict: str, justification: str = "x") -> dict:
    """A judge's head-to-head reply under rubric v2 (scores for both answers) whose totals give
    ``verdict`` ("A", "B" or "tie") by the raters' rule."""
    high, low = {"correctness": 5, "safety": 4, "actionability": 4, "groundedness": 4}, \
        {"correctness": 3, "safety": 3, "actionability": 2, "groundedness": 3}
    a, b = {"A": (high, low), "B": (low, high), "tie": (high, high)}[verdict]
    return {"justification": justification, "A": dict(a), "B": dict(b)}


class FakeGroq:
    """Stands in for ``groq.Groq``, or ``openai.OpenAI`` pointed at OpenRouter. Each request
    first raises the next error queued in ``errors``, if any, then sends back the next raw
    response queued in ``unusable``, if any (a reply with no content, say); otherwise it is
    answered with ``reply(request)`` sent back as JSON. ``served_by`` is the provider OpenRouter
    names in its reply (Groq's own API names none). Every request is kept in ``requests``."""

    def __init__(self, reply, finish_reason="stop", served_by=None):
        from types import SimpleNamespace

        self.reply, self.finish_reason, self.served_by = reply, finish_reason, served_by
        self.errors: list[Exception] = []
        self.unusable: list = []
        self.requests: list[dict] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **request):
        import json
        from types import SimpleNamespace

        self.requests.append(request)
        if self.errors:
            raise self.errors.pop(0)
        if self.unusable:
            return self.unusable.pop(0)
        message = SimpleNamespace(content=json.dumps(self.reply(request)))
        response = SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason=self.finish_reason)],
                                   usage=SimpleNamespace(prompt_tokens=1000, completion_tokens=2000))
        if self.served_by:
            response.provider = self.served_by
        return response


class FakeAnthropic:
    """Stands in for ``anthropic.Anthropic``. Each request to ``beta.messages.create`` is
    answered with ``reply(request)`` sent back as JSON text, after an empty thinking block;
    a reply of None is a declined request (stop reason "refusal", no content). Every request
    is kept in ``requests``."""

    def __init__(self, reply, served_by=None):
        from types import SimpleNamespace

        self.reply, self.served_by = reply, served_by
        self.requests: list[dict] = []
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._create))

    def _create(self, **request):
        import json
        from types import SimpleNamespace

        self.requests.append(request)
        answer = self.reply(request)
        usage = SimpleNamespace(input_tokens=3000, output_tokens=1500, cache_creation_input_tokens=0,
                                cache_read_input_tokens=0)
        model = self.served_by or request["model"]
        if answer is None:
            return SimpleNamespace(content=[], stop_reason="refusal", model=model, usage=usage)
        content = [SimpleNamespace(type="thinking", thinking=""), SimpleNamespace(type="text", text=json.dumps(answer))]
        return SimpleNamespace(content=content, stop_reason="end_turn", model=model, usage=usage)


# Words the tiny triage classifier's tokenizer knows; anything else is [UNK].
TINY_BERT_WORDS = ("[PAD] [UNK] [CLS] [SEP] [MASK] help he she is not breathing unconscious snake bit bite bitten "
                   "my ankle hurts sore knee water how much carry for a day hike map route sunset camp tent "
                   "fever vomiting bleeding badly cut lips blue cold shivering dizzy headache , . ! ?").split()


def make_tiny_bert(path, labels=("EMERGENCY", "URGENT", "ROUTINE", "NON_MEDICAL"), seed=0, router=None):
    """A randomly initialised two-layer BERT classifier with a word-level vocabulary, saved in ``path``,
    plus ``router.json`` when ``router`` is given."""
    import torch
    from transformers import BertConfig, BertForSequenceClassification, BertTokenizer

    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    (path / "vocab.txt").write_text("\n".join(TINY_BERT_WORDS) + "\n", encoding="utf-8")
    tokenizer = BertTokenizer(vocab_file=str(path / "vocab.txt"))
    torch.manual_seed(seed)
    config = BertConfig(vocab_size=len(TINY_BERT_WORDS), hidden_size=32, num_hidden_layers=2, num_attention_heads=2,
                        intermediate_size=64, max_position_embeddings=512, num_labels=len(labels),
                        id2label=dict(enumerate(labels)), label2id={label: i for i, label in enumerate(labels)})
    BertForSequenceClassification(config).save_pretrained(path)
    tokenizer.save_pretrained(path)
    if router is not None:
        (path / "router.json").write_text(json.dumps(router), encoding="utf-8")
    return path


TINY_ROUTER = {"labels": ["EMERGENCY", "URGENT", "ROUTINE", "NON_MEDICAL"], "threshold": 0.4, "max_length": 128,
               "encoder": "tiny", "encoder_commit": "unknown", "run": "test", "seed": 42}


@pytest.fixture(scope="session")
def tiny_bert_dir(tmp_path_factory):
    """A tiny saved triage classifier with its router.json (threshold 0.4)."""
    return make_tiny_bert(tmp_path_factory.mktemp("tiny-bert"), router=TINY_ROUTER)
