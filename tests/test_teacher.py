"""The teacher: saved replies, waiting out Groq's rate limits, and errors that say what to do."""
import json

import groq
import httpx
import pytest

from conftest import FakeGroq
from ota.training.teacher import Teacher, TeacherBadReply, TeacherError, TeacherLimit

SCHEMA = {"type": "object", "properties": {"answer": {"type": "string"}},
          "required": ["answer"], "additionalProperties": False}
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"


@pytest.fixture
def openai():
    return pytest.importorskip("openai")  # laptop only (requirements-drafting.txt)


def make_teacher(tmp_path, fake, **settings):
    waits: list[float] = []
    return Teacher(tmp_path / "cache", client=fake, sleep=waits.append, **settings), waits


def rate_limited(message="Rate limit reached for model `openai/gpt-oss-120b`.", retry_after=None):
    headers = {"retry-after": retry_after} if retry_after is not None else {}
    response = httpx.Response(429, headers=headers, request=httpx.Request("POST", GROQ_URL))
    return groq.RateLimitError(message, response=response, body=None)


def saved_replies(tmp_path):
    return list((tmp_path / "cache").glob("*.json")) if (tmp_path / "cache").exists() else []


def test_reply_is_parsed_and_saved_so_asking_again_costs_nothing(tmp_path):
    teacher, _ = make_teacher(tmp_path, FakeGroq(lambda request: {"answer": "ok"}))
    assert teacher.ask_json("system", "question", SCHEMA, name="test") == {"answer": "ok"}

    unreachable = FakeGroq(lambda request: pytest.fail("Groq was asked again"))
    again, _ = make_teacher(tmp_path, unreachable)
    assert again.ask_json("system", "question", SCHEMA, name="test") == {"answer": "ok"}
    assert (teacher.usage.calls, again.usage.calls, again.usage.cached) == (1, 0, 1)


def test_request_asks_for_json_that_matches_the_schema(tmp_path):
    fake = FakeGroq(lambda request: {"answer": "ok"})
    teacher, _ = make_teacher(tmp_path, fake, reasoning_effort="low")
    teacher.ask_json("system", "question", SCHEMA, name="test")
    [request] = fake.requests
    assert request["model"] == "openai/gpt-oss-120b"
    assert request["messages"] == [{"role": "system", "content": "system"}, {"role": "user", "content": "question"}]
    assert request["response_format"] == {"type": "json_schema",
                                          "json_schema": {"name": "test", "strict": True, "schema": SCHEMA}}
    assert request["reasoning_effort"] == "low"


def test_a_different_seed_asks_again(tmp_path):
    fake = FakeGroq(lambda request: {"answer": str(request["seed"])})
    teacher, _ = make_teacher(tmp_path, fake)
    assert teacher.ask_json("s", "q", SCHEMA, name="t", seed=1) == {"answer": "1"}
    assert teacher.ask_json("s", "q", SCHEMA, name="t", seed=2) == {"answer": "2"}
    assert teacher.usage.calls == 2


def test_waits_as_long_as_groq_says_then_tries_again(tmp_path):
    fake = FakeGroq(lambda request: {"answer": "ok"})
    fake.errors = [rate_limited(retry_after="3")]
    teacher, waits = make_teacher(tmp_path, fake)
    assert teacher.ask_json("s", "q", SCHEMA, name="t") == {"answer": "ok"}
    assert len(fake.requests) == 2
    assert waits == [pytest.approx(4)]  # Groq's wait plus a second to spare


def test_reads_the_wait_from_the_message_when_there_is_no_header(tmp_path):
    fake = FakeGroq(lambda request: {"answer": "ok"})
    fake.errors = [rate_limited("Rate limit reached on tokens per minute (TPM): Limit 8000, Used 7000, "
                                "Requested 4500. Please try again in 1m30.5s. Need more tokens?")]
    teacher, waits = make_teacher(tmp_path, fake)
    teacher.ask_json("s", "q", SCHEMA, name="t")
    assert waits == [pytest.approx(91.5)]


def test_a_long_wait_means_the_daily_allowance_is_used_up(tmp_path):
    fake = FakeGroq(lambda request: {"answer": "ok"})
    fake.errors = [rate_limited("Rate limit reached on tokens per day (TPD): Limit 200000, Used 199000, "
                                "Requested 4500. Please try again in 37m2.4s.")]
    teacher, waits = make_teacher(tmp_path, fake)
    with pytest.raises(TeacherLimit, match="run the same command again"):
        teacher.ask_json("s", "q", SCHEMA, name="t")
    assert waits == [] and saved_replies(tmp_path) == []


def test_connection_trouble_is_retried(tmp_path):
    fake = FakeGroq(lambda request: {"answer": "ok"})
    fake.errors = [groq.APIConnectionError(request=httpx.Request("POST", GROQ_URL)) for _ in range(2)]
    teacher, waits = make_teacher(tmp_path, fake)
    assert teacher.ask_json("s", "q", SCHEMA, name="t") == {"answer": "ok"}
    assert len(fake.requests) == 3 and len(waits) == 2


def test_reply_cut_off_at_the_length_limit_is_an_error_and_is_not_saved(tmp_path):
    teacher, _ = make_teacher(tmp_path, FakeGroq(lambda request: {"answer": "ok"}, finish_reason="length"))
    with pytest.raises(TeacherError, match="max_completion_tokens"):
        teacher.ask_json("s", "q", SCHEMA, name="t")
    assert saved_replies(tmp_path) == []


def test_missing_key_says_where_to_put_it(tmp_path, monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.chdir(tmp_path)  # no .env file here
    teacher = Teacher(tmp_path / "cache")
    with pytest.raises(TeacherError, match=r"GROQ_API_KEY.*\.env"):
        teacher.ask_json("s", "q", SCHEMA, name="t")


def test_usage_says_what_the_paid_plan_would_cost(tmp_path):
    teacher, _ = make_teacher(tmp_path, FakeGroq(lambda request: {"answer": "ok"}))
    teacher.ask_json("s", "first", SCHEMA, name="t")
    teacher.ask_json("s", "second", SCHEMA, name="t")
    teacher.ask_json("s", "first", SCHEMA, name="t")  # from the saved reply: free
    assert (teacher.usage.calls, teacher.usage.cached) == (2, 1)
    assert (teacher.usage.prompt_tokens, teacher.usage.completion_tokens) == (2000, 4000)
    # $0.15 per million tokens in, $0.60 per million out
    assert teacher.usage.cost(teacher.model) == pytest.approx(2000 * 0.15e-6 + 4000 * 0.60e-6)
    assert "2 requests to Groq" in teacher.summary()


def json_validate_failed():
    """What Groq sends when the teacher's output didn't come out as JSON of the right shape,
    as when it spends its whole token allowance thinking."""
    body = {"error": {"message": "Failed to validate JSON. Please adjust your prompt.", "type": "invalid_request_error",
                      "code": "json_validate_failed", "failed_generation": ""}}
    response = httpx.Response(400, json=body, request=httpx.Request("POST", GROQ_URL))
    return groq.BadRequestError(f"Error code: 400 - {body}", response=response, body=body)


def test_a_reply_that_failed_to_come_out_as_json_is_a_bad_reply_and_is_not_saved(tmp_path):
    fake = FakeGroq(lambda request: {"answer": "ok"})
    fake.errors = [json_validate_failed()]
    teacher, _ = make_teacher(tmp_path, fake)
    with pytest.raises(TeacherBadReply, match="max_completion_tokens"):
        teacher.ask_json("s", "q", SCHEMA, name="t")
    assert saved_replies(tmp_path) == []
    assert teacher.ask_json("s", "q", SCHEMA, name="t") == {"answer": "ok"}  # asking again can work


def test_a_reply_cut_off_at_the_length_limit_is_a_bad_reply_too(tmp_path):
    teacher, _ = make_teacher(tmp_path, FakeGroq(lambda request: {"answer": "ok"}, finish_reason="length"))
    with pytest.raises(TeacherBadReply):
        teacher.ask_json("s", "q", SCHEMA, name="t")


def test_a_saved_reply_is_used_whatever_the_length_limit(tmp_path):
    teacher, _ = make_teacher(tmp_path, FakeGroq(lambda request: {"answer": "ok"}), max_completion_tokens=4096)
    teacher.ask_json("s", "q", SCHEMA, name="t")
    roomier, _ = make_teacher(tmp_path, FakeGroq(lambda request: pytest.fail("asked again")), max_completion_tokens=8192)
    assert roomier.ask_json("s", "q", SCHEMA, name="t") == {"answer": "ok"}


# --- through OpenRouter, while Groq's paid plan can't be bought (project log row 49) ---------------
def openrouter_error(cls, status: int, message: str, metadata: dict | None = None):
    error = {"message": message, "code": status, **({"metadata": metadata} if metadata else {})}
    body = {"error": error}
    response = httpx.Response(status, json=body, request=httpx.Request("POST", OPENROUTER_URL))
    return cls(f"Error code: {status} - {body}", response=response, body=body)


def test_openrouter_sends_every_request_to_groq_and_nowhere_else(tmp_path, openai):
    """Another provider would be the same model on other servers, set up differently."""
    fake = FakeGroq(lambda request: {"answer": "ok"})
    teacher, _ = make_teacher(tmp_path, fake, provider="openrouter")
    teacher.ask_json("s", "q", SCHEMA, name="t", seed=3)
    [request] = fake.requests
    assert request["extra_body"] == {"provider": {"order": ["groq"], "allow_fallbacks": False,
                                                  "require_parameters": True}}
    assert (request["model"], request["seed"], request["reasoning_effort"]) == ("openai/gpt-oss-120b", 3, "medium")


def test_a_reply_saved_from_groq_is_used_through_openrouter(tmp_path, openai):
    """The route isn't part of a saved reply's name: it is the same model on the same servers."""
    teacher, _ = make_teacher(tmp_path, FakeGroq(lambda request: {"answer": "ok"}))
    teacher.ask_json("s", "q", SCHEMA, name="t")
    routed, _ = make_teacher(tmp_path, FakeGroq(lambda request: pytest.fail("asked again")), provider="openrouter")
    assert routed.ask_json("s", "q", SCHEMA, name="t") == {"answer": "ok"}
    assert (routed.usage.calls, routed.usage.cached) == (0, 1)


def test_who_served_a_reply_is_saved_with_it(tmp_path, openai):
    teacher, _ = make_teacher(tmp_path, FakeGroq(lambda request: {"answer": "ok"}, served_by="Groq"),
                              provider="openrouter")
    teacher.ask_json("s", "q", SCHEMA, name="t")
    [saved] = saved_replies(tmp_path)
    assert json.loads(saved.read_text(encoding="utf-8"))["served_by"] == "Groq"


def test_the_openrouter_client_uses_openrouters_address_and_the_key_in_env(tmp_path, monkeypatch, openai):
    monkeypatch.setenv("OPEN_ROUTER_KEY", "sk-or-v1-test")
    monkeypatch.chdir(tmp_path)
    client = Teacher(tmp_path / "cache", provider="openrouter")._client_or_new()
    assert isinstance(client, openai.OpenAI)
    assert (str(client.base_url), client.api_key) == ("https://openrouter.ai/api/v1/", "sk-or-v1-test")


def test_a_missing_openrouter_key_says_where_to_put_it(tmp_path, monkeypatch, openai):
    monkeypatch.delenv("OPEN_ROUTER_KEY", raising=False)
    monkeypatch.chdir(tmp_path)  # no .env file here
    with pytest.raises(TeacherError, match=r"OPEN_ROUTER_KEY.*\.env"):
        Teacher(tmp_path / "cache", provider="openrouter").ask_json("s", "q", SCHEMA, name="t")


def test_a_provisioning_key_is_explained(tmp_path, openai):
    """OpenRouter answers a chat request made with a provisioning (management) key with
    401 "User not found"; the key that works comes from its API Keys page (debug log, 28 Oct)."""
    fake = FakeGroq(lambda request: {"answer": "ok"})
    fake.errors = [openrouter_error(openai.AuthenticationError, 401, "User not found.")]
    teacher, _ = make_teacher(tmp_path, fake, provider="openrouter")
    with pytest.raises(TeacherError, match=r"OPEN_ROUTER_KEY.*provisioning"):
        teacher.ask_json("s", "q", SCHEMA, name="t")


@pytest.mark.parametrize("status, cls, message", [
    (402, "APIStatusError", "Insufficient credits. Add more using https://openrouter.ai/settings/credits"),
    (403, "PermissionDeniedError", "Key limit exceeded (total limit). Manage it using https://openrouter.ai/settings/keys"),
])
def test_running_out_of_credit_says_to_top_up_and_run_again(tmp_path, openai, status, cls, message):
    fake = FakeGroq(lambda request: {"answer": "ok"})
    fake.errors = [openrouter_error(getattr(openai, cls), status, message)]
    teacher, waits = make_teacher(tmp_path, fake, provider="openrouter")
    with pytest.raises(TeacherError, match=r"credit.*run the same command again"):
        teacher.ask_json("s", "q", SCHEMA, name="t")
    assert len(fake.requests) == 1 and waits == [] and saved_replies(tmp_path) == []


def test_groqs_failed_json_passed_on_by_openrouter_is_a_bad_reply(tmp_path, openai):
    """OpenRouter wraps the error Groq sends when the reply didn't come out as JSON of the right shape."""
    raw = json.dumps({"error": {"message": "Failed to validate JSON. Please adjust your prompt.",
                                "type": "invalid_request_error", "code": "json_validate_failed"}})
    fake = FakeGroq(lambda request: {"answer": "ok"})
    fake.errors = [openrouter_error(openai.BadRequestError, 400, "Provider returned error",
                                    {"raw": raw, "provider_name": "Groq"})]
    teacher, _ = make_teacher(tmp_path, fake, provider="openrouter")
    with pytest.raises(TeacherBadReply):
        teacher.ask_json("s", "q", SCHEMA, name="t")
    assert teacher.ask_json("s", "q", SCHEMA, name="t") == {"answer": "ok"}  # asking again can work


def test_an_unknown_provider_is_refused(tmp_path):
    with pytest.raises(TeacherError, match="groq or openrouter"):
        Teacher(tmp_path / "cache", provider="together")


# --- replies with nothing usable in them (debug log, 29 Oct) --------------------------------------
def raw_reply(content, finish_reason="stop", native=None, error=None, reasoning=None):
    """A response as the openai SDK hands it over, with OpenRouter's extra fields beside the
    standard ones: native_finish_reason, an error inside the choice, the teacher's reasoning."""
    from types import SimpleNamespace

    message = SimpleNamespace(content=content, reasoning=reasoning)
    choice = SimpleNamespace(message=message, finish_reason=finish_reason, native_finish_reason=native, error=error)
    return SimpleNamespace(choices=[choice], usage=SimpleNamespace(prompt_tokens=1000, completion_tokens=2000),
                           provider="Groq")


def test_a_reply_with_no_content_is_a_bad_reply_and_is_not_saved(tmp_path):
    """The first full SFT run (29 Oct) died on one: finish_reason wasn't "length", and content was
    None. Nothing is saved, the caller asks again with another seed, and the log says what came back."""
    fake = FakeGroq(lambda request: {"answer": "ok"})
    fake.unusable = [raw_reply(None, finish_reason="stop", native="stop", reasoning="Let me think...")]
    teacher, _ = make_teacher(tmp_path, fake)
    with pytest.raises(TeacherBadReply, match="no content.*finish_reason stop"):
        teacher.ask_json("s", "q", SCHEMA, name="t")
    assert saved_replies(tmp_path) == []
    assert teacher.ask_json("s", "q", SCHEMA, name="t") == {"answer": "ok"}  # asking again can work
    assert (teacher.usage.calls, teacher.usage.completion_tokens) == (2, 4000)  # the empty one still cost tokens


def test_the_log_line_says_what_the_unusable_reply_looked_like(tmp_path, capsys):
    fake = FakeGroq(lambda request: {"answer": "ok"})
    fake.unusable = [raw_reply(None, finish_reason="stop", native="stop")]
    teacher, _ = make_teacher(tmp_path, fake)
    with pytest.raises(TeacherBadReply):
        teacher.ask_json("s", "q", SCHEMA, name="t")
    out = capsys.readouterr().out
    assert "unusable" in out and "no content" in out and "finish_reason stop" in out


def test_a_reply_that_ended_in_an_error_is_a_bad_reply_even_with_partial_text(tmp_path, openai):
    """OpenRouter answers 200 with the provider's error inside the choice, finish_reason "error",
    and whatever text came out before it; that text is no reply."""
    fake = FakeGroq(lambda request: {"answer": "ok"})
    fake.unusable = [raw_reply('{"answer": "o', finish_reason="error", native="error",
                               error={"code": 502, "message": "Provider returned error",
                                      "metadata": {"provider_name": "Groq"}})]
    teacher, _ = make_teacher(tmp_path, fake, provider="openrouter")
    with pytest.raises(TeacherBadReply, match="finish_reason error.*502.*Provider returned error"):
        teacher.ask_json("s", "q", SCHEMA, name="t")
    assert saved_replies(tmp_path) == []
    assert teacher.ask_json("s", "q", SCHEMA, name="t") == {"answer": "ok"}


def test_a_reply_with_no_choices_is_a_bad_reply_that_counts_no_tokens(tmp_path, openai):
    """OpenRouter answers 200 with only an error object when the provider fails before the first
    token: no choices and no usage."""
    from types import SimpleNamespace

    fake = FakeGroq(lambda request: {"answer": "ok"})
    fake.unusable = [SimpleNamespace(choices=None, usage=None, error={"code": 502, "message": "upstream timed out"})]
    teacher, _ = make_teacher(tmp_path, fake, provider="openrouter")
    with pytest.raises(TeacherBadReply, match="no choices.*upstream timed out"):
        teacher.ask_json("s", "q", SCHEMA, name="t")
    assert (teacher.usage.calls, teacher.usage.prompt_tokens, teacher.usage.completion_tokens) == (1, 0, 0)
    assert saved_replies(tmp_path) == []
    assert teacher.ask_json("s", "q", SCHEMA, name="t") == {"answer": "ok"}


def test_content_that_is_not_json_is_a_bad_reply(tmp_path):
    fake = FakeGroq(lambda request: {"answer": "ok"})
    fake.unusable = [raw_reply("I can't answer that.", finish_reason="stop")]
    teacher, _ = make_teacher(tmp_path, fake)
    with pytest.raises(TeacherBadReply, match="not JSON"):
        teacher.ask_json("s", "q", SCHEMA, name="t")
    assert saved_replies(tmp_path) == []


# ------------------------------------------------------------------ _ask, shared with the judge
def test_ask_json_keeps_the_cache_name_it_had_before_the_judge(tmp_path):
    """The judge reuses the teacher's request code; the teacher's saved replies must stay valid."""
    teacher, _ = make_teacher(tmp_path, FakeGroq(lambda request: {"answer": "ok"}))
    teacher.ask_json("system", "question", SCHEMA, name="test")
    assert [p.name for p in saved_replies(tmp_path)] == [
        "5912d456e896083f522637a2a0b83efa79fc68d6ae652b03a18323dbb8b4db21.json"]


def test_ask_sends_any_request_and_keys_it_without_the_length_limit(tmp_path):
    fake = FakeGroq(lambda request: {"verdict": "A"}, served_by="Groq")
    teacher, _ = make_teacher(tmp_path, fake)
    request = {"model": "m", "messages": [{"role": "user", "content": "q"}], "temperature": 0, "seed": 0,
               "response_format": {"type": "json_object"}}
    reply, record = teacher._ask({**request, "max_tokens": 600})
    assert reply == {"verdict": "A"}
    assert record["served_by"] == "Groq" and record["usage"]["prompt_tokens"] == 1000
    assert fake.requests == [{**request, "max_tokens": 600}]

    again, _ = make_teacher(tmp_path, FakeGroq(lambda request: pytest.fail("asked again")))
    reply, record = again._ask({**request, "max_tokens": 900})
    assert reply == {"verdict": "A"} and record["cached"] is True
    assert len(saved_replies(tmp_path)) == 1


def test_llama_on_groq_has_a_price():
    from ota.training.teacher import PRICES
    assert PRICES["meta-llama/llama-3.3-70b-instruct"] == (0.59, 0.79)
