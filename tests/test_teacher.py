"""The teacher: saved replies, waiting out Groq's rate limits, and errors that say what to do."""
import groq
import httpx
import pytest

from conftest import FakeGroq
from ota.training.teacher import Teacher, TeacherBadReply, TeacherError, TeacherLimit

SCHEMA = {"type": "object", "properties": {"answer": {"type": "string"}},
          "required": ["answer"], "additionalProperties": False}
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"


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
