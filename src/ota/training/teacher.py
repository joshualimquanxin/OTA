"""The teacher: a large model on Groq that drafts training data (owner: M).

Doc 04 §7 names Groq's ``openai/gpt-oss-120b``, the model the course labs use. It is
an open model under the Apache 2.0 licence, which puts no limits on training other
models with what it writes.

Every reply is saved in the cache folder, under a name made from everything that
shapes it (model, settings, messages and seed). Running a command again costs
nothing for the parts already done, so a run stopped by a rate limit carries on
where it left off.

Replies are JSON in a given shape: Groq's strict mode generates them against the
schema, so they always parse. When Groq says to wait (HTTP 429) the teacher waits
and tries again, unless the wait is long, which means the day's allowance is used
up; then it stops and says to run the command again later.

The API key comes from GROQ_API_KEY, or from the repo's .env file.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

DEFAULT_MODEL = "openai/gpt-oss-120b"
# US$ per million tokens in and out on Groq's paid plan (checked 24 Oct 2026). The free plan
# costs nothing but allows about 200,000 tokens a day.
PRICES = {"openai/gpt-oss-120b": (0.15, 0.60), "openai/gpt-oss-20b": (0.075, 0.30)}
CONNECTION_TRIES = 4
RATE_LIMIT_TRIES = 30


class TeacherError(RuntimeError):
    """The teacher can't carry on; the message says why and what to do."""


class TeacherLimit(TeacherError):
    """Groq's rate limit asks for a longer wait than we're willing to sit through."""


class TeacherBadReply(TeacherError):
    """One reply came back unusable (cut off, or not JSON of the right shape). Asking
    again, with another seed, usually works; nothing is saved."""


def _error_code(err) -> str | None:
    body = err.body.get("error", err.body) if isinstance(err.body, dict) else None
    return body.get("code") if isinstance(body, dict) else None


@dataclass
class Usage:
    calls: int = 0  # requests sent to Groq
    cached: int = 0  # questions answered from saved replies instead
    prompt_tokens: int = 0
    completion_tokens: int = 0  # includes the teacher's reasoning
    waited_s: float = 0.0

    def cost(self, model: str) -> float | None:
        """What these requests would cost on Groq's paid plan, in US$; None if the price isn't known."""
        if model not in PRICES:
            return None
        price_in, price_out = PRICES[model]
        return (self.prompt_tokens * price_in + self.completion_tokens * price_out) / 1e6


# Typesetting characters the teacher writes but nobody types: no-break and thin spaces,
# and no-break hyphens.
_PLAIN = str.maketrans({chr(0x00A0): " ", chr(0x2007): " ", chr(0x2009): " ", chr(0x202F): " ",
                        chr(0x2010): "-", chr(0x2011): "-"})


def plain(text: str) -> str:
    """The teacher's text as a person would type it: those characters made plain, and
    runs of spaces and line breaks made single spaces."""
    return " ".join(text.translate(_PLAIN).split())


def _wait_from(err) -> float:
    """Seconds Groq asks us to wait: its retry-after header, else the "try again in 1m2.5s"
    in the message, else a minute."""
    header = err.response.headers.get("retry-after")
    try:
        return float(header)
    except (TypeError, ValueError):
        pass
    match = re.search(r"try again in ((?:\d+(?:\.\d+)?[hms])+)", str(err))
    if not match:
        return 60.0
    seconds = {"h": 3600, "m": 60, "s": 1}
    return sum(float(amount) * seconds[unit] for amount, unit in re.findall(r"(\d+(?:\.\d+)?)([hms])", match.group(1)))


def _duration(seconds: float) -> str:
    minutes = round(seconds / 60)
    return f"{round(seconds)} s" if seconds < 90 else f"{minutes} min" if minutes < 90 else f"{minutes / 60:.1f} h"


class Teacher:
    """Asks the teacher model for JSON, keeping every reply on disk."""

    def __init__(self, cache_dir: str | os.PathLike[str], *, model: str = DEFAULT_MODEL,
                 reasoning_effort: str = "medium", temperature: float = 1.0, max_completion_tokens: int = 4096,
                 max_wait_s: float = 300.0, client=None, sleep: Callable[[float], None] = time.sleep) -> None:
        self.cache_dir = Path(cache_dir)
        self.model, self.reasoning_effort, self.temperature = model, reasoning_effort, temperature
        self.max_completion_tokens, self.max_wait_s = max_completion_tokens, max_wait_s
        self._client, self._sleep = client, sleep
        self.usage = Usage()

    def ask_json(self, system: str, user: str, schema: dict, *, name: str, seed: int = 0) -> Any:
        """The teacher's reply to one system and one user message, as JSON matching ``schema``.
        ``name`` labels the schema for Groq; ``seed`` gives a fresh reply to the same question."""
        request = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "response_format": {"type": "json_schema", "json_schema": {"name": name, "strict": True, "schema": schema}},
            "reasoning_effort": self.reasoning_effort,
            "temperature": self.temperature,
            "max_completion_tokens": self.max_completion_tokens,
            "seed": seed,
        }
        # The length limit isn't part of a reply's name: a reply that finished within one limit
        # is just as good under a higher one.
        shaping = {key: value for key, value in request.items() if key != "max_completion_tokens"}
        key = hashlib.sha256(json.dumps(shaping, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()
        path = self.cache_dir / f"{key}.json"
        if path.is_file():
            self.usage.cached += 1
            return json.loads(path.read_text(encoding="utf-8"))["reply"]

        response = self._send(request)
        choice = response.choices[0]
        if choice.finish_reason == "length":
            raise TeacherBadReply(f"the teacher's reply was cut off at max_completion_tokens "
                                  f"({self.max_completion_tokens}); ask for less per request, or raise the limit")
        reply = json.loads(choice.message.content)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        saved = {"time": datetime.now(timezone.utc).isoformat(timespec="seconds"), "request": request, "reply": reply,
                 "usage": {"prompt_tokens": response.usage.prompt_tokens,
                           "completion_tokens": response.usage.completion_tokens}}
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(saved, ensure_ascii=False, indent=1), encoding="utf-8")
        os.replace(temporary, path)  # a run stopped mid-write never leaves half a reply behind
        return reply

    def summary(self) -> str:
        usage = self.usage
        cost = usage.cost(self.model)
        price = f" On Groq's paid plan that would cost about ${cost:.2f}." if cost is not None else ""
        return (f"Teacher ({self.model}): {usage.calls} requests to Groq and {usage.cached} answered from saved "
                f"replies; {usage.prompt_tokens:,} tokens in, {usage.completion_tokens:,} out.{price}")

    # ----------------------------------------------------------------- talking to Groq
    def _client_or_new(self):
        if self._client is None:
            import groq
            from dotenv import find_dotenv, load_dotenv

            load_dotenv(find_dotenv(usecwd=True))  # the repo's .env, without overriding the environment
            key = os.environ.get("GROQ_API_KEY", "").strip()
            if not key:
                raise TeacherError("no Groq API key: put GROQ_API_KEY=<your key> in the repo's .env file "
                                   "(copy .env.example)")
            self._client = groq.Groq(api_key=key, max_retries=0, timeout=180)
        return self._client

    def _send(self, request: dict):
        import groq

        client = self._client_or_new()
        connection_tries = rate_limit_tries = 0
        while True:
            try:
                response = client.chat.completions.create(**request)
                self.usage.calls += 1
                self.usage.prompt_tokens += response.usage.prompt_tokens
                self.usage.completion_tokens += response.usage.completion_tokens
                return response
            except groq.RateLimitError as err:
                wait = _wait_from(err)
                rate_limit_tries += 1
                if wait > self.max_wait_s or rate_limit_tries >= RATE_LIMIT_TRIES:
                    raise TeacherLimit(f"Groq's rate limit asks for a wait of {_duration(wait)}, which usually means "
                                       f"today's allowance is used up. Everything so far is saved: run the same "
                                       f"command again later and it carries on from here.") from None
                print(f"Groq's rate limit: waiting {_duration(wait)}...", flush=True)
                self._sleep(wait + 1)
                self.usage.waited_s += wait + 1
            except groq.APIConnectionError as err:  # includes timeouts
                connection_tries += 1
                if connection_tries >= CONNECTION_TRIES:
                    raise TeacherError(f"couldn't reach Groq after {connection_tries} tries ({err}); "
                                       f"check the internet connection and run again") from None
                self._sleep(2.0**connection_tries)
            except groq.InternalServerError as err:
                connection_tries += 1
                if connection_tries >= CONNECTION_TRIES:
                    raise TeacherError(f"Groq kept failing ({err.status_code}); try again later") from None
                self._sleep(2.0**connection_tries)
            except groq.AuthenticationError:
                raise TeacherError("Groq rejected the API key; check GROQ_API_KEY in the repo's .env file") from None
            except groq.BadRequestError as err:
                if _error_code(err) == "json_validate_failed":
                    raise TeacherBadReply(f"the teacher's reply didn't come out as JSON of the requested shape, "
                                          f"usually because it used up max_completion_tokens "
                                          f"({self.max_completion_tokens}) thinking") from None
                raise TeacherError(f"Groq refused the request: {err}") from None
            except groq.APIStatusError as err:
                if err.status_code == 413:
                    raise TeacherError("the request is bigger than Groq's per-minute token limit allows; ask for "
                                       "less per request or lower max_completion_tokens") from None
                raise TeacherError(f"Groq refused the request ({err.status_code}): {err}") from None
