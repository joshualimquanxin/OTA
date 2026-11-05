"""The teacher: a large model on Groq that drafts training data (owner: M).

Doc 04 §7 names Groq's ``openai/gpt-oss-120b``, the model the course labs use. It is
an open model under the Apache 2.0 licence, which puts no limits on training other
models with what it writes.

Every reply is saved in the cache folder, under a name made from everything that
shapes it (model, settings, messages and seed). Running a command again costs
nothing for the parts already done, so a run stopped by a rate limit carries on
where it left off.

Replies are JSON in a given shape: Groq's strict mode generates them against the
schema. A reply that comes back without usable content (cut off, ended in a provider
error, or empty after the teacher's reasoning) is a bad reply: nothing is saved, and the
caller asks again with another seed. When Groq says to wait (HTTP 429) the teacher waits
and tries again, unless the wait is long, which means the day's allowance is used
up; then it stops and says to run the command again later.

Requests go to Groq's own API (``provider: groq``, key GROQ_API_KEY) or through
OpenRouter (``provider: openrouter``, key OPEN_ROUTER_KEY), which sends them to
Groq and nowhere else: the same model on the same servers, at Groq's paid price,
while Groq's own paid plan can't be bought (project log row 49). The route isn't
part of a saved reply's name, so replies saved from either are used by both. The
key comes from the environment, or from the repo's .env file.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

DEFAULT_MODEL = "openai/gpt-oss-120b"
# US$ per million tokens in and out on Groq's paid plan (checked 24 Oct 2026), which is also
# what OpenRouter charges for its Groq route (checked 28 Oct 2026). Groq's free plan costs
# nothing but allows about 200,000 tokens a day.
PRICES = {"openai/gpt-oss-120b": (0.15, 0.60), "openai/gpt-oss-20b": (0.075, 0.30),
          # the judge, Llama 3.3 70B, on OpenRouter's Groq route (checked 5 Nov 2026)
          "meta-llama/llama-3.3-70b-instruct": (0.59, 0.79)}
# Settings that only cap a reply's length, left out of a saved reply's name: a reply that
# finished within one limit is just as good under a higher one.
LENGTH_LIMITS = ("max_completion_tokens", "max_tokens")
CONNECTION_TRIES = 4
RATE_LIMIT_TRIES = 30
PROVIDERS = {"groq": "Groq", "openrouter": "OpenRouter"}
OPENROUTER_URL = "https://openrouter.ai/api/v1"
# Groq only: no other provider may answer, and Groq must support every setting a request sends.
OPENROUTER_ROUTE = {"provider": {"order": ["groq"], "allow_fallbacks": False, "require_parameters": True}}


class TeacherError(RuntimeError):
    """The teacher can't carry on; the message says why and what to do."""


class TeacherLimit(TeacherError):
    """Groq's rate limit asks for a longer wait than we're willing to sit through."""


class TeacherBadReply(TeacherError):
    """One reply came back unusable (cut off, empty, ended in an error, or not JSON of the
    right shape). Asking again, with another seed, usually works; nothing is saved."""


def _error_note(error) -> str:
    """OpenRouter's error object as ", error 502: Provider returned error"; "" when there is none."""
    if not error:
        return ""
    if isinstance(error, dict):
        code, message = error.get("code"), error.get("message")
    else:
        code, message = getattr(error, "code", None), getattr(error, "message", str(error))
    return f", error {code}: {message}" if code is not None else f", error: {message}"


def _failed_json(err) -> bool:
    """Whether a refused request is Groq's json_validate_failed, sent as it is or passed on
    inside OpenRouter's error."""
    return "json_validate_failed" in str(err.body)


@dataclass
class Usage:
    calls: int = 0  # requests sent to Groq (or through OpenRouter)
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
    """Asks the teacher model for JSON, keeping every reply on disk. Safe to ask from several
    threads at once."""

    def __init__(self, cache_dir: str | os.PathLike[str], *, model: str = DEFAULT_MODEL,
                 reasoning_effort: str = "medium", temperature: float = 1.0, max_completion_tokens: int = 4096,
                 max_wait_s: float = 300.0, provider: str = "groq", client=None,
                 sleep: Callable[[float], None] = time.sleep) -> None:
        if provider not in PROVIDERS:
            raise TeacherError(f"the teacher's provider must be groq or openrouter, not {provider!r}")
        self.cache_dir = Path(cache_dir)
        self.model, self.reasoning_effort, self.temperature = model, reasoning_effort, temperature
        self.max_completion_tokens, self.max_wait_s = max_completion_tokens, max_wait_s
        self.provider, self.service = provider, PROVIDERS[provider]
        self._client, self._sleep = client, sleep
        self._lock = threading.Lock()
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
        return self._ask(request)[0]

    def cache_path(self, request: dict) -> Path:
        """Where the reply to ``request`` is saved: a hash of everything but the length limit."""
        shaping = {key: value for key, value in request.items() if key not in LENGTH_LIMITS}
        key = hashlib.sha256(json.dumps(shaping, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()
        return self.cache_dir / f"{key}.json"

    def _ask(self, request: dict) -> tuple[Any, dict]:
        """Send one request (or answer it from the saved replies) and return the reply's JSON and
        the saved record (``usage``, ``served_by`` when OpenRouter names it, ``cached``). The judge
        builds its own requests and sends them through here."""
        path = self.cache_path(request)
        if path.is_file():
            with self._lock:
                self.usage.cached += 1
            saved = json.loads(path.read_text(encoding="utf-8"))
            return saved["reply"], {**saved, "cached": True}

        response = self._send(request)
        reply, why = self._parse(response)
        if why is not None:
            print(f"{self.service}: the teacher's reply was unusable ({why}); nothing saved", flush=True)
            raise TeacherBadReply(f"the teacher's reply was unusable: {why}")
        usage = getattr(response, "usage", None)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        saved = {"time": datetime.now(timezone.utc).isoformat(timespec="seconds"), "request": request, "reply": reply,
                 "usage": {"prompt_tokens": getattr(usage, "prompt_tokens", None),
                           "completion_tokens": getattr(usage, "completion_tokens", None)}}
        served_by = getattr(response, "provider", None)  # OpenRouter names the provider that answered
        if served_by:
            saved["served_by"] = served_by
        temporary = path.with_suffix(f".{threading.get_ident()}.tmp")
        temporary.write_text(json.dumps(saved, ensure_ascii=False, indent=1), encoding="utf-8")
        os.replace(temporary, path)  # a run stopped mid-write never leaves half a reply behind
        return reply, {**saved, "cached": False}

    def _parse(self, response) -> tuple[Any, str | None]:
        """The reply's JSON and None, or None and why the reply can't be used. A usable reply has a
        choice that ended normally and content that is JSON. What else comes back: no choices at all
        (OpenRouter answers 200 with only an error object when the provider fails before the first
        token); finish_reason "error" with the error inside the choice and partial content or none
        (it failed later); "length" (cut off); or "stop" with no content, when gpt-oss ends after
        its reasoning without writing the final message (the first full SFT run died on one, 29 Oct).
        OpenRouter's extra fields are read when they are there."""
        choices = getattr(response, "choices", None)
        if not choices:
            return None, "no choices" + _error_note(getattr(response, "error", None))
        choice = choices[0]
        finish, native = choice.finish_reason, getattr(choice, "native_finish_reason", None)
        detail = (f"finish_reason {finish}" + (f" (native {native})" if native not in (None, finish) else "")
                  + _error_note(getattr(choice, "error", None)))
        if finish == "length":
            return None, (f"cut off at max_completion_tokens ({self.max_completion_tokens}); ask for less per "
                          f"request, or raise the limit")
        content = getattr(getattr(choice, "message", None), "content", None)
        if not isinstance(content, str):
            return None, f"no content, {detail}"
        if finish in ("error", "content_filter"):
            return None, f"partial content, {detail}"
        try:
            return json.loads(content), None
        except ValueError:
            return None, f"content that is not JSON, {detail}"

    def summary(self) -> str:
        usage = self.usage
        cost = usage.cost(self.model)
        plan = "On Groq's paid plan" if self.provider == "groq" else "At Groq's price, which OpenRouter charges,"
        price = f" {plan} that would cost about ${cost:.2f}." if cost is not None else ""
        return (f"Teacher ({self.model}): {usage.calls} requests to {self.service} and {usage.cached} answered from "
                f"saved replies; {usage.prompt_tokens:,} tokens in, {usage.completion_tokens:,} out.{price}")

    # ----------------------------------------------------------------- talking to Groq
    def _client_or_new(self):
        with self._lock:
            if self._client is None:
                from dotenv import find_dotenv, load_dotenv

                load_dotenv(find_dotenv(usecwd=True))  # the repo's .env, without overriding the environment
                name = "GROQ_API_KEY" if self.provider == "groq" else "OPEN_ROUTER_KEY"
                key = os.environ.get(name, "").strip()
                if not key:
                    raise TeacherError(f"no {self.service} API key: put {name}=<your key> in the repo's .env file "
                                       f"(copy .env.example)")
                if self.provider == "groq":
                    import groq

                    self._client = groq.Groq(api_key=key, max_retries=0, timeout=180)
                else:
                    import openai

                    self._client = openai.OpenAI(api_key=key, base_url=OPENROUTER_URL, max_retries=0, timeout=180)
            return self._client

    def _send(self, request: dict):
        if self.provider == "groq":
            import groq as errors
        else:
            import openai as errors  # the same error types as Groq's package

        client = self._client_or_new()
        route = {"extra_body": OPENROUTER_ROUTE} if self.provider == "openrouter" else {}
        service = self.service
        connection_tries = rate_limit_tries = 0
        while True:
            try:
                response = client.chat.completions.create(**request, **route)
                usage = getattr(response, "usage", None)  # a 200 that holds only an error object has none
                with self._lock:
                    self.usage.calls += 1
                    if usage:
                        self.usage.prompt_tokens += usage.prompt_tokens
                        self.usage.completion_tokens += usage.completion_tokens
                return response
            except errors.RateLimitError as err:
                wait = _wait_from(err)
                rate_limit_tries += 1
                if wait > self.max_wait_s or rate_limit_tries >= RATE_LIMIT_TRIES:
                    why = ", which usually means today's allowance is used up" if self.provider == "groq" else ""
                    raise TeacherLimit(f"{service}'s rate limit asks for a wait of {_duration(wait)}{why}. Everything "
                                       f"so far is saved: run the same command again later and it carries on from "
                                       f"here.") from None
                print(f"{service}'s rate limit: waiting {_duration(wait)}...", flush=True)
                self._sleep(wait + 1)
                with self._lock:
                    self.usage.waited_s += wait + 1
            except errors.APIConnectionError as err:  # includes timeouts
                connection_tries += 1
                if connection_tries >= CONNECTION_TRIES:
                    raise TeacherError(f"couldn't reach {service} after {connection_tries} tries ({err}); "
                                       f"check the internet connection and run again") from None
                self._sleep(2.0**connection_tries)
            except errors.InternalServerError as err:
                connection_tries += 1
                if connection_tries >= CONNECTION_TRIES:
                    raise TeacherError(f"{service} kept failing ({err.status_code}); try again later") from None
                self._sleep(2.0**connection_tries)
            except errors.AuthenticationError:
                if self.provider == "openrouter":
                    raise TeacherError("OpenRouter rejected the key; check OPEN_ROUTER_KEY in the repo's .env file. "
                                       "It must be an API key from openrouter.ai/settings/keys, not a provisioning "
                                       "(management) key, which can't run models") from None
                raise TeacherError("Groq rejected the API key; check GROQ_API_KEY in the repo's .env file") from None
            except errors.BadRequestError as err:
                if _failed_json(err):
                    raise TeacherBadReply(f"the teacher's reply didn't come out as JSON of the requested shape, "
                                          f"usually because it used up max_completion_tokens "
                                          f"({self.max_completion_tokens}) thinking") from None
                raise TeacherError(f"{service} refused the request: {err}") from None
            except errors.APIStatusError as err:
                if self.provider == "openrouter" and (err.status_code == 402 or (
                        err.status_code == 403 and "limit" in str(err).lower())):
                    raise TeacherError(f"OpenRouter says the credit is used up, or the key's spending limit is "
                                       f"reached ({err.status_code}). Add credit at openrouter.ai/settings/credits "
                                       f"or raise the key's limit at openrouter.ai/settings/keys. Everything so far is "
                                       f"saved: run the same command again and it carries on from here.") from None
                if err.status_code == 413:
                    raise TeacherError(f"the request is bigger than {service}'s per-minute token limit allows; ask "
                                       f"for less per request or lower max_completion_tokens") from None
                raise TeacherError(f"{service} refused the request ({err.status_code}): {err}") from None
