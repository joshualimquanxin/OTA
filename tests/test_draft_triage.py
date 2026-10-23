"""Triage drafts: a balanced plan of messages, one teacher request per batch, and a
CSV for the shared sheet."""
import csv
import json
import random
from collections import Counter

import pytest

from conftest import REPO, FakeGroq
from ota.training import draft_triage
from ota.training.teacher import Teacher

WORDS = ("ridge camp river trail fog ankle rain dusk path rock leech shelter ridge-line valley pass hut "
         "torch rope bottle stove tent map compass boots jacket glove helmet whistle radio phone").split()


def slots_in(request) -> tuple[str, list[dict]]:
    """The hazard and the slots a draft request asks for."""
    text = request["messages"][1]["content"]
    hazard = text.split("\n", 1)[0].removeprefix("Hazard: ")
    return hazard, json.loads(text[text.index("["):])


def distinct_messages(request, skip=()):
    """A reply with a different made-up message for every slot (except ``skip``)."""
    hazard, slots = slots_in(request)
    replies = []
    for slot in slots:
        if slot["slot"] in skip:
            continue
        rng = random.Random(f"{hazard}|{json.dumps(slot, sort_keys=True)}")
        replies.append({"slot": slot["slot"], "text": " ".join(rng.choice(WORDS) for _ in range(12))})
    return {"messages": replies}


def small_config(tmp_path, **changes):
    text = (f"per_label_per_hazard: 2\nbatch_size: 4\nhazards: [heat illness, snakebite]\n"
            f"out: {(tmp_path / 'drafts.csv').as_posix()}\ncache: {(tmp_path / 'cache').as_posix()}\n")
    text += "".join(f"{key}: {json.dumps(value)}\n" for key, value in changes.items())
    path = tmp_path / "triage.yaml"
    path.write_text(text, encoding="utf-8")
    return draft_triage.load_config(path)


def teacher_for(tmp_path, fake):
    return Teacher(tmp_path / "cache", client=fake, sleep=lambda seconds: None)


# --- the plan: which messages to ask for --------------------------------------------------------
def test_repo_config_plans_120_messages_per_label_spread_evenly():
    config = draft_triage.load_config(REPO / "configs" / "triage_drafts.yaml")
    slots = draft_triage.plan_slots(config)
    assert len(slots) == 480
    assert Counter(s.label for s in slots) == {label: 120 for label in draft_triage.LABELS}
    by_pair = Counter((s.hazard, s.label) for s in slots)
    assert set(by_pair.values()) == {10} and len(by_pair) == 48
    for (hazard, label), _ in by_pair.items():
        group = [s for s in slots if (s.hazard, s.label) == (hazard, label)]
        assert sum(s.borderline_with is not None for s in group) == 3  # 30% of 10
        assert sum(s.country is None for s in group) == 3  # 25% of 10 is 2.5, rounded up
    assert {s.style for s in slots} == set(config["styles"])
    assert {s.country for s in slots} == {None, "Malaysia", "Nepal", "Japan"}
    assert all(s.borderline_with in draft_triage.NEIGHBOURS[s.label] for s in slots if s.borderline_with)


def test_the_plan_is_the_same_every_time():
    config = draft_triage.load_config(REPO / "configs" / "triage_drafts.yaml")
    assert draft_triage.plan_slots(config) == draft_triage.plan_slots(config)


@pytest.mark.parametrize("line, problem", [
    ("hazard: [heat]", "unknown setting 'hazard'"),
    ("per_label_per_hazard: 0", "per_label_per_hazard"),
    ("borderline_share: 1.5", "borderline_share"),
    ("hazards: []", "hazards"),
    ("teacher: {model: x, effort: low}", "unknown setting 'teacher.effort'"),
])
def test_bad_setting_is_explained(tmp_path, line, problem):
    path = tmp_path / "triage.yaml"
    path.write_text(line + "\n", encoding="utf-8")
    with pytest.raises(draft_triage.ConfigError, match=problem):
        draft_triage.load_config(path)


# --- drafting -------------------------------------------------------------------------------------
def test_one_row_per_slot_with_a_label_for_the_teammate_to_correct(tmp_path):
    config = small_config(tmp_path)
    fake = FakeGroq(distinct_messages)
    rows, report = draft_triage.draft(config, teacher_for(tmp_path, fake))

    assert len(rows) == 16 and len(fake.requests) == 4  # 2 hazards x 4 labels x 2, four per request
    assert [row["id"] for row in rows] == [f"triage-{n:04d}" for n in range(1, 17)]
    assert all(row["label"] == row["draft_label"] for row in rows)
    assert Counter(row["draft_label"] for row in rows) == {label: 4 for label in draft_triage.LABELS}
    assert report["missing"] == report["duplicates"] == 0

    draft_triage.write_csv(config["out"], rows)
    with open(config["out"], encoding="utf-8", newline="") as handle:
        read_back = list(csv.DictReader(handle))
    assert list(read_back[0]) == draft_triage.COLUMNS
    assert read_back == [{key: str(value) for key, value in row.items()} for row in rows]


def test_each_request_carries_the_triage_definitions_and_its_slots(tmp_path):
    config = small_config(tmp_path)
    fake = FakeGroq(distinct_messages)
    draft_triage.draft(config, teacher_for(tmp_path, fake))
    system = fake.requests[0]["messages"][0]["content"]
    for label in draft_triage.LABELS:
        assert label in system
    assert "a life is in danger now" in system
    hazard, slots = slots_in(fake.requests[0])
    assert hazard in ("heat illness", "snakebite")
    assert set(slots[0]) == {"slot", "label", "country", "style", "borderline_with"}


def test_slots_the_teacher_missed_are_asked_for_again(tmp_path):
    config = small_config(tmp_path)

    def forgetful(request):  # leaves out slot 2 on the first try of every request
        return distinct_messages(request, skip=(2,) if request["seed"] == config["seed"] else ())

    fake = FakeGroq(forgetful)
    rows, report = draft_triage.draft(config, teacher_for(tmp_path, fake))
    assert len(rows) == 16 and report["missing"] == 0
    assert len(fake.requests) == 8  # each of the 4 requests asked a second time


def test_slots_still_missing_after_a_second_try_are_counted(tmp_path):
    config = small_config(tmp_path)
    fake = FakeGroq(lambda request: distinct_messages(request, skip=(1,)))
    rows, report = draft_triage.draft(config, teacher_for(tmp_path, fake))
    assert len(rows) == 12 and report["missing"] == 4


def test_near_duplicate_messages_are_left_out(tmp_path):
    config = small_config(tmp_path)

    def repetitive(request):
        reply = distinct_messages(request)
        if slots_in(request)[0] == "snakebite":
            reply["messages"][0]["text"] = "Snake bit my friend's ankle ten minutes ago, what now?"
            reply["messages"][1]["text"] = "Snake bit my friends ankle ten minutes ago - what now??"
        return reply

    rows, report = draft_triage.draft(config, teacher_for(tmp_path, FakeGroq(repetitive)))
    # the same pair in each of snakebite's 2 requests: 4 copies of one message, so 3 left out
    assert report["duplicates"] == 3 and len(rows) == 13


def test_typesetting_characters_become_what_people_type(tmp_path):
    config = small_config(tmp_path)

    def typeset(request):
        reply = distinct_messages(request)
        reply["messages"][0]["text"] = ("Bitten 10" + chr(0x202F) + "minutes ago on a well" + chr(0x2011)
                                         + "marked trail," + chr(0x00A0) + "help")  # narrow, no-break
        return reply

    rows, _ = draft_triage.draft(config, teacher_for(tmp_path, FakeGroq(typeset)))
    assert rows[0]["message"] == "Bitten 10 minutes ago on a well-marked trail, help"


def test_the_command_writes_the_csv_and_says_what_to_do_next(tmp_path, monkeypatch, capsys):
    config = small_config(tmp_path)
    fake = FakeGroq(distinct_messages)
    monkeypatch.setattr(draft_triage, "Teacher", lambda cache, **settings: Teacher(cache, client=fake, **settings))
    assert draft_triage.main(["--config", str(tmp_path / "triage.yaml")]) == 0
    out = capsys.readouterr().out
    assert "Wrote 16 messages" in out and "triage" in out
    assert len(list(csv.DictReader(open(config["out"], encoding="utf-8", newline="")))) == 16


def test_the_command_stops_plainly_at_the_daily_limit(tmp_path, monkeypatch, capsys):
    import groq
    import httpx

    small_config(tmp_path)
    fake = FakeGroq(distinct_messages)
    response = httpx.Response(429, headers={"retry-after": "3600"}, request=httpx.Request("POST", "https://x.test"))
    fake.errors = [groq.RateLimitError("Rate limit reached on tokens per day", response=response, body=None)]
    monkeypatch.setattr(draft_triage, "Teacher", lambda cache, **settings: Teacher(cache, client=fake, **settings))
    assert draft_triage.main(["--config", str(tmp_path / "triage.yaml")]) == 1
    assert "run the same command again" in capsys.readouterr().err


def test_a_request_whose_reply_came_back_broken_is_asked_again(tmp_path):
    from test_teacher import json_validate_failed

    config = small_config(tmp_path)
    fake = FakeGroq(distinct_messages)
    fake.errors = [json_validate_failed()]  # the very first request
    rows, report = draft_triage.draft(config, teacher_for(tmp_path, fake))
    assert len(rows) == 16 and report["missing"] == 0
    assert len(fake.requests) == 5


def test_slots_still_broken_after_a_second_try_are_counted_and_drafting_carries_on(tmp_path):
    from test_teacher import json_validate_failed

    config = small_config(tmp_path)
    fake = FakeGroq(distinct_messages)
    fake.errors = [json_validate_failed(), json_validate_failed()]  # both tries of the first request
    rows, report = draft_triage.draft(config, teacher_for(tmp_path, fake))
    assert len(rows) == 12 and report["missing"] == 4


def test_the_command_says_to_run_again_when_slots_are_missing(tmp_path, monkeypatch, capsys):
    from test_teacher import json_validate_failed

    small_config(tmp_path)
    fake = FakeGroq(distinct_messages)
    fake.errors = [json_validate_failed(), json_validate_failed()]
    monkeypatch.setattr(draft_triage, "Teacher", lambda cache, **settings: Teacher(cache, client=fake, **settings))
    assert draft_triage.main(["--config", str(tmp_path / "triage.yaml")]) == 0
    out = capsys.readouterr().out
    assert "4 slots the teacher didn't fill" in out and "run the same command again" in out
