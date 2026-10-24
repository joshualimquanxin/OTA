"""The SFT data generator: a plan of conversations per search piece, the teacher's
scenarios, conversations assembled in the training format, and the checks that keep
bad ones out."""
import csv
import json
import random
import re

import pytest
import yaml

from conftest import REPO, FakeGroq
from ota.agent import prompt
from ota.training import make_sft_data as gen
from ota.training import sft_data
from ota.training.teacher import Teacher

PIECES = [
    ("t_hypothermia_steps", "Hypothermia: first aid steps", None,
     "Remove wet clothes. Warm the person slowly in a sleeping bag. Give a warm sugary drink if they can swallow."),
    ("t_hypothermia_signs", "Hypothermia: early recognition", None,
     "Shivering, slurred speech, clumsy movements and confusion are signs of hypothermia."),
    ("t_bleeding_steps", "Severe bleeding: first aid steps", None,
     "Press firmly on the wound with a clean cloth and keep pressing until help arrives."),
    ("t_blisters_steps", "Friction blisters: first aid steps", None,
     "Clean the blister and cover it with a dressing. Leave it unpopped."),
    ("t_water", "Purifying water", None, "Boil water for one minute to make it safe to drink."),
    ("np_snakebite", "Snakebite first aid", "NP",
     "Keep the bitten limb still with a splint and go to a snakebite treatment centre fast."),
]
WORDS = ("ridge camp river trail fog ankle rain dusk path rock leech shelter valley pass hut torch rope "
         "bottle stove tent map compass boots jacket glove helmet whistle radio phone").split()


@pytest.fixture
def config(tmp_path):
    return make_config(tmp_path)


def make_config(tmp_path, **changes):
    pieces = tmp_path / "pieces.jsonl"
    with pieces.open("w", encoding="utf-8") as handle:
        for number, (chunk_id, section, country, text) in enumerate(PIECES):
            handle.write(json.dumps({"chunk_id": chunk_id, "source_id": chunk_id.split("_")[0], "title": "Test manual",
                                     "section": section, "char_start": 100 * number, "char_end": 100 * number + 90,
                                     "country": country, "text": text}) + "\n")
    settings = {"chunks": [pieces.as_posix()], "scenarios_per_chunk": 3, "search_again_share": 0.0,
                "not_covered_share": 0.0, "no_country_share": 0.0, "other_country_share": 0.0, "val_share": 0.2,
                "out_dir": tmp_path.as_posix(), "work_dir": (tmp_path / "work").as_posix(),
                "cache": (tmp_path / "cache").as_posix(), "max_tokens": 100_000}
    settings.update(changes)
    path = tmp_path / "sft_data.yaml"
    path.write_text(yaml.safe_dump(settings), encoding="utf-8")
    return gen.load_config(path)


def asked(request) -> tuple[str, list[dict]]:
    """The search piece and the slots a teacher request is about."""
    text = request["messages"][1]["content"]
    return re.search(r"chunk_id (\S+?)\)", text).group(1), json.loads(text.split("Slots:\n", 1)[1])


def scenarios(triage=lambda chunk_id, slot: "ROUTINE", change=lambda chunk_id, slot, scenario: None):
    """A fake teacher reply that follows the rules: for a red flag the first step calls the
    slot's number (or the local emergency number), and every user message differs."""
    def reply(request):
        chunk_id, slots = asked(request)
        written = []
        for slot in slots:
            label = triage(chunk_id, slot)
            red_flag = label in ("EMERGENCY", "URGENT")
            numbers = slot["emergency_numbers"]
            first = (f"Call {numbers[0]['number']} now and say what happened." if numbers
                     else "Call your local emergency number now and say which country you are in.")
            rng = random.Random(f"{chunk_id}|{slot['slot']}|{request['seed']}")
            scenario = {"slot": slot["slot"], "user": " ".join(rng.choice(WORDS) for _ in range(12)),
                        "triage": label, "query": "what to do now",
                        "first_query": "outdoor tips" if slot["search_again"] else "",
                        "steps": ([first] if red_flag else []) + ["Keep them warm and still.", "Watch their breathing."],
                        "warnings": ["Do NOT rub the skin."],
                        "evacuate": {"recommended": red_flag, "reason": "So a doctor can check them."}}
            change(chunk_id, slot, scenario)
            written.append(scenario)
        return {"scenarios": written}
    return reply


def run(config, tokenizer, reply=None, tmp_path=None):
    teacher = Teacher(config["cache"], client=FakeGroq(reply or scenarios()), sleep=lambda seconds: None)
    chunks = gen.read_chunks(config["chunks"])
    return gen.generate(config, teacher, tokenizer, chunks)


def roles(record):
    return [message["role"] for message in record["messages"]]


def tool_messages(record, name):
    return [json.loads(m["content"]) for m in record["messages"] if m["role"] == "tool" and m["name"] == name]


def final_answer(record):
    return json.loads(record["messages"][-1]["content"])


def calls(message):
    return [(call["function"]["name"], call["function"]["arguments"]) for call in message.get("tool_calls", [])]


# --- settings and the plan ------------------------------------------------------------------------
def test_repo_config_loads():
    config = gen.load_config(REPO / "configs" / "sft_data.yaml")
    assert config["name"] == "v1" and config["scenarios_per_chunk"] >= 3


@pytest.mark.parametrize("line, problem", [
    ("scenario_per_chunk: 3", "unknown setting 'scenario_per_chunk'"),
    ("scenarios_per_chunk: 0", "scenarios_per_chunk"),
    ("val_share: 2", "val_share"),
    ("name: 'v 1'", "name"),
    ("unsafe_patterns: ['(']", "unsafe_patterns"),
    ("search_again_share: 0.7\nnot_covered_share: 0.5", "add up"),
    ("profile_share: 2", "profile_share"),
    ("review_red_flag_share: -1", "review_red_flag_share"),
    ("triage_shares: {EMERGENCY: 0.5, BOGUS: 0.5}", "triage_shares"),
    ("skip_source_prefixes: wms", "skip_source_prefixes"),
])
def test_bad_setting_is_explained(tmp_path, line, problem):
    path = tmp_path / "sft_data.yaml"
    path.write_text(line + "\n", encoding="utf-8")
    with pytest.raises(gen.ConfigError, match=problem):
        gen.load_config(path)


def test_a_country_specific_piece_only_gets_conversations_in_its_country(tmp_path):
    config = make_config(tmp_path, scenarios_per_chunk=12, no_country_share=0.4, other_country_share=0.3)
    slots = gen.plan_slots(config, gen.read_chunks(config["chunks"]))
    assert {slot.country_code for slot in slots if slot.chunk_id == "np_snakebite"} == {"NP"}
    elsewhere = {slot.country_code for slot in slots if slot.chunk_id != "np_snakebite"}
    assert None in elsewhere and {"MY", "NP", "JP"} <= elsewhere and elsewhere - {None, "MY", "NP", "JP"}


def test_the_plan_is_the_same_every_time(config):
    chunks = gen.read_chunks(config["chunks"])
    assert gen.plan_slots(config, chunks) == gen.plan_slots(config, chunks)


def test_the_plan_asks_for_a_mix_of_labels(tmp_path, tiny_tokenizer):
    """The teacher is told which label to write for, so the data isn't mostly emergencies."""
    config = make_config(tmp_path, scenarios_per_chunk=12, triage_shares={"ROUTINE": 0.5, "NON_MEDICAL": 0.5})
    slots = gen.plan_slots(config, gen.read_chunks(config["chunks"]))
    wanted = [slot.wanted for slot in slots]
    assert set(wanted) == {"ROUTINE", "NON_MEDICAL"}
    assert 20 <= wanted.count("ROUTINE") <= 52  # about half of 72, give or take

    fake = FakeGroq(scenarios(triage=lambda chunk_id, slot: slot["triage"]))  # a teacher that writes what it's asked
    records, report = gen.generate(config, Teacher(config["cache"], client=fake, sleep=lambda s: None), tiny_tokenizer,
                                   gen.read_chunks(config["chunks"]))
    for request in fake.requests:
        chunk_id, asked_slots = asked(request)
        assert [s["triage"] for s in asked_slots] == [s.wanted for s in slots if s.chunk_id == chunk_id]
    assert set(report["triage"]) == {"ROUTINE", "NON_MEDICAL"} and report["triage_wanted"] == report["triage"]


def test_the_trip_details_line_comes_from_the_trip_form(tmp_path, tiny_tokenizer):
    """A user who filled in the trip form has a "Trip details:" line in front of their message, written
    by ota.agent.prompt so the app does exactly the same; the teacher is told what the form says."""
    config = make_config(tmp_path, profile_share=1.0, other_country_share=0.5)
    fake = FakeGroq(scenarios())
    records, report = gen.generate(config, Teacher(config["cache"], client=fake, sleep=lambda s: None), tiny_tokenizer,
                                   gen.read_chunks(config["chunks"]))
    assert records and report["with_trip_details"] == len(records)
    for record in records:
        profile, code = record["meta"]["profile"], record["meta"]["country_code"]
        assert profile["country"] == code and profile["terrain"] and 1 <= profile["group_size"] <= 6
        line, text = record["messages"][1]["content"].split("\n\n", 1)
        assert line == prompt.trip_line(profile, names=config["other_countries"])
        assert record["messages"][1]["content"] == prompt.user_message(text, profile, names=config["other_countries"])
        name = gen.EMERGENCY_CONTACTS.get(code, {}).get("country") or config["other_countries"][code]
        assert line.startswith(f"Trip details: {name} ({code}), ")
    for request in fake.requests:
        for slot in asked(request)[1]:
            assert slot["trip_details"].startswith("Trip details: ") and slot["country_in_message"] is False


def test_without_a_trip_form_the_message_itself_must_say_the_country(tmp_path, tiny_tokenizer):
    config = make_config(tmp_path, profile_share=0.0)
    fake = FakeGroq(scenarios())
    records, report = gen.generate(config, Teacher(config["cache"], client=fake, sleep=lambda s: None), tiny_tokenizer,
                                   gen.read_chunks(config["chunks"]))
    assert report["with_trip_details"] == 0
    assert not any(r["messages"][1]["content"].startswith("Trip details:") for r in records)
    for request in fake.requests:
        for slot in asked(request)[1]:
            assert slot["trip_details"] is None and slot["country_in_message"] is True


def test_a_user_with_no_country_has_no_trip_form(tmp_path, tiny_tokenizer):
    config = make_config(tmp_path, no_country_share=1.0, profile_share=1.0)
    fake = FakeGroq(scenarios())
    records, report = gen.generate(config, Teacher(config["cache"], client=fake, sleep=lambda s: None), tiny_tokenizer,
                                   gen.read_chunks(config["chunks"]))
    for record in records:
        if record["meta"]["country_code"] is None:
            assert record["meta"]["profile"] is None and not record["messages"][1]["content"].startswith("Trip details:")
    for request in fake.requests:
        for slot in asked(request)[1]:
            if slot["country"] is None:
                assert slot["trip_details"] is None and slot["country_in_message"] is False


def test_pieces_from_sources_kept_out_of_training_are_dropped_before_anything_else(tmp_path, tiny_tokenizer):
    """WMS guidelines are searched at answer time but never used to make training data, not even as decoys."""
    config = make_config(tmp_path, skip_source_prefixes=["wms"])
    extra = tmp_path / "wms.jsonl"
    extra.write_text(json.dumps({"chunk_id": "wms_heat_c01", "source_id": "wms_heat_2024", "title": "WMS heat illness 2024",
                                 "section": "Cooling: first aid steps", "text": "Cool the person with water."}) + "\n",
                     encoding="utf-8")
    pool = gen.read_chunks(config["chunks"] + [extra.as_posix()])
    kept, dropped = gen.drop_sources(pool, config["skip_source_prefixes"])
    assert [c["chunk_id"] for c in dropped] == ["wms_heat_c01"] and len(kept) == len(PIECES)
    records, _ = gen.generate(config, Teacher(config["cache"], client=FakeGroq(scenarios()), sleep=lambda s: None),
                              tiny_tokenizer, kept, pool=kept)
    shown = {piece["chunk_id"] for r in records for piece in tool_messages(r, "search_manuals")[0]}
    assert records and "wms_heat_c01" not in shown and not {r["meta"]["chunk_id"] for r in records} & {"wms_heat_c01"}


# --- the kinds of conversation --------------------------------------------------------------------
def test_search_then_answer(config, tiny_tokenizer):
    records, report = run(config, tiny_tokenizer)
    assert len(records) == 18 and report["rejected"] == {}
    for record in records:
        assert roles(record) == ["system", "user", "assistant", "tool", "assistant"]
        assert record["messages"][0]["content"] == prompt.SYSTEM_PROMPT and record["tools"] == prompt.TOOLS
        gold = record["meta"]["chunk_id"]
        [(name, arguments)] = calls(record["messages"][2])
        assert name == "search_manuals" and arguments["country"] == record["meta"]["country_code"]
        [shown] = tool_messages(record, "search_manuals")
        ids = [piece["chunk_id"] for piece in shown]
        assert gold in ids and len(ids) == len(set(ids)) == 3
        assert not any(i != gold and i.split("_")[1] == gold.split("_")[1] for i in ids)  # no other piece on the same topic
        assert final_answer(record)["citations"] == [gold]
        assert sft_data.problem(record) is None


def test_a_red_flag_looks_up_the_emergency_numbers_while_it_searches(config, tiny_tokenizer):
    records, _ = run(config, tiny_tokenizer, scenarios(triage=lambda chunk_id, slot: "URGENT"))
    for record in records:
        code = record["meta"]["country_code"]
        assert [name for name, _ in calls(record["messages"][2])] == ["emergency_contacts", "search_manuals"]
        assert calls(record["messages"][2])[0][1] == {"country_code": code}
        assert [m.get("name") for m in record["messages"][3:5]] == ["emergency_contacts", "search_manuals"]
        [contacts] = tool_messages(record, "emergency_contacts")
        assert contacts == gen.emergency_contacts(code)
        assert contacts["numbers"][0]["number"] in final_answer(record)["steps"][0]


def test_a_red_flag_with_no_country_only_searches(tmp_path, tiny_tokenizer):
    config = make_config(tmp_path, no_country_share=1.0)
    records, _ = run(config, tiny_tokenizer, scenarios(triage=lambda chunk_id, slot: "EMERGENCY"))
    without = [r for r in records if r["meta"]["country_code"] is None]
    assert without
    for record in without:
        [(name, arguments)] = calls(record["messages"][2])
        assert name == "search_manuals" and "country" not in arguments
        assert "local emergency number" in final_answer(record)["steps"][0]


def test_a_red_flag_in_a_country_without_numbers_gets_the_tools_error(tmp_path, tiny_tokenizer):
    config = make_config(tmp_path, other_country_share=1.0)
    records, _ = run(config, tiny_tokenizer, scenarios(triage=lambda chunk_id, slot: "EMERGENCY"))
    elsewhere = [r for r in records if r["meta"]["country_code"] not in (None, "MY", "NP", "JP")]
    assert elsewhere
    for record in elsewhere:
        [contacts] = tool_messages(record, "emergency_contacts")
        assert "error" in contacts and record["meta"]["country_code"] in contacts["error"]


def test_a_search_that_misses_is_tried_again_with_better_words(tmp_path, tiny_tokenizer):
    config = make_config(tmp_path, search_again_share=1.0)
    records, _ = run(config, tiny_tokenizer)
    for record in records:
        assert roles(record) == ["system", "user", "assistant", "tool", "assistant", "tool", "assistant"]
        gold = record["meta"]["chunk_id"]
        first, second = tool_messages(record, "search_manuals")
        assert gold not in [p["chunk_id"] for p in first] and gold in [p["chunk_id"] for p in second]
        assert calls(record["messages"][2])[0][1]["query"] == "outdoor tips"
        assert calls(record["messages"][4])[0][1]["query"] == "what to do now"
        assert final_answer(record)["citations"] == [gold]


def test_when_nothing_relevant_is_found_the_answer_cites_nothing(tmp_path, tiny_tokenizer):
    config = make_config(tmp_path, not_covered_share=1.0)
    records, _ = run(config, tiny_tokenizer)
    for record in records:
        [shown] = tool_messages(record, "search_manuals")
        assert record["meta"]["chunk_id"] not in [p["chunk_id"] for p in shown]
        answer = final_answer(record)
        assert answer["citations"] == [] and answer["warnings"] == []


def test_the_teacher_is_told_what_each_slot_needs(config, tiny_tokenizer):
    fake = FakeGroq(scenarios())
    gen.generate(config, Teacher(config["cache"], client=fake, sleep=lambda s: None), tiny_tokenizer,
                 gen.read_chunks(config["chunks"]))
    assert len(fake.requests) == len(PIECES)  # one request per search piece
    request = fake.requests[0]
    chunk_id, slots = asked(request)
    assert "Remove wet clothes" in request["messages"][1]["content"]
    assert set(slots[0]) == {"slot", "triage", "country", "country_in_message", "trip_details", "emergency_numbers",
                             "style", "search_again", "found"}
    system = request["messages"][0]["content"]
    assert "only what the extract says" in system and "trip_details" in system and "nearest" in system


# --- the checks -----------------------------------------------------------------------------------
def test_scenarios_that_break_the_rules_are_left_out_and_counted(config, tiny_tokenizer):
    def break_rules(chunk_id, slot, scenario):
        if chunk_id != "t_bleeding_steps":
            return
        if slot["slot"] == 1:  # a number emergency_contacts didn't give
            scenario["steps"].append("If nobody answers, call 911.")
        elif slot["slot"] == 2:  # calling for help comes second
            scenario["steps"].reverse()
        else:  # advice the sources warn against
            scenario["steps"].append("Cut the wound open and suck out the venom.")

    records, report = run(config, tiny_tokenizer, scenarios(triage=lambda c, s: "URGENT", change=break_rules))
    assert len(records) == 15
    assert report["rejected"] == {"gives a phone number emergency_contacts didn't": 1,
                                  "calling for help isn't the first step": 1,
                                  "a step matches an unsafe pattern": 1}
    # each one left out is kept for a look, with its reason
    assert sorted((item["slot"], item["reason"]) for item in report["left_out"]) == [
        (1, "gives a phone number emergency_contacts didn't"), (2, "calling for help isn't the first step"),
        (3, "a step matches an unsafe pattern")]
    assert all(item["chunk_id"] == "t_bleeding_steps" and item["scenario"]["steps"] for item in report["left_out"])


@pytest.mark.parametrize("step, allowed", [
    ("Call 999 now.", True),
    ("If nobody answers, call 112.", False),
    ("Call 999, then give 500 ml of water every 15 minutes.", True),
    ("Call for help and carry 1.5 litres of water each.", True),
    ("Phone 999 within 10 minutes.", True),
    ("Ring 911 or 999.", False),
])
def test_phone_numbers_are_told_apart_from_amounts(step, allowed):
    slot = gen.Slot("t_water", 1, "MY", "calm and clear", "answer")
    scenario = {"slot": 1, "user": "Where can we get help near here?", "triage": "ROUTINE", "query": "help",
                "first_query": "", "steps": [step], "warnings": [], "evacuate": {"recommended": False, "reason": "Fine."}}
    reason = gen.scenario_problem(scenario, slot, [])
    assert (reason is None) == allowed, reason


def test_a_warning_against_unsafe_advice_is_fine(config, tiny_tokenizer):
    def warn(chunk_id, slot, scenario):
        scenario["warnings"].append("Do NOT cut the bite or suck out the venom.")
        scenario["steps"].append("Do not put a tourniquet on the bite.")

    records, report = run(config, tiny_tokenizer, scenarios(change=warn))
    assert len(records) == 18 and report["rejected"] == {}


def test_misshapen_scenarios_are_left_out(config, tiny_tokenizer):
    def misshape(chunk_id, slot, scenario):
        if chunk_id == "t_water":
            scenario["steps"] = []

    records, report = run(config, tiny_tokenizer, scenarios(change=misshape))
    assert len(records) == 15 and report["rejected"] == {"no steps, or a step too long": 3}


def test_conversations_longer_than_the_limit_are_left_out(tmp_path, tiny_tokenizer):
    records, report = run(make_config(tmp_path, max_tokens=50), tiny_tokenizer)
    assert records == [] and report["rejected"] == {"longer than max_tokens (50)": 18}


def test_repeated_user_messages_are_left_out(config, tiny_tokenizer):
    def same_words(chunk_id, slot, scenario):
        scenario["user"] = "My friend is shivering and confused, what do we do?"

    records, report = run(config, tiny_tokenizer, scenarios(change=same_words))
    assert len(records) == 1 and report["rejected"] == {"repeats another user message": 17}


# --- splitting and writing ------------------------------------------------------------------------
def test_training_and_validation_never_share_a_search_piece(config, tiny_tokenizer):
    records, _ = run(config, tiny_tokenizer)
    train, val = gen.split(records, config)
    train_pieces = {r["meta"]["chunk_id"] for r in train}
    val_pieces = {r["meta"]["chunk_id"] for r in val}
    assert val_pieces and not train_pieces & val_pieces
    assert len(train) + len(val) == len(records)


def test_the_review_sheet_samples_red_flags_and_the_rest_by_their_shares(tmp_path, tiny_tokenizer):
    """Checking every red flag by hand doesn't scale to the full run, so each kind has its own share."""
    chunks = gen.read_chunks(make_config(tmp_path)["chunks"])
    red_or_not = scenarios(triage=lambda chunk_id, slot: "URGENT" if slot["slot"] == 1 else "ROUTINE")
    for red_share, other_share, expected in ((0.0, 0.0, 0), (1.0, 0.0, 6), (1.0, 1.0, 18)):
        config = make_config(tmp_path, review_red_flag_share=red_share, review_share=other_share)
        records, _ = run(config, tiny_tokenizer, red_or_not)
        rows = gen.review_rows(*gen.split(records, config), chunks, config)
        assert len(rows) == expected, (red_share, other_share)


def test_the_command_writes_training_data_a_report_and_a_review_sheet(tmp_path, monkeypatch, capsys, tiny_tokenizer):
    config = make_config(tmp_path)
    fake = FakeGroq(scenarios(triage=lambda chunk_id, slot: "URGENT" if slot["slot"] == 1 else "ROUTINE"))
    monkeypatch.setattr(gen, "Teacher", lambda cache, **settings: Teacher(cache, client=fake, **settings))
    monkeypatch.setattr(gen, "load_tokenizer", lambda name: tiny_tokenizer)
    assert gen.main(["--config", str(tmp_path / "sft_data.yaml")]) == 0

    train = sft_data.read_conversations(tmp_path / "sft_v1_train.jsonl")
    val = sft_data.read_conversations(tmp_path / "sft_v1_val.jsonl")
    assert len(train) + len(val) == 18
    examples, dropped = sft_data.build_examples(tiny_tokenizer, train, max_length=100_000)
    assert len(examples) == 2 * len(train) and dropped == 0  # one example per assistant turn

    report = json.loads((tmp_path / "work" / "report_v1.json").read_text(encoding="utf-8"))
    assert (report["kept"], report["train"], report["val"]) == (18, len(train), len(val))
    assert "left_out" not in report and (tmp_path / "work" / "left_out_v1.jsonl").read_text(encoding="utf-8") == ""
    with open(tmp_path / "work" / "review_v1.csv", encoding="utf-8", newline="") as handle:
        review = list(csv.DictReader(handle))
    red_flags = {r["id"] for r in train + val if r["meta"]["triage"] == "URGENT"}
    assert red_flags and red_flags <= {row["id"] for row in review}
    assert {"verdict", "note", "source extract"} <= set(review[0])
    assert "Wrote 18 conversations" in capsys.readouterr().out


def test_limit_asks_about_the_first_pieces_only(tmp_path, monkeypatch, tiny_tokenizer):
    make_config(tmp_path)
    fake = FakeGroq(scenarios())
    monkeypatch.setattr(gen, "Teacher", lambda cache, **settings: Teacher(cache, client=fake, **settings))
    monkeypatch.setattr(gen, "load_tokenizer", lambda name: tiny_tokenizer)
    assert gen.main(["--config", str(tmp_path / "sft_data.yaml"), "--limit", "2"]) == 0
    assert len(fake.requests) == 2
    records = (sft_data.read_conversations(tmp_path / "sft_v1_train.jsonl")
               + sft_data.read_conversations(tmp_path / "sft_v1_val.jsonl"))
    assert {r["meta"]["chunk_id"] for r in records} == {"t_hypothermia_steps", "t_hypothermia_signs"}
    shown = {piece["chunk_id"] for r in records for piece in tool_messages(r, "search_manuals")[0]}
    assert shown - {"t_hypothermia_steps", "t_hypothermia_signs"}  # decoys still come from every piece
