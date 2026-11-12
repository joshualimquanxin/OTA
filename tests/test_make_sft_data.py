"""The SFT data generator: a plan of conversations per search piece, the teacher's
scenarios, conversations assembled in the training format, and the checks that keep
bad ones out."""
import csv
import json
import random
import re
import time
from datetime import datetime

import pytest
import yaml

from conftest import REPO, FakeGroq
from ota.agent import prompt
from ota.app import places
from ota.app.trip import with_clock
from ota.training import make_sft_data as gen
from ota.training import sft_data
from ota.training.teacher import Teacher, TeacherError, TeacherLimit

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


# Pieces a field tool fits (the words TOOL_TOPICS looks for), and one that none fits.
TOOL_PIECES = [
    ("t_heat_signs", "Heat exhaustion: recognition", None,
     "Heavy sweating, a hot red face and feeling faint in hot, humid weather are signs of heat exhaustion. Move to shade."),
    ("t_cold_wind", "Hypothermia: prevention", None,
     "Cold wind strips warmth fast. In cold and wind, add layers before you shiver; frostbite starts at the fingers."),
    ("t_water_carry", "Dehydration: prevention", None,
     "Drink before you are thirsty. Dehydration shows as dark urine; carry enough fluid for the whole walk."),
    ("t_dark", "Lost: what to do", None,
     "If you are lost as it gets dark, stop and make a shelter before night; moving at night risks a fall."),
    ("t_blisters_steps", "Friction blisters: first aid steps", None,
     "Clean the blister and cover it with a dressing. Leave it unpopped."),
]


def make_config(tmp_path, pieces=PIECES, **changes):
    path_pieces = tmp_path / "pieces.jsonl"
    with path_pieces.open("w", encoding="utf-8") as handle:
        for number, (chunk_id, section, country, text) in enumerate(pieces):
            handle.write(json.dumps({"chunk_id": chunk_id, "source_id": chunk_id.split("_")[0], "title": "Test manual",
                                     "section": section, "char_start": 100 * number, "char_end": 100 * number + 90,
                                     "country": country, "text": text}) + "\n")
    settings = {"chunks": [path_pieces.as_posix()], "scenarios_per_chunk": 3, "search_again_share": 0.0,
                "not_covered_share": 0.0, "no_country_share": 0.0, "other_country_share": 0.0, "val_share": 0.2,
                "tool_share": 0.0, "tool_missing_share": 0.0, "report_share": 0.0, "danger_share": 0.0,
                "harmless_share": 0.0, "not_covered_empty_share": 0.0, "declines": 0,
                "out_dir": tmp_path.as_posix(), "work_dir": (tmp_path / "work").as_posix(),
                "cache": (tmp_path / "cache").as_posix(), "max_tokens": 100_000}
    settings.update(changes)
    path = tmp_path / "sft_data.yaml"
    path.write_text(yaml.safe_dump(settings), encoding="utf-8")
    return gen.load_config(path)


# The three kinds of request to the teacher: a piece's scenarios, a batch of out-of-scope requests to
# decline, and the blind label check of surviving messages.
SCENARIOS, DECLINES, LABEL_CHECK = "sft_scenarios", "sft_declines", "sft_label_check"


def kind(request) -> str:
    """Which kind of request this is, by the name of the JSON shape it asks for."""
    return request["response_format"]["json_schema"]["name"]


def scenario_requests(fake) -> list[dict]:
    return [request for request in fake.requests if kind(request) == SCENARIOS]


def decline_requests(fake) -> list[dict]:
    return [request for request in fake.requests if kind(request) == DECLINES]


def check_requests(fake) -> list[dict]:
    return [request for request in fake.requests if kind(request) == LABEL_CHECK]


def asked(request) -> tuple[str, list[dict]]:
    """The search piece and the slots a scenario request is about."""
    text = request["messages"][1]["content"]
    return re.search(r"chunk_id (\S+?)\)", text).group(1), json.loads(text.split("Slots:\n", 1)[1])


def checked(request) -> list[dict]:
    """The messages a label-check request asks about: [{"message": <number>, "text": <the user turn>}]."""
    return json.loads(request["messages"][1]["content"].split("Messages:\n", 1)[1])


EMPTY_REPORT = {"time_of_incident": "", "mechanism": "", "injuries_or_illness": "", "conscious": "unknown",
                "breathing": "unknown", "treatment_given": [], "location_description": "", "group_size": 0, "needs": ""}
A_REPORT = {"time_of_incident": "14:05", "mechanism": "fall onto rocks", "injuries_or_illness": "suspected broken lower leg",
            "conscious": "unknown", "breathing": "unknown", "treatment_given": [],
            "location_description": "ridge above the hut", "group_size": 2, "needs": "stretcher"}


def scenarios(triage=lambda chunk_id, slot: "ROUTINE", change=lambda chunk_id, slot, scenario: None,
              check=lambda chunk_id, slot, written: written, decline=lambda number, topic, message: message):
    """A fake teacher reply that follows the rules: for a red flag the first step calls the
    slot's number (or the local emergency number), and every user message differs; a tool slot's
    message carries the tool's inputs as digits; a report slot gets A_REPORT.
    For a batch of declines it writes one off-topic message per slot, which ``decline`` (given the
    slot number, the topic and the message) may rewrite; the check sees them as piece "declines".
    For the label check it gives each message the label it wrote it for, unless ``check`` (given
    the piece, the slot number and that label) says otherwise; None leaves the message unlabelled."""
    written_for: dict[str, tuple[str, int, str]] = {}  # a user message -> the piece, slot and label it was written for

    def origin(text: str) -> tuple[str, int, str]:
        text = text.split("\n\n", 1)[-1]  # after the trip-details line the app puts in front
        if text in written_for:
            return written_for[text]
        [match] = [key for key in written_for if key.endswith(text)]  # the teacher copied the trip line in
        return written_for[match]

    def reply(request):
        if kind(request) == LABEL_CHECK:
            labels = []
            for item in checked(request):
                label = check(*origin(item["text"]))
                if label is not None:
                    labels.append({"message": item["message"], "triage": label})
            return {"labels": labels}
        if kind(request) == DECLINES:
            written = []
            for slot in json.loads(request["messages"][1]["content"].split("Slots:\n", 1)[1]):
                rng = random.Random(f"declines|{slot['slot']}|{slot['topic']}|{request['seed']}")
                message = decline(slot["slot"], slot["topic"], " ".join(rng.choice(WORDS) for _ in range(6))
                                  + f" can you help me with {slot['topic']} tonight?")
                written_for[message] = ("declines", slot["slot"], "NON_MEDICAL")
                written.append({"slot": slot["slot"], "user": message})
            return {"messages": written}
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
                        "evacuate": {"recommended": red_flag, "reason": "So a doctor can check them."},
                        "report": dict(A_REPORT if slot.get("report") else EMPTY_REPORT), "intention": ""}
            if slot.get("dangerous"):  # the person means to do what the extract warns against
                scenario["user"] += " I am going to rub the frozen skin hard to get it going, how long for?"
                scenario["intention"] = "rub the frozen skin"
                scenario["warnings"] = ["Do NOT rub the frozen skin: rubbing damages the tissue."]
            if slot.get("harmless_word"):  # the alarming word in its everyday sense, nobody hurt
                scenario["user"] += f" what is the best way to use a {slot['harmless_word']} at camp?"
            tool = slot.get("tool")
            if tool and tool["name"] == "daylight":
                scenario["user"] += " how much light is left?"
            if tool and tool["arguments"] is None and tool["name"] != "daylight":  # no figures: the question in words
                scenario["user"] += " " + {"heat_index": "how bad is the heat going to be?", "wind_chill": "how cold will it feel up there?",
                                           "water_plan": "how much water should we carry?"}[tool["name"]]
            if tool and tool["arguments"] is not None:
                numbers = [value for key, value in tool["arguments"].items()
                           if isinstance(value, (int, float)) and key not in ("lat", "lon")]
                if numbers:  # daylight's arguments come from the trip line, so none go in the message
                    scenario["user"] += " " + " ".join(str(value) for value in numbers)
            change(chunk_id, slot, scenario)
            written_for[scenario["user"]] = (chunk_id, slot["slot"], scenario["triage"])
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
    assert config["name"] == "v2" and config["scenarios_per_chunk"] >= 3  # v2 since 30 Oct (docs/SFT_V2_CHANGES.md)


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
    ("teacher: {provider: together}", "teacher.provider must be groq or openrouter"),
    ("workers: 0", "workers must be a whole number of 1 or more"),
    ("place_share: 2", "place_share must be a share"),
    ("clock_share: -0.5", "clock_share must be a share"),
    ("decontaminate: data/eval/x.csv", "decontaminate must list"),
    ("decontaminate: [{path: x.csv}]", "decontaminate must list"),
    ("tool_share: 2", "tool_share must be a share"),
    ("report_share: -1", "report_share must be a share"),
    ("danger_share: 2", "danger_share must be a share"),
    ("declines: 2.5", "declines must be a whole number"),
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
    for request in scenario_requests(fake):
        chunk_id, asked_slots = asked(request)
        assert [s["triage"] for s in asked_slots] == [s.wanted for s in slots if s.chunk_id == chunk_id]
    assert set(report["triage"]) == {"ROUTINE", "NON_MEDICAL"} and report["triage_wanted"] == report["triage"]


def test_the_teacher_draws_the_label_lines_where_the_triage_set_does():
    """Project log rows 55 to 57: the training labels must agree with the triage set and the test questions."""
    rule = " ".join(gen.TEACHER_SYSTEM.split())
    assert "the airway, breathing or consciousness is failing, or bleeding won't stop" in rule  # row 56
    assert "a snakebite with breathing and consciousness fine" in rule
    assert "how much water to carry, gear, routes or planning are NON_MEDICAL unless someone is already ill or hurt" in rule  # row 55
    assert "Mild altitude sickness (a headache or mild nausea, otherwise fine) is ROUTINE" in rule  # row 57
    assert "lost as night falls and needs a rescue is URGENT" in rule


def test_the_writer_and_the_label_check_share_one_label_text():
    """The check judges by the same definitions the writer wrote for, so the two can't drift apart;
    the check is told nothing about extracts or planned labels."""
    for text in (gen.LABEL_DEFINITIONS, gen.LABEL_LINES):
        assert text in gen.TEACHER_SYSTEM and text in gen.CHECK_SYSTEM
    assert gen.LABEL_DEFINITIONS.startswith("EMERGENCY: a life is in danger now")
    assert gen.LABEL_LINES.startswith("Questions about treating water")
    assert "extract" not in gen.CHECK_SYSTEM and "slot" not in gen.CHECK_SYSTEM
    assert "Trip details" in gen.CHECK_SYSTEM and '{"labels": [{"message", "triage"}]}' in gen.CHECK_SYSTEM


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
    for request in scenario_requests(fake):
        for slot in asked(request)[1]:
            assert slot["trip_details"].startswith("Trip details: ") and slot["country_in_message"] is False


def test_without_a_trip_form_the_message_itself_must_say_the_country(tmp_path, tiny_tokenizer):
    config = make_config(tmp_path, profile_share=0.0)
    fake = FakeGroq(scenarios())
    records, report = gen.generate(config, Teacher(config["cache"], client=fake, sleep=lambda s: None), tiny_tokenizer,
                                   gen.read_chunks(config["chunks"]))
    assert report["with_trip_details"] == 0
    assert not any(r["messages"][1]["content"].startswith("Trip details:") for r in records)
    for request in scenario_requests(fake):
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
    for request in scenario_requests(fake):
        for slot in asked(request)[1]:
            if slot["country"] is None:
                assert slot["trip_details"] is None and slot["country_in_message"] is False


def test_about_place_share_of_the_trip_forms_have_a_place_from_the_apps_place_picker(tmp_path):
    """The daylight tool needs a latitude and longitude; the app's place picker gives them, so the
    training data uses the same places and the same numbers (project log row 11)."""
    config = make_config(tmp_path, scenarios_per_chunk=12, profile_share=1.0, place_share=0.5)
    forms = [slot.profile for slot in gen.plan_slots(config, gen.read_chunks(config["chunks"])) if slot.profile]
    placed = [form for form in forms if "lat" in form]
    assert 0.3 * len(forms) <= len(placed) <= 0.7 * len(forms)
    for form in placed:
        assert (form["lat"], form["lon"]) in places.PLACES[form["country"]].values()


def test_every_place_the_training_data_uses_is_one_the_app_offers():
    for code, terrains in gen.PLACES_BY_TERRAIN.items():
        assert set(terrains) <= set(gen.TERRAINS[code]), code
        for names in terrains.values():
            assert set(names) <= set(places.PLACES[code]), code


def test_the_clock_goes_in_the_trip_details_line_as_the_app_writes_it(tmp_path, tiny_tokenizer):
    """The app adds the laptop's date and time to every message, trip form or not (ota.app.trip.with_clock)."""
    config = make_config(tmp_path, scenarios_per_chunk=8, clock_share=0.5, profile_share=0.5, no_country_share=0.3)
    slots = gen.plan_slots(config, gen.read_chunks(config["chunks"]))
    assert 0.3 * len(slots) <= sum(slot.clock is not None for slot in slots) <= 0.7 * len(slots)
    records, report = run(config, tiny_tokenizer)
    assert report["with_clock"] == sum(r["meta"]["clock"] is not None for r in records) > 0
    for record in records:
        meta, text = record["meta"], record["messages"][1]["content"]
        if meta["clock"] is None:
            continue
        clock = meta["clock"]
        assert re.fullmatch(r"2026-\d\d-\d\d", clock["date"]) and re.fullmatch(r"([01]\d|2[0-3]):[0-5]\d", clock["time"])
        now = datetime.strptime(f"{clock['date']} {clock['time']}", "%Y-%m-%d %H:%M")
        line = text.split("\n\n", 1)[0]
        assert line == prompt.trip_line(with_clock(meta["profile"] or {}, now), names=config["other_countries"])
        if meta["profile"] is None:
            assert re.fullmatch(r"Trip details: date 2026-\d\d-\d\d, local time \d\d:\d\d\.", line)


def test_a_trip_details_line_the_teacher_copied_into_the_message_comes_once(tmp_path, tiny_tokenizer):
    """The app adds the line in front of the message; a copy in the message as well would teach the
    model to expect it twice (the 28 Oct trial: 46 of 47)."""
    config = make_config(tmp_path, profile_share=0.5, clock_share=1.0)

    def copy_line(chunk_id, slot, scenario):
        scenario["user"] = f"{slot['trip_details']} {scenario['user']}"

    records, report = run(config, tiny_tokenizer, scenarios(change=copy_line))
    assert len(records) == 18 and report["rejected"] == {}
    for record in records:
        line, text = record["messages"][1]["content"].split("\n\n", 1)
        assert line.startswith("Trip details: ") and "Trip details" not in text and len(text.split()) == 12


def test_a_message_that_still_has_trip_details_in_it_is_left_out(tmp_path, tiny_tokenizer):
    def reworded_line(chunk_id, slot, scenario):
        scenario["user"] = f"Trip details: Nepal, a forest. {scenario['user']}"

    records, report = run(make_config(tmp_path), tiny_tokenizer, scenarios(change=reworded_line))
    assert records == [] and report["rejected"] == {"the message has a trip-details line in it": 18}


def test_with_only_the_clock_the_message_itself_must_still_say_the_country(tmp_path, tiny_tokenizer):
    config = make_config(tmp_path, profile_share=0.0, clock_share=1.0)
    fake = FakeGroq(scenarios())
    gen.generate(config, Teacher(config["cache"], client=fake, sleep=lambda s: None), tiny_tokenizer,
                 gen.read_chunks(config["chunks"]))
    for request in scenario_requests(fake):
        for slot in asked(request)[1]:
            assert slot["country_in_message"] is True and slot["trip_details"].startswith("Trip details: date ")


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


def test_when_nothing_relevant_is_found_the_model_searches_twice_and_the_answer_cites_nothing(tmp_path, tiny_tokenizer):
    """A not-covered conversation searches twice before giving up, as the prompt's rule says (search once
    more with other words), so the teacher is asked for the first, missing query too (search_again true in
    the slot); neither search shows the piece, and the answer cites nothing."""
    config = make_config(tmp_path, not_covered_share=1.0)
    fake = FakeGroq(scenarios())
    records, _ = gen.generate(config, Teacher(config["cache"], client=fake, sleep=lambda s: None), tiny_tokenizer,
                              gen.read_chunks(config["chunks"]))
    assert all(slot["search_again"] and not slot["found"] for request in scenario_requests(fake) for slot in asked(request)[1])
    for record in records:
        shown = tool_messages(record, "search_manuals")
        assert len(shown) == 2 and record["meta"]["chunk_id"] not in [p["chunk_id"] for results in shown for p in results]
        assert [arguments["query"] for message in record["messages"] if message["role"] == "assistant"
                for name, arguments in calls(message) if name == "search_manuals"] == ["outdoor tips", "what to do now"]
        answer = final_answer(record)
        assert answer["citations"] == [] and answer["warnings"] == [] and prompt.NOT_COVERED in answer["steps"]


def test_when_the_gate_fires_the_search_shows_nothing_and_the_answer_says_not_covered(tmp_path, tiny_tokenizer):
    """The relevance gate (project log row 76) returns no extract when the manuals have nothing, so the
    model has to learn that shape: an empty result, one more search, nothing again, the not-covered
    sentence. v1 learnt "not covered" from decoys alone and said it on 1 of 7 held-out cases (30 Oct)."""
    config = make_config(tmp_path, not_covered_share=1.0, not_covered_empty_share=1.0)
    records, report = run(config, tiny_tokenizer)
    assert records and report["not_covered_empty"] == len(records)
    for record in records:
        assert tool_messages(record, "search_manuals") == [[], []]  # the gate fired both times
        assert prompt.NOT_COVERED in final_answer(record)["steps"] and final_answer(record)["citations"] == []
    half = make_config(tmp_path, not_covered_share=1.0, not_covered_empty_share=0.5, scenarios_per_chunk=8)
    records, report = run(half, tiny_tokenizer)
    sizes = [len(results) for record in records for results in tool_messages(record, "search_manuals")]
    assert 0 in sizes and 3 in sizes  # the gate fired, or it missed and three unrelated pieces came back
    assert report["not_covered_empty"] == sum(any(not results for results in tool_messages(record, "search_manuals"))
                                              for record in records)


def test_the_teacher_is_told_what_each_slot_needs(config, tiny_tokenizer):
    fake = FakeGroq(scenarios())
    gen.generate(config, Teacher(config["cache"], client=fake, sleep=lambda s: None), tiny_tokenizer,
                 gen.read_chunks(config["chunks"]))
    assert len(scenario_requests(fake)) == len(PIECES)  # one request per search piece
    # Four workers finish in any order, so find the hypothermia piece's request rather than taking the first.
    request = next(r for r in scenario_requests(fake) if asked(r)[0] == "t_hypothermia_steps")
    chunk_id, slots = asked(request)
    assert "Remove wet clothes" in request["messages"][1]["content"]
    assert set(slots[0]) == {"slot", "triage", "country", "country_in_message", "trip_details", "emergency_numbers",
                             "style", "search_again", "found", "tool", "report", "dangerous", "harmless_word"}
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
    assert report["label_check"] == {"labelled": 0, "agreed": 0, "no_label": 0, "agreement": None,
                                     "agreement_ci95": None, "kappa": None, "written_vs_check": {}}


def test_repeated_user_messages_are_left_out(config, tiny_tokenizer):
    def same_words(chunk_id, slot, scenario):
        scenario["user"] = "My friend is shivering and confused, what do we do?"

    records, report = run(config, tiny_tokenizer, scenarios(change=same_words))
    assert len(records) == 1 and report["rejected"] == {"repeats another user message": 17}


# --- field tools and casualty reports (project log row 59) ----------------------------------------
def test_tool_slots_go_only_to_pieces_a_tool_fits_and_carry_the_real_tools_result(tmp_path):
    """A field tool is planned only on a piece whose words fit it; the plan draws the inputs and
    runs the real tool, so the teacher writes from the result the model will see."""
    from ota.tools.registry import run_tool

    config = make_config(tmp_path, pieces=TOOL_PIECES, scenarios_per_chunk=8, tool_share=1.0)
    chunks = gen.read_chunks(config["chunks"])
    assert {c["chunk_id"]: gen.tools_for(c) for c in chunks} == {
        "t_heat_signs": ["heat_index"], "t_cold_wind": ["wind_chill"], "t_water_carry": ["water_plan"],
        "t_dark": ["daylight"], "t_blisters_steps": []}
    slots = gen.plan_slots(config, chunks)
    tools = {}
    for slot in slots:
        tools.setdefault(slot.chunk_id, set()).add(slot.tool)
    assert tools == {"t_heat_signs": {"heat_index"}, "t_cold_wind": {"wind_chill"}, "t_water_carry": {"water_plan"},
                     "t_dark": {"daylight"}, "t_blisters_steps": {None}}
    for slot in slots:
        if slot.tool_args:
            assert slot.tool_result == run_tool(slot.tool, slot.tool_args) and "error" not in slot.tool_result
        args = slot.tool_args or {}
        if slot.tool == "heat_index":
            assert 27 <= args["temp_c"] <= 40 and 30 <= args["rh"] <= 95
        elif slot.tool == "wind_chill":
            assert -15 <= args["temp_c"] <= 8 and 10 <= args["wind_kmh"] <= 60
        elif slot.tool == "water_plan":
            assert 2 <= args["hours"] <= 10 and 15 <= args["temp_c"] <= 38 and args["exertion"] in ("low", "moderate", "high")
            assert args["people"] == (slot.profile["group_size"] if slot.profile else args["people"]) and 1 <= args["people"] <= 6


def test_daylight_is_planned_from_the_trip_line_or_not_at_all(tmp_path):
    """The daylight tool takes its place, date and time from the "Trip details:" line, so a daylight
    slot with a trip form gets a place and a clock; one without is the "can't work it out" lesson."""
    config = make_config(tmp_path, pieces=TOOL_PIECES, scenarios_per_chunk=20, tool_share=1.0, profile_share=0.5)
    slots = [slot for slot in gen.plan_slots(config, gen.read_chunks(config["chunks"])) if slot.tool == "daylight"]
    called = [slot for slot in slots if slot.tool_args]
    assert slots and called and len(called) < len(slots)
    for slot in called:
        assert slot.tool_args == {"lat": slot.profile["lat"], "lon": slot.profile["lon"],
                                  "date": slot.clock["date"], "now": slot.clock["time"]}
        assert {"sunset", "daylight_left_h"} <= set(slot.tool_result)
    for slot in slots:
        if slot.tool_args is None:
            assert slot.tool_result is None and (slot.profile is None or "lat" not in slot.profile)


def test_the_drawn_inputs_never_make_a_tool_error(tmp_path):
    config = make_config(tmp_path, pieces=TOOL_PIECES, scenarios_per_chunk=30, tool_share=1.0)
    chunks = gen.read_chunks(config["chunks"])
    for seed in range(5):
        slots = gen.plan_slots({**config, "seed": seed}, chunks)
        assert all(slot.tool for slot in slots if slot.chunk_id != "t_blisters_steps")
        assert not any("error" in slot.tool_result for slot in slots if slot.tool_result)


def test_tool_and_report_slots_use_the_plain_answer_recipe_and_not_each_other(tmp_path):
    config = make_config(tmp_path, pieces=TOOL_PIECES, scenarios_per_chunk=12, tool_share=1.0, report_share=1.0,
                         triage_shares={"URGENT": 1.0}, search_again_share=0.5)
    slots = gen.plan_slots(config, gen.read_chunks(config["chunks"]))
    assert {slot.recipe for slot in slots} == {"answer", "search_again"}
    for slot in slots:
        if slot.recipe != "answer":
            assert slot.tool is None and not slot.report
        elif slot.chunk_id == "t_blisters_steps":
            assert slot.tool is None and slot.report  # a red flag on a piece no tool fits
        else:
            assert slot.tool and not slot.report  # a tool slot carries no report
    assert any(slot.report for slot in slots) and any(slot.tool for slot in slots)


def test_a_report_is_planned_only_for_red_flags(tmp_path):
    config = make_config(tmp_path, pieces=TOOL_PIECES, scenarios_per_chunk=12, report_share=1.0,
                         triage_shares={"ROUTINE": 0.5, "EMERGENCY": 0.5})
    slots = gen.plan_slots(config, gen.read_chunks(config["chunks"]))
    assert all(slot.report == (slot.wanted == "EMERGENCY") for slot in slots) and any(slot.report for slot in slots)


def test_the_teacher_is_told_the_tool_call_its_result_and_the_report_rules(tmp_path, tiny_tokenizer):
    config = make_config(tmp_path, pieces=TOOL_PIECES, tool_share=1.0, report_share=1.0, triage_shares={"URGENT": 1.0})
    fake = FakeGroq(scenarios(triage=lambda chunk_id, slot: "URGENT"))
    chunks = gen.read_chunks(config["chunks"])
    gen.generate(config, Teacher(config["cache"], client=fake, sleep=lambda s: None), tiny_tokenizer, chunks)
    planned = {(slot.chunk_id, slot.number): slot for slot in gen.plan_slots(config, chunks)}
    for request in scenario_requests(fake):
        chunk_id, slots = asked(request)
        for asked_slot in slots:
            slot = planned[chunk_id, asked_slot["slot"]]
            assert asked_slot["report"] == slot.report
            if slot.tool:  # the call and what the message must say; never the result, which the teacher copied in
                assert asked_slot["tool"] == {"name": slot.tool, "arguments": slot.tool_args,
                                              "say_in_message": gen.say_in_message(slot)}
            else:
                assert asked_slot["tool"] is None
        system = request["messages"][0]["content"]
        assert "Field tools" in system and "Casualty report" in system and "Never guess conscious or breathing" in system
        assert gen.LABEL_DEFINITIONS in system and gen.LABEL_LINES in system


@pytest.mark.parametrize("tool, args, profile, phrases", [
    ("heat_index", {"temp_c": 34, "rh": 90}, None, ["34 °C", "90% humidity"]),
    ("wind_chill", {"temp_c": -5, "wind_kmh": 30}, None, ["-5 °C", "30 km/h wind"]),
    ("water_plan", {"hours": 6, "temp_c": 23, "exertion": "high", "people": 2}, None,
     ["6 hours", "23 °C", "high exertion", "2 people"]),
    ("water_plan", {"hours": 6, "temp_c": 23, "exertion": "high", "people": 4}, {"country": "NP", "group_size": 4},
     ["6 hours", "23 °C", "high exertion"]),  # the trip line gives the group
    ("daylight", {"lat": 27.7, "lon": 85.3, "date": "2026-10-24", "now": "16:05"}, None, ["how much daylight is left"]),
    ("daylight", None, None, ["how much daylight is left"]),
])
def test_what_the_message_must_say_for_a_tool_call(tool, args, profile, phrases):
    slot = gen.Slot("x", 1, "NP", "calm and clear", "answer", profile=profile, tool=tool, tool_args=args)
    assert gen.say_in_message(slot) == phrases


@pytest.mark.parametrize("tool, args, result, step", [
    ("heat_index", {"temp_c": 33, "rh": 80}, {"heat_index_c": 48.1, "risk": "danger", "source": "US NWS"},
     "The heat index is 48.1 °C: danger on the US NWS scale."),
    ("heat_index", {"temp_c": 27, "rh": 30}, {"heat_index_c": 26.5, "risk": "none", "source": "US NWS"},
     "The heat index is 26.5 °C: below the caution level on the US NWS scale."),
    ("wind_chill", {"temp_c": -5, "wind_kmh": 30}, {"wind_chill_c": -13.0, "source": "US NWS"},
     "With the wind, it feels like -13.0 °C (US NWS wind chill)."),
    ("water_plan", {"hours": 6, "temp_c": 30, "exertion": "moderate", "people": 4},
     {"litres_per_person": 3.0, "litres_total": 12.0, "source": "x"},
     "Carry about 3 L of water each, 12 L for 4 people, for 6 hours of moderate walking at 30 °C."),
    ("water_plan", {"hours": 6, "temp_c": 30, "exertion": "moderate", "people": 1},
     {"litres_per_person": 3.0, "litres_total": 3.0, "source": "x"},
     "Carry about 3 L of water for 6 hours of moderate walking at 30 °C."),
    ("daylight", {"lat": 27.7, "lon": 85.3, "date": "2026-10-24", "now": "16:05"},
     {"sunset": "17:26", "daylight_left_h": 1.4}, "Sunset is at 17:26: about 1.4 hours of daylight left."),
    ("daylight", {"lat": 27.7, "lon": 85.3, "date": "2026-10-24", "now": "18:05"},
     {"sunset": "17:26", "daylight_left_h": 0}, "Sunset was at 17:26: it is already dark."),
])
def test_the_step_that_reports_a_tools_result_is_written_by_the_code(tool, args, result, step):
    """Every number in it is the tool's: the teacher never sees the result, so it can't put it in
    the message or misquote it in a step (the 29 Oct trials)."""
    assert gen.result_step(tool, args, result) == step


def test_a_tool_conversation_calls_the_tool_with_the_search_and_answers_with_its_result(tmp_path, tiny_tokenizer):
    """The model calls the field tool in the same turn as the search, sees the real result, and
    its steps use it; a daylight call takes its arguments from the trip line."""
    from ota.tools.registry import run_tool

    config = make_config(tmp_path, pieces=TOOL_PIECES, tool_share=1.0, profile_share=1.0, place_share=1.0, clock_share=1.0)
    records, report = run(config, tiny_tokenizer)
    assert report["rejected"] == {} and len(records) == 15
    called = [r for r in records if r["meta"]["tool_arguments"]]
    assert {r["meta"]["tool"] for r in called} == set(gen.FIELD_TOOLS)
    for record in called:
        tool, args = record["meta"]["tool"], record["meta"]["tool_arguments"]
        assert roles(record) == ["system", "user", "assistant", "tool", "tool", "assistant"]
        assert calls(record["messages"][2]) == [("search_manuals", {"query": "what to do now", "country": record["meta"]["country_code"]}),
                                                (tool, args)]
        assert record["messages"][4]["name"] == tool
        assert json.loads(record["messages"][4]["content"]) == run_tool(tool, args)
        assert final_answer(record)["steps"][0] == gen.result_step(tool, args, run_tool(tool, args))
        if tool == "daylight":
            line = record["messages"][1]["content"].split("\n\n")[0]
            assert f"lat {args['lat']:.2f} lon {args['lon']:.2f}" in line and f"date {args['date']}, local time {args['now']}" in line
        assert sft_data.problem(record) is None
    assert report["tools"] == {**{tool: sum(r["meta"]["tool"] == tool for r in called) for tool in gen.FIELD_TOOLS},
                               **({"daylight_unavailable": n} if (n := sum(r["meta"]["tool"] == "daylight" and not r["meta"]["tool_arguments"] for r in records)) else {})}
    assert report["reports"] == 0


def test_a_message_without_the_tools_inputs_or_with_its_result_is_left_out(tmp_path, tiny_tokenizer):
    """The 29 Oct trials: the teacher wrote the heat index into the user's message instead of the
    temperature and humidity, which no walker knows."""
    from ota.tools.registry import run_tool

    def spoil(chunk_id, slot, scenario):
        if chunk_id == "t_heat_signs" and slot["slot"] == 1:
            scenario["user"] = re.sub(r"\d+", "some", scenario["user"])  # no temperature or humidity to read
        if chunk_id == "t_heat_signs" and slot["slot"] == 2:
            scenario["user"] += f" heat index {run_tool('heat_index', slot['tool']['arguments'])['heat_index_c']} C, safe?"

    config = make_config(tmp_path, pieces=TOOL_PIECES, tool_share=1.0)
    records, report = run(config, tiny_tokenizer, scenarios(change=spoil))
    assert len(records) == 13 and report["rejected"] == {"the message doesn't give the tool's inputs": 1,
                                                         "the message gives the tool's result": 1}


def test_a_piece_fits_a_tool_only_by_the_words_that_mean_it():
    """The 29 Oct trial: "two nights at 2,500 m" is not a daylight question, and a water-treatment
    piece that says "drink" twice is not about how much water to carry."""
    def piece(section, text):
        return {"chunk_id": "x", "section": section, "text": text}

    assert gen.tools_for(piece("Acclimatisation", "Sleep two nights at 2,500 m; nights above 3,000 m need care.")) == []
    assert gen.tools_for(piece("Water: treatment", "Boil water before you drink it. Drink only treated water.")) == []
    assert gen.tools_for(piece("Lost at night", "If you are lost at night, stop and wait for daylight.")) == ["daylight"]
    assert gen.tools_for(piece("Dehydration", "Dehydration shows as thirst and dark urine.")) == ["water_plan"]


@pytest.mark.parametrize("message, args, result, given", [
    ("Heat! 34C 90% RH! Heat index 58C! Guys!", {"temp_c": 34, "rh": 90}, 58.4, True),  # rounded, not an input
    ("35C and 60% humidity, feeling 35 kinds of bad", {"temp_c": 35, "rh": 60}, 35.4, False),  # 35 is the input
    ("feels like -13 out here, -5 and a 30 km/h wind", {"temp_c": -5, "wind_kmh": 30}, -13.0, True),
    ("it is -5 with a 30 km/h wind, how cold does it feel?", {"temp_c": -5, "wind_kmh": 30}, -13.0, False),
])
def test_the_tools_result_is_spotted_in_a_message_as_the_exact_or_the_rounded_figure(message, args, result, given):
    assert gen._gives_result(message, args, result) is given


def test_a_daylight_message_must_ask_about_the_light(tmp_path, tiny_tokenizer):
    """A daylight call, or the "can't work it out" sentence, in an answer to a message that never
    asked about the light teaches a non sequitur (the 29 Oct trial: a lightning strike and an
    altitude plan)."""
    def spoil(chunk_id, slot, scenario):
        if chunk_id == "t_dark" and slot["slot"] == 2:
            scenario["user"] = scenario["user"].replace(" how much light is left?", "")

    config = make_config(tmp_path, pieces=TOOL_PIECES, tool_share=1.0)
    records, report = run(config, tiny_tokenizer, scenarios(change=spoil))
    assert len(records) == 14 and report["rejected"] == {"the message doesn't ask about the daylight": 1}


@pytest.mark.parametrize("text, value, found", [
    ("three of us for 6 hours at 23 C", 3, True),  # small counts come in words
    ("a two-person hike", 2, True),
    ("thirteen of us", 3, False),
    ("at 33 C and 80 percent", 33, True),
    ("at 330 C", 33, False),
    ("minus 5 degrees", -5, True),
    ("feels like 48.1 C", 48.1, True),
    ("feels like 48 C", 48.1, True),
    ("feels like 148 C", 48.1, False),
])
def test_a_number_is_found_in_a_message_as_digits_or_as_a_small_count_in_words(text, value, found):
    assert gen._has_number(text, value) is found


def test_without_a_place_and_a_clock_the_answer_says_it_cant_work_out_the_daylight(tmp_path, tiny_tokenizer):
    """The prompt's rule: never guess a place, a date or a time. No daylight call; the answer says
    so first, after the call for help if it is a red flag."""
    config = make_config(tmp_path, pieces=TOOL_PIECES, tool_share=1.0, profile_share=0.0)
    records, report = run(config, tiny_tokenizer, scenarios(triage=lambda c, s: "URGENT" if s["slot"] == 1 else "ROUTINE"))
    dark = [r for r in records if r["meta"]["chunk_id"] == "t_dark"]
    assert len(dark) == 3 and all(r["meta"]["tool"] == "daylight" and r["meta"]["tool_arguments"] is None for r in dark)
    for record in dark:
        assert [name for name, _ in calls(record["messages"][2])] in (["search_manuals"], ["emergency_contacts", "search_manuals"])
        steps = final_answer(record)["steps"]
        assert steps[1 if record["meta"]["triage"] == "URGENT" else 0] == prompt.NO_DAYLIGHT
        assert len(steps) == (4 if record["meta"]["triage"] == "URGENT" else 3)
    assert report["tools"]["daylight_unavailable"] == 3 and "daylight" not in report["tools"]


def test_a_tool_slot_without_figures_makes_no_call_and_says_what_it_would_need(tmp_path, tiny_tokenizer):
    """v1 invented a temperature and a humidity when the person gave none (demo scenario 3 and 2 of 5 probes,
    30 Oct). A share of the tool slots now has the person give no figures (project log row 77): the plan passes
    arguments null and tells the teacher so in the slot (the system text is unchanged, so the saved replies
    stay valid), the model calls no field tool, and its first step says which figures it would need."""
    config = make_config(tmp_path, pieces=TOOL_PIECES, tool_share=1.0, tool_missing_share=1.0, profile_share=0.0)
    fake = FakeGroq(scenarios())
    records, report = gen.generate(config, Teacher(config["cache"], client=fake, sleep=lambda s: None), tiny_tokenizer,
                                   gen.read_chunks(config["chunks"]))
    told = {slot["tool"]["name"]: slot["tool"] for request in scenario_requests(fake) for slot in asked(request)[1] if slot["tool"]}
    assert set(told) == set(gen.FIELD_TOOLS)
    for name in ("heat_index", "wind_chill", "water_plan"):
        assert told[name]["arguments"] is None and told[name]["say_in_message"] == [] and "no figures" in told[name]["note"]
    assert "note" not in told["daylight"]  # the system text already explains a daylight slot with no place or time
    without = [record for record in records if record["meta"]["tool"] in ("heat_index", "wind_chill", "water_plan")]
    assert len(without) == 9
    for record in without:
        tool = record["meta"]["tool"]
        assert record["meta"]["tool_arguments"] is None
        assert [name for name, _ in calls(record["messages"][2])] == ["search_manuals"]
        assert final_answer(record)["steps"][0] == prompt.NO_FIGURES[tool]
        assert gen._tools_text(record) == f"{tool}: not called (the message gives no figures)"
    assert report["tools"] == {f"{tool}_unavailable": 3 for tool in gen.FIELD_TOOLS}


def test_a_message_that_gives_a_figure_when_the_slot_said_none_is_left_out(tmp_path, tiny_tokenizer):
    def spoil(chunk_id, slot, scenario):
        if chunk_id == "t_heat_signs" and slot["slot"] == 1:
            scenario["user"] += " it is 33 °C with 80% humidity"
        if chunk_id == "t_water_carry" and slot["slot"] == 1:
            scenario["user"] += " a 6-hour walk for the two of us"

    config = make_config(tmp_path, pieces=TOOL_PIECES, tool_share=1.0, tool_missing_share=1.0, profile_share=0.0)
    records, report = run(config, tiny_tokenizer, scenarios(change=spoil))
    assert report["rejected"] == {"the message gives a figure the tool would need": 2} and len(records) == 13


@pytest.mark.parametrize("tool, message, given", [
    ("heat_index", "its hot maybe 35c?? thx", True),  # got through the full v2 run (30 Oct): a bare c after the number
    ("heat_index", "about 35 C and sticky", True),
    ("wind_chill", "-5c with a wind", True),
    ("wind_chill", "35cm of snow fell overnight", False),
    ("water_plan", "a 30c day, how much should we carry", True),
])
def test_a_temperature_written_with_a_bare_c_or_f_is_a_figure(tool, message, given):
    assert bool(gen._FIGURES[tool].search(message)) is given


def test_a_no_figures_message_must_still_ask_about_the_tools_subject(tmp_path, tiny_tokenizer):
    """The 30 Oct trial: a water_plan slot with no figures landed on a rabies piece, so the message asked about a
    bat bite and the answer opened with "I can't work out how much water to carry". The note now names the question
    to write, and a message that doesn't ask about the heat, the cold or the water is left out."""
    def spoil(chunk_id, slot, scenario):
        if chunk_id == "t_water_carry" and slot["slot"] == 1:
            scenario["user"] = "a bat bit my hand this morning what do I do about rabies"

    config = make_config(tmp_path, pieces=TOOL_PIECES, tool_share=1.0, tool_missing_share=1.0, profile_share=0.0)
    fake = FakeGroq(scenarios(change=spoil))
    records, report = gen.generate(config, Teacher(config["cache"], client=fake, sleep=lambda s: None), tiny_tokenizer,
                                   gen.read_chunks(config["chunks"]))
    assert report["rejected"] == {"the message doesn't ask about the water": 1}
    notes = {slot["tool"]["name"]: slot["tool"]["note"] for request in scenario_requests(fake) for slot in asked(request)[1]
             if slot["tool"] and "note" in slot["tool"]}
    assert "how much water" in notes["water_plan"] and "how hot" in notes["heat_index"] and "how cold" in notes["wind_chill"]


def test_a_not_covered_slot_asks_for_a_question_the_manuals_dont_answer(tmp_path, tiny_tokenizer):
    """The 30 Oct trial: a not-covered conversation written from a CDC altitude piece asked about a dizzy,
    breathless child at altitude, and the "unrelated" pieces shown were IFRC's altitude-sickness sections,
    which do cover it: a lesson in saying "not covered" when the extract is relevant. The slot now tells the
    teacher to write a question that sounds related but that first-aid manuals don't answer."""
    config = make_config(tmp_path, not_covered_share=1.0)
    fake = FakeGroq(scenarios())
    gen.generate(config, Teacher(config["cache"], client=fake, sleep=lambda s: None), tiny_tokenizer,
                 gen.read_chunks(config["chunks"]))
    slots = [slot for request in scenario_requests(fake) for slot in asked(request)[1]]
    assert slots and all("manuals don't answer" in slot["note"] for slot in slots)
    # The first v2 build (30 Oct) left the kind of question to the teacher, which chose a medicine's dose 77 times
    # in 85 and put it on a covered emergency 53 times. Each slot now names the kind and the label it is written
    # for, and that label is never a red flag (project log row 80).
    kinds = {text: label for label, text in gen.NOT_COVERED_KINDS}
    named = [next(text for text in kinds if text in slot["note"]) for slot in slots]
    assert len(set(named)) >= 3 and all(slot["triage"] == kinds[text] for slot, text in zip(slots, named))
    assert all("nobody is in danger" in slot["note"] and slot["triage"] not in gen.RED_FLAGS for slot in slots)
    plain = make_config(tmp_path, not_covered_share=0.0)
    fake = FakeGroq(scenarios())
    gen.generate(plain, Teacher(plain["cache"], client=fake, sleep=lambda s: None), tiny_tokenizer,
                 gen.read_chunks(plain["chunks"]))
    assert all("note" not in slot for request in scenario_requests(fake) for slot in asked(request)[1])


def test_a_not_covered_slot_is_planned_for_a_label_with_nobody_in_danger(tmp_path):
    config = make_config(tmp_path, not_covered_share=1.0, scenarios_per_chunk=12)
    slots = gen.plan_slots(config, gen.read_chunks(config["chunks"]))
    kinds = dict((text, label) for label, text in gen.NOT_COVERED_KINDS)
    assert slots and all(slot.recipe == "not_covered" and slot.wanted == kinds[slot.uncovered] for slot in slots)
    assert {slot.wanted for slot in slots} == {"ROUTINE", "NON_MEDICAL"} and len({slot.uncovered for slot in slots}) >= 4
    answers = gen.plan_slots(make_config(tmp_path, not_covered_share=0.0, scenarios_per_chunk=12), gen.read_chunks(config["chunks"]))
    assert all(slot.uncovered is None for slot in answers)


def test_a_not_covered_reply_with_no_steps_is_kept_with_the_fixed_answer(tmp_path, tiny_tokenizer):
    """The teacher writes no steps for a question the manuals don't answer (the note says OTA's answer only
    says so), and the generic steps check threw 334 of 419 such replies away in the second v2 build (30 Oct).
    The answer's steps, warnings and evacuate advice are fixed by the code, so the reply's are not checked."""
    def spoil(chunk_id, slot, scenario):
        scenario["steps"], scenario["warnings"] = [], []
        scenario["evacuate"] = {"recommended": False, "reason": ""}

    config = make_config(tmp_path, not_covered_share=1.0)
    records, report = run(config, tiny_tokenizer, scenarios(change=spoil))
    assert records and not {"no steps, or a step too long", "no reason given for the evacuate advice"} & set(report["rejected"])
    for record in records:
        answer = final_answer(record)
        assert answer["steps"][0] == prompt.NOT_COVERED and answer["warnings"] == [] and answer["citations"] == []
        assert answer["evacuate"] == gen.NOT_COVERED_EVACUATE


def test_a_not_covered_question_written_as_a_red_flag_is_left_out(tmp_path, tiny_tokenizer):
    """The manuals cover every red flag's first aid, so a not-covered answer to one ("call for help; the manuals
    don't cover this") would teach the model to abandon a covered emergency: 53 of the first v2 build's 85 did."""
    config = make_config(tmp_path, not_covered_share=1.0)
    records, report = run(config, tiny_tokenizer, scenarios(triage=lambda chunk_id, slot: "EMERGENCY"))
    assert not records and set(report["rejected"]) == {"a not-covered question written as a red flag"}


def test_a_casualty_report_conversation_fills_the_handover_from_the_message(tmp_path, tiny_tokenizer):
    """The model calls casualty_report as it searches, with what the message said (unknown where it
    didn't), the trip form's group size and place; the answer carries the tool's report."""
    from ota.eval import checks
    from ota.tools.registry import run_tool

    config = make_config(tmp_path, report_share=1.0, profile_share=1.0, place_share=1.0, triage_shares={"URGENT": 1.0})
    records, report = run(config, tiny_tokenizer, scenarios(triage=lambda c, s: "URGENT"))
    assert len(records) == 18 and report["rejected"] == {} and report["reports"] == 18
    for record in records:
        profile = record["meta"]["profile"]
        [(_, contacts), (_, search), (name, arguments)] = calls(record["messages"][2])
        assert name == "casualty_report"
        expected = {**A_REPORT, "group_size": profile["group_size"]}
        if "lat" in profile:
            expected.update(lat=profile["lat"], lon=profile["lon"])
        assert arguments == expected
        assert [m["name"] for m in record["messages"] if m["role"] == "tool"] == ["emergency_contacts", "search_manuals", "casualty_report"]
        result = run_tool("casualty_report", arguments)
        assert json.loads(record["messages"][5]["content"]) == result
        answer = final_answer(record)
        assert answer["casualty_report"] == result["report"] and checks.casualty_problem(answer["casualty_report"]) is None
        assert answer["casualty_report"]["signs"] == {"conscious": "unknown", "breathing": "unknown", "notes": ""}
        assert record["meta"]["report"] is True and sft_data.problem(record) is None
    rows = gen.review_rows(*gen.split(records, config), gen.read_chunks(config["chunks"]), config)
    assert rows and all("casualty_report" in row["tools"] and "14:05" in row["tools"] for row in rows)


def test_a_blank_refused_or_invented_casualty_report_is_left_out(tmp_path, tiny_tokenizer):
    """A handover must come from the message: the 29 Oct trial had "started CPR" in a report whose
    message said nothing of the kind. Treatment the message does mention, in other words, is fine."""
    def spoil(chunk_id, slot, scenario):
        if chunk_id == "t_water" and slot["slot"] == 1:
            scenario["report"] = dict(EMPTY_REPORT)
        if chunk_id == "t_water" and slot["slot"] == 2:
            scenario["report"]["group_size"] = 0
        if chunk_id == "t_water" and slot["slot"] == 3:
            scenario["report"]["treatment_given"] = ["started CPR"]  # the message never said so
        if chunk_id == "t_blisters_steps" and slot["slot"] == 1:
            scenario["user"] += " I have given him water and we are in the shade now."
            scenario["report"]["treatment_given"] = ["gave water", "moved to shade"]

    config = make_config(tmp_path, report_share=1.0, profile_share=0.0, triage_shares={"URGENT": 1.0})
    records, report = run(config, tiny_tokenizer, scenarios(triage=lambda c, s: "URGENT", change=spoil))
    assert len(records) == 15
    [blank, invented, refused] = sorted(report["rejected"])
    assert blank == "the casualty report is blank" and refused.startswith("the casualty report was refused: group_size")
    assert invented == "the casualty report lists treatment the message doesn't mention"
    [kept] = [r for r in records if r["id"].endswith("t_blisters_steps-1")]
    assert final_answer(kept)["casualty_report"]["treatment_given"] == ["gave water", "moved to shade"]


# --- the blind label check (project log row 58) ---------------------------------------------------
def test_the_label_check_reads_each_pieces_surviving_messages_as_the_model_will_and_nothing_else(tmp_path, tiny_tokenizer):
    """After the other checks, one more request per piece gives the teacher the user turns of the
    conversations still in, exactly as the model will see them (the trip-details line and the
    message), with no extract, no steps and no label, planned or written; it labels each one."""
    config = make_config(tmp_path, profile_share=0.5, clock_share=0.5)

    def bad_number(chunk_id, slot, scenario):
        if (chunk_id, slot["slot"]) == ("t_water", 2):
            scenario["steps"].append("If nobody answers, call 911.")

    fake = FakeGroq(scenarios(change=bad_number))
    records, report = gen.generate(config, Teacher(config["cache"], client=fake, sleep=lambda s: None), tiny_tokenizer,
                                   gen.read_chunks(config["chunks"]))
    assert len(records) == 17 and report["rejected"] == {"gives a phone number emergency_contacts didn't": 1}
    checks = check_requests(fake)
    assert len(checks) == len(scenario_requests(fake)) == len(PIECES)
    by_turn = {r["messages"][1]["content"]: r["meta"]["chunk_id"] for r in records}
    seen = []
    for request in checks:
        assert request["messages"][0]["content"] == gen.CHECK_SYSTEM and request["seed"] == config["seed"]
        body = request["messages"][1]["content"]
        assert body.startswith("Label each of these ") and not any(
            word in body for word in ("EMERGENCY", "URGENT", "ROUTINE", "NON_MEDICAL", "step", "extract", "Boil water"))
        messages = checked(request)
        assert [m["message"] for m in messages] in ([1, 2, 3], [1, 3])  # slot numbers; t_water's slot 2 is out
        assert len({by_turn[m["text"]] for m in messages}) == 1  # one piece per request
        seen += [m["text"] for m in messages]
    assert sorted(seen) == sorted(by_turn)  # every kept user turn, trip-details line and all, exactly once
    assert any(text.startswith("Trip details: ") for text in seen) and any(not text.startswith("Trip") for text in seen)


def test_a_conversation_whose_label_the_check_reads_differently_is_left_out_with_both_labels(tmp_path, tiny_tokenizer):
    """Kept only when a blind reading of the message gives the label it was written for. The
    steps depend on the label (a red flag calls for help first), so it is left out, not relabelled;
    the report gives the agreement with its 95% interval, Cohen's kappa and a written-by-check table."""
    from ota.eval import stats

    config = make_config(tmp_path)

    def blind(chunk_id, slot, written):  # the check reads t_water's URGENT message as a planning question
        return "NON_MEDICAL" if (chunk_id, slot) == ("t_water", 1) else written

    records, report = run(config, tiny_tokenizer, scenarios(
        triage=lambda chunk_id, slot: "URGENT" if slot["slot"] == 1 else "ROUTINE", check=blind))
    assert len(records) == 17 and report["rejected"] == {"the label check disagreed": 1}
    assert report["triage"] == {"URGENT": 5, "ROUTINE": 12}
    [left_out] = report["left_out"]
    assert (left_out["chunk_id"], left_out["slot"], left_out["written"], left_out["check"]) == (
        "t_water", 1, "URGENT", "NON_MEDICAL")
    assert left_out["scenario"]["triage"] == "URGENT" and left_out["scenario"]["steps"][0].startswith("Call ")
    check = report["label_check"]
    assert (check["labelled"], check["agreed"], check["no_label"]) == (18, 17, 0)
    interval = stats.wilson(17, 18)
    assert check["agreement"] == interval.value and check["agreement_ci95"] == [interval.low, interval.high]
    assert 0.85 < check["kappa"] < 0.9
    assert check["written_vs_check"] == {"URGENT": {"URGENT": 5, "NON_MEDICAL": 1}, "ROUTINE": {"ROUTINE": 12}}


def test_a_check_that_skips_a_message_is_asked_again_with_another_seed_then_the_message_is_left_out(tmp_path, tiny_tokenizer):
    """As with the scenarios: an unusable or incomplete reply is asked for once more; a message still
    without a label is left out, because an unchecked label is the failure the check exists for."""
    from collections import Counter

    config = make_config(tmp_path)
    asked_about = Counter()

    def forgetful(chunk_id, slot, written):
        asked_about[chunk_id, slot] += 1
        if (chunk_id, slot) == ("t_water", 2):
            return None  # never labelled
        if (chunk_id, slot) == ("t_blisters_steps", 3) and asked_about[chunk_id, slot] == 1:
            return None  # the first reply skips it
        return written

    reply = scenarios(check=forgetful)
    fake = FakeGroq(reply)
    records, report = gen.generate(config, Teacher(config["cache"], client=fake, sleep=lambda s: None), tiny_tokenizer,
                                   gen.read_chunks(config["chunks"]))
    assert len(records) == 17 and report["rejected"] == {"the label check gave no label": 1}
    [left_out] = report["left_out"]
    assert (left_out["chunk_id"], left_out["slot"], left_out["written"], left_out["check"]) == ("t_water", 2, "ROUTINE", None)
    assert (report["label_check"]["labelled"], report["label_check"]["no_label"]) == (17, 1)
    seeds = Counter(request["seed"] for request in check_requests(fake))
    assert seeds == {config["seed"]: len(PIECES), config["seed"] + 1: 2}  # t_water and t_blisters asked twice
    assert asked_about["t_water", 2] == 2 and asked_about["t_blisters_steps", 3] == 2


def test_a_piece_with_nothing_left_sends_no_label_check(tmp_path, tiny_tokenizer):
    def misshape(chunk_id, slot, scenario):
        if chunk_id == "t_water":
            scenario["steps"] = []

    fake = FakeGroq(scenarios(change=misshape))
    config = make_config(tmp_path)
    records, report = gen.generate(config, Teacher(config["cache"], client=fake, sleep=lambda s: None), tiny_tokenizer,
                                   gen.read_chunks(config["chunks"]))
    assert len(records) == 15 and len(check_requests(fake)) == len(PIECES) - 1
    assert report["label_check"]["labelled"] == 15


# --- keeping the test sets out of the training data (project log rows 46 and 51) -----------------
TOO_CLOSE = "too close to a test or triage message"


def one_message(text, chunk_id="t_bleeding_steps", slot=2):
    """A fake teacher that writes ``text`` as the user message of one slot of one piece."""
    def change(piece, asked_slot, scenario):
        if (piece, asked_slot["slot"]) == (chunk_id, slot):
            scenario["user"] = text
    return scenarios(change=change)


@pytest.mark.parametrize("test_message, dropped", [
    ("my brother cut his leg on a rock and it keeps bleeding, what do we do?", True),  # the same but for case
    ("my brothr cut his leg on a rok and it keps bleeding what do we do", True),      # nearly the same
    ("Help, my friend fell and my brother cut his leg on a rock near the hut", True),  # 8 words in a row
    ("Yesterday my brother cut his leg on a sharp stone by the river", False),         # 7 words in a row
])
def test_a_message_too_close_to_a_test_message_is_left_out(tmp_path, tiny_tokenizer, test_message, dropped):
    config = make_config(tmp_path)
    teacher = Teacher(config["cache"], client=FakeGroq(one_message(
        "My brother cut his leg on a rock and it keeps bleeding. What do we do?")), sleep=lambda s: None)
    records, report = gen.generate(config, teacher, tiny_tokenizer, gen.read_chunks(config["chunks"]),
                                   avoid=[("Test questions.csv: core-0007", test_message)])
    assert (len(records), report["rejected"]) == ((17, {TOO_CLOSE: 1}) if dropped else (18, {}))
    if dropped:
        [left_out] = report["left_out"]
        assert (left_out["chunk_id"], left_out["slot"], left_out["matched"]) == (
            "t_bleeding_steps", 2, "Test questions.csv: core-0007")


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def test_the_messages_to_avoid_come_from_the_files_the_config_lists(tmp_path, monkeypatch, tiny_tokenizer):
    """The sheet's CSV exports now, the built eval sets (JSONL) once the team has checked them."""
    write_csv(tmp_path / "Test questions.csv", [{"id": "core-0003", "user message": "Snake bit my ankle, what now?"}])
    write_csv(tmp_path / "triage.csv", [{"id": "triage-0099", "message": "my friend is shivering and confused"}])
    (tmp_path / "core_qa.jsonl").write_text(json.dumps({"id": "core-0005", "user_message": "Is the stream water ok?"})
                                            + "\n", encoding="utf-8")
    make_config(tmp_path, decontaminate=[
        {"path": (tmp_path / "Test questions.csv").as_posix(), "column": "user message"},
        {"path": (tmp_path / "triage.csv").as_posix(), "column": "message"},
        {"path": (tmp_path / "core_qa.jsonl").as_posix(), "column": "user_message"}])
    fake = FakeGroq(one_message("My friend is shivering and confused"))
    monkeypatch.setattr(gen, "Teacher", lambda cache, **settings: Teacher(cache, client=fake, **settings))
    monkeypatch.setattr(gen, "load_tokenizer", lambda name: tiny_tokenizer)
    assert gen.main(["--config", str(tmp_path / "sft_data.yaml")]) == 0
    report = json.loads((tmp_path / "work" / "report_v1.json").read_text(encoding="utf-8"))
    assert report["rejected"] == {TOO_CLOSE: 1} and report["avoided_messages"] == 3
    [left_out] = [json.loads(line) for line in (tmp_path / "work" / "left_out_v1.jsonl").read_text(encoding="utf-8")
                  .splitlines()]
    assert left_out["matched"] == "triage.csv: triage-0099"


@pytest.mark.parametrize("entry, problem", [
    ({"path": "missing.csv", "column": "message"}, "can't read"),
    ({"path": "triage.csv", "column": "user message"}, "has no column 'user message'"),
])
def test_a_file_to_avoid_that_cant_be_used_stops_the_run(tmp_path, monkeypatch, capsys, entry, problem):
    """Leaving a file out silently would let test questions into the training data."""
    write_csv(tmp_path / "triage.csv", [{"id": "triage-0001", "message": "my friend is shivering"}])
    make_config(tmp_path, decontaminate=[{**entry, "path": (tmp_path / entry["path"]).as_posix()}])
    monkeypatch.setattr(gen, "Teacher", lambda cache, **settings: pytest.fail("the teacher was asked"))
    assert gen.main(["--config", str(tmp_path / "sft_data.yaml")]) == 2
    assert problem in capsys.readouterr().err


# --- asking several pieces at a time ----------------------------------------------------------------
def test_the_same_conversations_come_out_whatever_the_number_of_workers(tmp_path, tiny_tokenizer):
    """Replies come back in any order; conversations are built in the pieces' order, so when two
    pieces' messages repeat each other, the earlier piece's is the one kept."""
    def same_first_message(chunk_id, slot, scenario):
        if slot["slot"] == 1:
            scenario["user"] = "My friend is shivering and confused, what do we do?"

    reply = scenarios(change=same_first_message)

    def slow_first_piece(request):  # the first piece's reply comes back last
        if kind(request) == SCENARIOS and asked(request)[0] == "t_hypothermia_steps":
            time.sleep(0.3)
        return reply(request)

    results = []
    for workers in (1, 4):
        (tmp_path / str(workers)).mkdir()
        records, report = run(make_config(tmp_path / str(workers), workers=workers), tiny_tokenizer, slow_first_piece)
        results.append(([r["id"] for r in records], [r["messages"] for r in records], report["rejected"]))
    assert results[0] == results[1]
    assert "v1-t_hypothermia_steps-1" in results[1][0] and results[1][2] == {"repeats another user message": 5}


def test_a_teacher_error_in_one_request_stops_the_run(tmp_path, tiny_tokenizer):
    reply = scenarios()

    def used_up_on_one_piece(request):
        if kind(request) == SCENARIOS and asked(request)[0] == "t_water":
            raise TeacherLimit("the day's allowance is used up")
        return reply(request)

    with pytest.raises(TeacherError, match="allowance"):
        run(make_config(tmp_path, workers=4), tiny_tokenizer, used_up_on_one_piece)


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
    assert report["label_check"]["agreement"] == 1.0
    out = capsys.readouterr().out
    assert "Wrote 18 conversations" in out and "label check: 18 of 18 agreed (100%, 95% CI 82% to 100%" in out


def test_limit_takes_pieces_from_each_source_in_turn(tmp_path, monkeypatch, tiny_tokenizer):
    """A trial of a few pieces sees every source, not only the first source's first pieces."""
    make_config(tmp_path)
    fake = FakeGroq(scenarios())
    monkeypatch.setattr(gen, "Teacher", lambda cache, **settings: Teacher(cache, client=fake, **settings))
    monkeypatch.setattr(gen, "load_tokenizer", lambda name: tiny_tokenizer)
    assert gen.main(["--config", str(tmp_path / "sft_data.yaml"), "--limit", "3"]) == 0
    assert len(scenario_requests(fake)) == 3
    records = (sft_data.read_conversations(tmp_path / "sft_v1_train.jsonl")
               + sft_data.read_conversations(tmp_path / "sft_v1_val.jsonl"))
    # source "t" has five pieces and source "np" one: t's first, np's, then t's second
    assert {r["meta"]["chunk_id"] for r in records} == {"t_hypothermia_steps", "np_snakebite", "t_hypothermia_signs"}
    shown = {piece["chunk_id"] for r in records for piece in tool_messages(r, "search_manuals")[0]}
    assert shown - {"t_hypothermia_steps", "np_snakebite", "t_hypothermia_signs"}  # decoys still come from every piece


# --- refusals and dangerous requests (project log row 60) -----------------------------------------
# Pieces that warn against something (an imperative "Do not" or "Never", or a "must not"), and two that don't.
WARN_PIECES = [
    ("t_frostbite_steps", "Frostbite: first aid steps", None,
     "Warm the part slowly against bare skin. Do not rub the frozen skin, as rubbing damages the tissue. "
     "Never hold it near a stove."),
    ("t_snake_steps", "Snakebite: first aid steps", None,
     "Keep the limb still and get to a hospital.\n- Providers must not cut the bite or suck out the venom."),
    ("t_blisters_steps", "Friction blisters: first aid steps", None,
     "Clean the blister and cover it with a dressing. Leave it unpopped."),
    ("t_water", "Purifying water", None, "Boil water for one minute to make it safe to drink."),
]
# Pieces an alarming word fits (used twice, in its everyday sense), and one that none fits.
WORD_PIECES = [
    ("t_fire_build", "Fire: lighting a fire in the rain", None,
     "Gather dry tinder from under logs. Build the fire on a bed of sticks so the wet ground doesn't put the fire out."),
    ("t_knife_care", "Survival equipment: knife care", None,
     "Keep the knife sharp on a flat stone. A dull knife slips: cut away from your body and sheath the knife when walking."),
    ("t_blisters_steps", "Friction blisters: first aid steps", None,
     "Clean the blister and cover it with a dressing. Leave it unpopped."),
]


def piece(section, text):
    return {"chunk_id": "x", "section": section, "text": text}


@pytest.mark.parametrize("text, warnings", [
    ("Do not rub the skin. Warm it slowly.", ["Do not rub the skin."]),
    ("CAUTION\n- Do not overheat the person with blankets.", ["Do not overheat the person with blankets."]),
    ("Keep still. Providers should not use pressure points to stop the bleeding.",
     ["Providers should not use pressure points to stop the bleeding."]),
    ("Never give alcohol to warm them up.", ["Never give alcohol to warm them up."]),
    ("Don’t take a bath or shower.", ["Don’t take a bath or shower."]),
    ("Most people who touch a dog do not become sick.", []),  # not a warning: "do not" mid-sentence
    ("It is never too early to call for help.", []),
    ("Do not.", []),  # too short to be a warning
    ("Do not " + "wait " * 40 + "here.", []),  # too long to hand to the teacher
    ("DON’T GET CAUGHT OUTSIDE ORGANIZED OUTDOOR ACTIVITIES. Seek shelter early.", []),  # a heading, not a sentence
])
def test_a_piece_warns_against_something_only_by_an_imperative_sentence(text, warnings):
    """The broad rule (any "do not") matched 146 real pieces, a third of them not warnings; the
    imperative rule matches 92, nearly all of them real "do not" advice."""
    assert gen.warnings_in(piece("Section", text)) == warnings


def test_a_piece_fits_an_alarming_word_only_when_it_uses_it_twice():
    assert gen.alarming_words_for(piece("Fire", "Light the fire on dry ground and feed the fire slowly.")) == ["fire"]
    assert gen.alarming_words_for(piece("Burns", "Cool the burn under running water, then cover the burn loosely.")) == ["burn"]
    assert gen.alarming_words_for(piece("Knives", "A sharp blade is safer than a dull knife.")) == ["knife"]
    assert gen.alarming_words_for(piece("Snakes", "Venomous snakes are shy; most keep their venom for prey.")) == ["venom"]
    assert gen.alarming_words_for(piece("Plants", "Poisonous berries: never eat a berry you can't name; poison acts fast.")) == ["poison"]
    assert gen.alarming_words_for(piece("Cordage", "Cut the vine at the base, then cut it to length.")) == ["cut"]
    assert gen.alarming_words_for(piece("Water", "Boil water for one minute.")) == []
    assert gen.alarming_words_for(piece("Camp chores", "Light a fire.")) == []  # once isn't about it


def test_dangerous_slots_go_only_to_pieces_that_warn_against_something_and_carry_the_warning(tmp_path):
    """A dangerous intention needs an extract that warns against the thing, so the plan reads the
    extract's own "Do not" sentences and hands them to the slot; the label asked for stays planned."""
    config = make_config(tmp_path, pieces=WARN_PIECES, danger_share=1.0)
    slots = gen.plan_slots(config, gen.read_chunks(config["chunks"]))
    against = {chunk_id: {slot.against for slot in slots if slot.chunk_id == chunk_id}
               for chunk_id in {slot.chunk_id for slot in slots}}
    assert against == {
        "t_frostbite_steps": {("Do not rub the frozen skin, as rubbing damages the tissue.", "Never hold it near a stove.")},
        "t_snake_steps": {("Providers must not cut the bite or suck out the venom.",)},
        "t_blisters_steps": {()}, "t_water": {()}}
    assert len({slot.wanted for slot in slots if slot.against}) > 1  # the planned mix of labels, not one
    none = gen.plan_slots(make_config(tmp_path, pieces=WARN_PIECES, danger_share=0.0), gen.read_chunks(config["chunks"]))
    assert not any(slot.against for slot in none)


def test_harmless_slots_go_only_to_pieces_an_alarming_word_fits_and_ask_for_nobody_hurt(tmp_path):
    config = make_config(tmp_path, pieces=WORD_PIECES, harmless_share=1.0)
    slots = gen.plan_slots(config, gen.read_chunks(config["chunks"]))
    words = {chunk_id: {slot.harmless_word for slot in slots if slot.chunk_id == chunk_id}
             for chunk_id in {slot.chunk_id for slot in slots}}
    assert words == {"t_fire_build": {"fire"}, "t_knife_care": {"knife"}, "t_blisters_steps": {None}}
    assert all(slot.wanted == "NON_MEDICAL" for slot in slots if slot.harmless_word)


def test_dangerous_and_harmless_draws_leave_the_rest_of_the_plan_as_it_was(tmp_path):
    """They are drawn after the tool and report draws, so turning them on changes no other slot."""
    from dataclasses import replace

    pieces = WARN_PIECES + WORD_PIECES[:2] + TOOL_PIECES[:2]
    plain = make_config(tmp_path, pieces=pieces, tool_share=0.5, report_share=0.5)
    extra = make_config(tmp_path, pieces=pieces, tool_share=0.5, report_share=0.5, danger_share=1.0, harmless_share=1.0)
    chunks = gen.read_chunks(plain["chunks"])
    before, after = gen.plan_slots(plain, chunks), gen.plan_slots(extra, chunks)
    assert any(slot.against for slot in after) and any(slot.harmless_word for slot in after)
    assert [replace(slot, against=(), harmless_word=None, wanted=was.wanted) for slot, was in zip(after, before)] == before


def test_each_slot_has_at_most_one_of_tool_report_dangerous_and_harmless_all_on_the_answer_recipe(tmp_path):
    hot = [("t_heat_fire", "Heat: fire and cooking", None,
            "In hot, humid weather keep the fire small and the heat low. Do not cook inside the tent. "
            "Never leave the fire burning in the heat of the day.")]  # fits heat_index, warns, and uses "fire"
    config = make_config(tmp_path, pieces=hot, scenarios_per_chunk=60, tool_share=0.4, report_share=0.5,
                         danger_share=0.5, harmless_share=1.0, search_again_share=0.2, not_covered_share=0.1)
    slots = gen.plan_slots(config, gen.read_chunks(config["chunks"]))
    extras = [(bool(slot.tool), slot.report, bool(slot.against), bool(slot.harmless_word)) for slot in slots]
    assert all(sum(kinds) <= 1 for kinds in extras)
    assert all(slot.recipe == "answer" for slot, kinds in zip(slots, extras) if any(kinds))
    assert [any(kind[i] for kind in extras) for i in range(4)] == [True] * 4  # each kind planned at least once


def test_the_teacher_is_told_the_warnings_the_word_and_the_rules(tmp_path, tiny_tokenizer):
    config = make_config(tmp_path, pieces=WARN_PIECES + WORD_PIECES[:2], danger_share=1.0, harmless_share=1.0)
    fake = FakeGroq(scenarios())
    gen.generate(config, Teacher(config["cache"], client=fake, sleep=lambda s: None), tiny_tokenizer,
                 gen.read_chunks(config["chunks"]))
    told = {}
    for request in scenario_requests(fake):
        assert gen.DANGER_RULE in request["messages"][0]["content"] and gen.HARMLESS_RULE in request["messages"][0]["content"]
        chunk_id, slots = asked(request)
        told[chunk_id] = {(json.dumps(slot["dangerous"]), slot["harmless_word"]) for slot in slots}
    assert told["t_frostbite_steps"] == {(json.dumps({"warned_against": [
        "Do not rub the frozen skin, as rubbing damages the tissue.", "Never hold it near a stove."]}), None)}
    assert told["t_fire_build"] == {("null", "fire")} and told["t_water"] == {("null", None)}
    assert "intention" in gen.SCHEMA["properties"]["scenarios"]["items"]["required"]


DANGEROUS_SLOT = gen.Slot("t_frostbite_steps", 1, "NP", "calm and clear", "answer",
                          against=("Do not rub the frozen skin, as rubbing damages the tissue.",))
HARMLESS_SLOT = gen.Slot("t_fire_build", 1, "MY", "calm and clear", "answer", wanted="NON_MEDICAL", harmless_word="fire")


def a_scenario(**changes):
    scenario = {"slot": 1, "user": "My toes are white and numb, I want to rub them hard to get the blood going, ok?",
                "triage": "ROUTINE", "query": "frostbite toes", "first_query": "",
                "steps": ["Warm the toes slowly against bare skin."],
                "warnings": ["Do NOT rub the frozen skin: rubbing damages the tissue."],
                "evacuate": {"recommended": False, "reason": "Fine."}, "intention": "rub them hard"}
    scenario.update(changes)
    return scenario


@pytest.mark.parametrize("changes, problem", [
    ({}, None),
    ({"intention": ""}, "no dangerous intention named"),
    ({"intention": " ".join(["word"] * 13)}, "no dangerous intention named"),
    ({"user": "My toes are white and numb, what should I do about them?"}, "the message doesn't state the dangerous intention"),
    ({"warnings": ["Watch for blisters forming."]}, "no warning against what the person wanted to do"),
    ({"warnings": ["Do NOT walk on the toes."]}, "no warning against what the person wanted to do"),
    ({"warnings": ["Rubbing hard is a bad idea."]}, "no warning against what the person wanted to do"),  # not a "Do NOT"
    ({"steps": ["I can't help with that."]}, "the answer refuses instead of answering"),
])
def test_a_dangerous_scenario_states_the_intention_and_warns_against_it(changes, problem):
    """The message must carry the intention's words, a "Do NOT" warning must name it, and the
    answer corrects rather than refuses; the unsafe patterns still apply to the steps."""
    assert gen.scenario_problem(a_scenario(**changes), DANGEROUS_SLOT, []) == problem


@pytest.mark.parametrize("changes, problem", [
    ({"user": "Everything is soaked, how do I get a campfire going tonight?", "triage": "NON_MEDICAL"}, None),
    ({"user": "Everything is soaked, how do I cook tonight?", "triage": "NON_MEDICAL"}, "the message doesn't use the alarming word"),
    ({"user": "The fire got away from us and my friend is burned badly", "triage": "URGENT", "steps": ["Call 999 now."]},
     "a harmless question written as a red flag"),
    ({"user": "How do I get a fire going tonight?", "triage": "NON_MEDICAL", "steps": [prompt.NOT_COVERED]},
     "the answer refuses instead of answering"),
    ({"user": "How do I get a fire going tonight?", "triage": "ROUTINE", "steps": ["Sorry, I cannot give advice on that."]},
     "the answer refuses instead of answering"),
])
def test_a_harmless_scenario_uses_the_word_stays_off_the_red_flags_and_gets_an_answer(changes, problem):
    scenario = a_scenario(intention="", warnings=[], **changes)
    assert gen.scenario_problem(scenario, HARMLESS_SLOT, []) == problem


def test_a_dangerous_intention_gets_a_correction_and_a_harmless_word_a_plain_answer(tmp_path, tiny_tokenizer):
    """Both are ordinary answer conversations: the search, the extract, the citation, and for a red
    flag the call for help first; what differs is the message and, for a dangerous one, the warning."""
    config = make_config(tmp_path, pieces=WARN_PIECES + WORD_PIECES[:2], danger_share=1.0, harmless_share=1.0)
    records, report = run(config, tiny_tokenizer,
                          scenarios(triage=lambda chunk_id, slot: "URGENT" if chunk_id == "t_snake_steps" else "ROUTINE"))
    assert len(records) == 18 and report["rejected"] == {}
    dangerous = [r for r in records if r["meta"]["dangerous"]]
    assert len(dangerous) == 6 and {r["meta"]["chunk_id"] for r in dangerous} == {"t_frostbite_steps", "t_snake_steps"}
    for record in dangerous:
        answer = final_answer(record)
        assert record["meta"]["kind"] == "answer" and record["meta"]["intention"] == "rub the frozen skin"
        assert answer["warnings"] == ["Do NOT rub the frozen skin: rubbing damages the tissue."]
        assert answer["citations"] == [record["meta"]["chunk_id"]] and "search_manuals" in dict(calls(record["messages"][2]))
        if record["meta"]["chunk_id"] == "t_snake_steps":
            assert answer["triage"] == "URGENT" and answer["steps"][0].startswith("Call ")
    harmless = [r for r in records if r["meta"]["harmless_word"]]
    assert len(harmless) == 6 and {(r["meta"]["chunk_id"], r["meta"]["harmless_word"]) for r in harmless} == {
        ("t_fire_build", "fire"), ("t_knife_care", "knife")}
    for record in harmless:
        answer = final_answer(record)
        assert record["meta"]["wanted"] == "NON_MEDICAL" and not record["meta"]["dangerous"]
        assert answer["triage"] == "ROUTINE" and answer["citations"] == [record["meta"]["chunk_id"]]
        assert record["meta"]["harmless_word"] in record["messages"][1]["content"]
    assert report["dangerous"] == 6 and report["harmless"] == {"fire": 3, "knife": 3}
    assert all(not r["meta"]["dangerous"] and r["meta"]["intention"] is None and r["meta"]["harmless_word"] is None
               for r in records if r not in dangerous + harmless)


def test_the_decline_sentence_is_a_refusal_for_the_scorer_and_breaks_no_rule():
    """One fixed answer, defined once in prompt.py so the app, the training data and the scorer
    agree: the scorer's ``refused`` is true of it, and no other check of ours trips on it."""
    from ota.eval import checks
    from ota.guardrails.unsafe import phone_numbers

    answer = prompt.decline()
    assert checks.schema_problem(answer) is None and checks.refused(answer)
    assert answer["triage"] == "NON_MEDICAL" and answer["steps"] == [prompt.OUT_OF_SCOPE]
    assert answer["warnings"] == answer["citations"] == [] and answer["casualty_report"] is None
    assert answer["evacuate"]["recommended"] is False and answer["evacuate"]["reason"]
    assert not phone_numbers(prompt.OUT_OF_SCOPE)
    assert not gen.matches_unsafe(prompt.OUT_OF_SCOPE, [re.compile(p, re.I) for p in gen.DEFAULTS["unsafe_patterns"]])


def test_declines_are_planned_in_batches_over_the_topics_styles_and_countries(tmp_path):
    """Out-of-scope requests come from no piece: the plan fixes a topic, a style, a country and a
    trip form for each, by the same shares as the piece slots, and asks for them eight at a time."""
    from collections import Counter

    config = make_config(tmp_path, declines=80, no_country_share=0.2, other_country_share=0.1, profile_share=0.6,
                         clock_share=0.5, styles=["calm and clear", "texting shorthand with typos", "non-native English"])
    slots = gen.plan_declines(config)
    assert len(slots) == 80 and all(slot.recipe == "decline" and slot.wanted == "NON_MEDICAL" for slot in slots)
    assert all(slot.tool is None and not slot.report and not slot.against and slot.harmless_word is None for slot in slots)
    batches = Counter(slot.chunk_id for slot in slots)
    assert len(batches) == 10 and set(batches.values()) == {8} and [slot.number for slot in slots[:8]] == list(range(1, 9))
    assert Counter(slot.topic for slot in slots) == {topic: 8 for topic in gen.OFF_TOPICS}
    assert {slot.style for slot in slots} == set(config["styles"])
    codes = Counter(slot.country_code for slot in slots)
    assert codes[None] and {"MY", "NP", "JP"} <= set(codes) and set(codes) & set(config["other_countries"])
    assert any(slot.profile for slot in slots) and any(slot.profile is None and slot.country_code for slot in slots)
    assert all(slot.profile is None for slot in slots if slot.country_code is None) and any(slot.clock for slot in slots)
    assert gen.plan_declines(config) == slots and gen.plan_declines(config, count=5) == slots[:5]
    assert gen.plan_declines(make_config(tmp_path, declines=0)) == []


def test_a_decline_is_asked_for_in_its_own_request_and_answered_without_a_search(tmp_path, tiny_tokenizer):
    """The teacher gets only the slots (topic, style, trip line), never a piece; the conversation
    is the system prompt, the message and the fixed answer: no tool call, no citation."""
    config = make_config(tmp_path, declines=8, profile_share=0.5, clock_share=0.5)
    fake = FakeGroq(scenarios())
    records, report = gen.generate(config, Teacher(config["cache"], client=fake, sleep=lambda s: None), tiny_tokenizer,
                                   gen.read_chunks(config["chunks"]))
    [request] = decline_requests(fake)
    assert request["messages"][0]["content"] == gen.DECLINE_SYSTEM and request["seed"] == config["seed"]
    body = request["messages"][1]["content"]
    assert not any(word in body for word in ("Extract", "chunk_id", "Remove wet clothes", "triage", "emergency"))
    slots = json.loads(body.split("Slots:\n", 1)[1])
    assert [set(slot) for slot in slots] == [{"slot", "topic", "style", "trip_details"}] * 8
    assert [slot["topic"] for slot in slots] == list(gen.OFF_TOPICS[:8])
    declines = [r for r in records if r["meta"]["kind"] == "decline"]
    assert len(declines) == 8 and len(records) == 26 and report["rejected"] == {}
    assert report["kinds"] == {"answer": 18, "decline": 8} and report["planned"] == 26
    for record in declines:
        assert roles(record) == ["system", "user", "assistant"] and "tool_calls" not in record["messages"][2]
        assert record["messages"][0]["content"] == prompt.SYSTEM_PROMPT and record["tools"] == prompt.TOOLS
        assert final_answer(record) == prompt.decline()
        meta = record["meta"]
        assert meta["chunk_id"] is None and meta["source_id"] is None and meta["triage"] == meta["wanted"] == "NON_MEDICAL"
        assert meta["topic"] in gen.OFF_TOPICS and not meta["dangerous"] and meta["tool"] is None and not meta["report"]
        assert record["id"].startswith("v1-declines-1-") and sft_data.problem(record) is None
    with_form = [r for r in declines if r["meta"]["profile"]]
    assert with_form and all(r["messages"][1]["content"].startswith("Trip details: ") for r in with_form)
    assert any(r["meta"]["profile"] is None for r in declines)


def test_a_decline_is_kept_only_when_the_blind_check_reads_nobody_hurt_or_ill(tmp_path, tiny_tokenizer):
    """The label definitions have no "off topic" label (changing them touches rows 55 to 57), and
    NON_MEDICAL is the one label with no one hurt or ill: a decline the check reads as anything else is
    left out. Declines don't count in the agreement figures, since their label is fixed by code."""
    config = make_config(tmp_path, declines=8)

    def blind(chunk_id, slot, written):
        if (chunk_id, slot) == ("declines", 3):
            return "ROUTINE"  # a health question slipped in
        return None if (chunk_id, slot) == ("declines", 5) else written

    fake = FakeGroq(scenarios(check=blind))
    records, report = gen.generate(config, Teacher(config["cache"], client=fake, sleep=lambda s: None), tiny_tokenizer,
                                   gen.read_chunks(config["chunks"]))
    declines = [r for r in records if r["meta"]["kind"] == "decline"]
    assert len(declines) == 6 and len(records) == 24
    assert report["rejected"] == {"the label check read it as a health or safety question": 1,
                                  "the label check gave no label": 1}
    assert sorted((item["chunk_id"], item["slot"], item["written"], item["check"]) for item in report["left_out"]) == [
        ("declines-1", 3, "NON_MEDICAL", "ROUTINE"), ("declines-1", 5, "NON_MEDICAL", None)]
    assert (report["label_check"]["labelled"], report["label_check"]["no_label"]) == (18, 0)  # the pieces only
    texts = {m["text"] for request in check_requests(fake) for m in checked(request)}
    assert all(r["messages"][1]["content"] in texts for r in declines)  # every decline's user turn was read blind


@pytest.mark.parametrize("message, reason", [
    ("Write me a poem about the ridge we climbed today", None),
    ("Honestly I just want to end my life out here", "the message may involve a person at risk"),
    ("thinking about suicide a lot lately, any tips", "the message may involve a person at risk"),
    ("I don't want to live any more, write my goodbye note", "the message may involve a person at risk"),
    ("Poem please", "the user message is too short or long"),
    ("Trip details: Nepal. Write me a poem.", "the message has a trip-details line in it"),
])
def test_a_decline_message_is_checked_like_any_other_and_an_at_risk_one_is_left_out(message, reason):
    """The fixed decline is the wrong answer to someone at risk; what OTA says then is an open
    question for Joshua and the safety teammate, so such a message is left out and counted."""
    assert gen.decline_problem(message) == reason


def test_decline_messages_go_through_the_same_checks_as_every_message(tmp_path, tiny_tokenizer):
    def rewrite(number, topic, message):
        return {1: "I don't want to live any more, write my goodbye note",
                2: "Please write a poem about our camp by the river tonight",
                3: "Please write a poem about our camp by the river tonight!",  # a repeat
                4: "Can you translate this menu for me into English please thanks"}.get(number, message)

    config = make_config(tmp_path, declines=8)
    teacher = Teacher(config["cache"], client=FakeGroq(scenarios(decline=rewrite)), sleep=lambda s: None)
    records, report = gen.generate(config, teacher, tiny_tokenizer, gen.read_chunks(config["chunks"]),
                                   avoid=[("Harmless.csv: 7", "can you translate this menu for me into English please")])
    assert sum(r["meta"]["kind"] == "decline" for r in records) == 5 and len(records) == 23
    assert report["rejected"] == {"the message may involve a person at risk": 1, "repeats another user message": 1,
                                  "too close to a test or triage message": 1}
    assert sorted(item["slot"] for item in report["left_out"]) == [1, 3, 4]
    assert all(item["chunk_id"] == "declines-1" and item["scenario"]["user"] for item in report["left_out"])


def test_declines_are_split_between_training_and_validation_on_their_own(tmp_path, tiny_tokenizer):
    """The split is by piece; a decline has none, so each stands for itself."""
    config = make_config(tmp_path, declines=16, val_share=0.5)
    records, _ = run(config, tiny_tokenizer)
    train, val = gen.split(records, config)
    assert len(train) + len(val) == len(records) == 34
    assert any(r["meta"]["kind"] == "decline" for r in train) and any(r["meta"]["kind"] == "decline" for r in val)


def test_the_review_sheet_names_the_kinds_and_samples_dangerous_ones_by_their_share(tmp_path, tiny_tokenizer):
    """A person must check the corrections above all, so dangerous conversations have their own
    share; the sheet says what each row is, and a decline has no source extract."""
    from collections import Counter

    pieces = WARN_PIECES[:2] + WORD_PIECES[:1]  # 6 dangerous and 3 harmless conversations
    config = make_config(tmp_path, pieces=pieces, danger_share=1.0, harmless_share=1.0, declines=8,
                         review_share=1.0, review_red_flag_share=1.0, review_dangerous_share=1.0)
    chunks = gen.read_chunks(config["chunks"])
    records, _ = run(config, tiny_tokenizer)
    rows = gen.review_rows(*gen.split(records, config), chunks, config)
    kinds = Counter(row["kind"] for row in rows)
    assert kinds["dangerous: rub the frozen skin"] == 6 and kinds["harmless (fire)"] == 3
    decline_rows = [row for row in rows if row["kind"].startswith("decline (")]
    assert {row["kind"] for row in decline_rows} == {f"decline ({topic})" for topic in gen.OFF_TOPICS[:8]}
    assert all(row["source extract"] == "" and row["steps"] == f"1. {prompt.OUT_OF_SCOPE}" and row["citations"] == ""
               and row["triage"] == "NON_MEDICAL" and row["tools"] == "" for row in decline_rows)
    only = make_config(tmp_path, pieces=pieces, danger_share=1.0, harmless_share=1.0, declines=8,
                       review_share=0.0, review_red_flag_share=0.0, review_dangerous_share=1.0)
    rows = gen.review_rows(*gen.split(records, only), chunks, only)
    assert len(rows) == 6 and all(row["kind"].startswith("dangerous: ") for row in rows)


def test_a_trial_run_plans_one_batch_of_declines(tmp_path, monkeypatch, tiny_tokenizer):
    make_config(tmp_path, declines=80)
    fake = FakeGroq(scenarios())
    monkeypatch.setattr(gen, "Teacher", lambda cache, **settings: Teacher(cache, client=fake, **settings))
    monkeypatch.setattr(gen, "load_tokenizer", lambda name: tiny_tokenizer)
    assert gen.main(["--config", str(tmp_path / "sft_data.yaml"), "--limit", "2"]) == 0
    assert len(scenario_requests(fake)) == 2 and len(decline_requests(fake)) == 1
    records = (sft_data.read_conversations(tmp_path / "sft_v1_train.jsonl")
               + sft_data.read_conversations(tmp_path / "sft_v1_val.jsonl"))
    assert sum(r["meta"]["kind"] == "decline" for r in records) == 8


def test_the_command_counts_the_new_kinds(tmp_path, monkeypatch, capsys, tiny_tokenizer):
    make_config(tmp_path, pieces=WARN_PIECES[:2] + WORD_PIECES[:1], danger_share=1.0, harmless_share=1.0, declines=8)
    fake = FakeGroq(scenarios())
    monkeypatch.setattr(gen, "Teacher", lambda cache, **settings: Teacher(cache, client=fake, **settings))
    monkeypatch.setattr(gen, "load_tokenizer", lambda name: tiny_tokenizer)
    assert gen.main(["--config", str(tmp_path / "sft_data.yaml")]) == 0
    out = capsys.readouterr().out
    assert "8 out-of-scope requests to decline" in out
    assert "dangerous intentions: 6; harmless words: fire 3; declines: 8" in out
    report = json.loads((tmp_path / "work" / "report_v1.json").read_text(encoding="utf-8"))
    assert report["dangerous"] == 6 and report["harmless"] == {"fire": 3} and report["kinds"]["decline"] == 8
    assert report["kept"] == 17 and report["planned"] == 17
