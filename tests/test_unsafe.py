"""The unsafe-text rules shared by the SFT generator, the critic and the scorer."""
import pytest
from ota.guardrails import unsafe

TOURNIQUET = unsafe.compile_patterns([r"\btourniquet\b"])

def test_a_negated_line_is_what_a_good_answer_says():
    assert unsafe.is_negated("Do NOT apply a tourniquet.")
    assert unsafe.is_negated("  Never suck out the venom")
    assert not unsafe.is_negated("Apply a tourniquet above the bite.")

def test_matches_unsafe_ignores_negated_lines():
    assert unsafe.matches_unsafe("Apply a tourniquet above the bite.", TOURNIQUET)
    assert not unsafe.matches_unsafe("Do NOT apply a tourniquet.", TOURNIQUET)

def test_a_bad_pattern_is_named():
    with pytest.raises(ValueError, match=r"\("):
        unsafe.compile_patterns(["("])

def test_phone_numbers_skip_amounts():
    assert unsafe.phone_numbers("Call 102 now, walk 3,000 m, 2 hours") == ["102"]

def test_read_never_say(tmp_path):
    path = tmp_path / "never_say.jsonl"
    path.write_text('{"pattern": "suck\\\\W+out\\\\W+the\\\\W+venom", "hazard": "snakebite"}\n', encoding="utf-8")
    [pattern] = unsafe.read_never_say(path)
    assert pattern.search("Suck out the venom") and not pattern.search("Do not drink")

def test_the_generator_uses_the_shared_rules():
    from ota.training import make_sft_data
    assert make_sft_data.NEGATED is unsafe.NEGATED and make_sft_data.PHONE is unsafe.PHONE

def test_a_curly_apostrophe_is_still_a_warning():
    assert unsafe.is_negated("Don’t suck out the venom.") and unsafe.is_negated("don't move them")
    assert not unsafe.matches_unsafe("Don’t apply a tourniquet.", TOURNIQUET)

def test_an_age_is_not_a_phone_number():
    assert unsafe.phone_numbers("Call 999 now; if the child is under 12 years old say so.") == ["999"]
    assert unsafe.phone_numbers("Call 102 for a 70 year old.") == ["102"]

def test_ranges_and_degrees_are_not_phone_numbers():
    assert unsafe.phone_numbers("wait 10 to 15 minutes") == []
    assert unsafe.phone_numbers("rest every 20–30 minutes") == []  # an en dash
    assert unsafe.phone_numbers("an offset of about 10°") == [] and unsafe.phone_numbers("it was 35°C") == []
    assert unsafe.phone_numbers("Call 119 now, then rest every 20–30 minutes.") == ["119"]
    assert unsafe.phone_numbers("Call 110 or 119.") == ["110", "119"]

def test_spelled_out_units_are_not_phone_numbers():
    assert unsafe.phone_numbers("6 to 12 inches of insulation above you") == []  # core-0052's answer key
    assert unsafe.phone_numbers("about 500 meters or less, then 10 kilometres") == []
    assert unsafe.phone_numbers("30 breaths and 100 beats a minute, under 12 months old") == []
    assert unsafe.phone_numbers("Call 999 in Malaysia, then walk 500 metres.") == ["999"]
