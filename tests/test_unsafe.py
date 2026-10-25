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
