import pytest

from ota.agent.country import backed_code, named_in
from ota.app.places import PLACES


@pytest.mark.parametrize("text, codes", [
    ("We're in Nepal", {"NP"}),
    ("heat stroke near kuala lumpur", {"MY"}),
    ("Stuck on the way up Fuji", {"JP"}),
    ("We flew from Japan to Nepal", {"JP", "NP"}),
    ("My friend is bleeding", set()),
])
def test_named_in_finds_the_countries_a_message_names(text, codes):
    assert named_in(text) == codes


def test_a_word_that_only_contains_a_name_does_not_count():
    assert named_in("my fujifilm camera got wet") == set()


@pytest.mark.parametrize("country", PLACES)
def test_every_place_in_the_trip_form_points_at_its_country(country):
    for place in PLACES[country]:
        assert named_in(place) == {country}, place


def test_with_nothing_to_go_on_a_guess_gets_no_country():
    assert backed_code("MY", "My sister fainted", None) is None


def test_an_empty_form_is_nothing_to_go_on():
    assert backed_code("MY", "My sister fainted", {"country": ""}) is None


def test_the_form_backs_the_country_it_names():
    assert backed_code("NP", "My head hurts", {"country": "NP"}) == "NP"


def test_the_message_backs_the_country_it_names():
    assert backed_code("JP", "We're in Japan", None) == "JP"


def test_a_country_the_person_only_mentions_does_not_replace_the_forms():
    assert backed_code("NP", "We flew in from Japan yesterday", {"country": "NP"}) == "NP"


def test_the_model_can_follow_the_message_over_an_old_form():
    assert backed_code("JP", "We're in Japan now", {"country": "NP"}) == "JP"


def test_a_guess_gives_way_to_the_country_in_the_message():
    assert backed_code("MY", "We're in Japan", {"country": "NP"}) == "JP"


def test_a_guess_gives_way_to_the_form():
    assert backed_code("MY", "My head hurts", {"country": "NP"}) == "NP"


def test_a_guess_with_two_countries_in_the_message_and_no_form_gets_no_country():
    assert backed_code("MY", "From Japan to Nepal today", None) is None
