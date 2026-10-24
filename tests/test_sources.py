"""The list of sources the chunker reads (data/sources.yaml)."""
import pytest

from ota.retrieval import sources

GOOD = """
sources:
  - id: ifrc2025
    title: IFRC Guidelines 2025
    file: ifrc2025.pdf
    pages: "111-522"
    sections: bookmarks
    topic_depth: 1
    drop_sections: [Education considerations, Scientific foundation]
  - id: atp3-50-21
    title: US Army Survival ATP 3-50.21
    file: atp3-50-21.pdf
    pages: "55-70, 117-194"
    sections: caps
  - id: np_snakebite_2019
    title: National Guidelines for Snakebite Management in Nepal (2019)
    file: np_snakebite_2019.pdf
    country: NP
    sections: numbered
    extraction: plain
  - id: nws_lightning
    title: NWS Lightning Safety
    file: nws_lightning.pdf
"""


def write(tmp_path, text):
    path = tmp_path / "sources.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def test_every_setting_is_read_with_defaults_for_the_rest(tmp_path):
    found = sources.load(write(tmp_path, GOOD))
    assert [s.source_id for s in found] == ["ifrc2025", "atp3-50-21", "np_snakebite_2019", "nws_lightning"]
    ifrc, atp, nepal, nws = found
    assert ifrc.page_numbers(total=594) == list(range(111, 523))
    assert atp.page_numbers(total=228) == list(range(55, 71)) + list(range(117, 195))
    assert nepal.pages is None and nepal.page_numbers(total=3) == [1, 2, 3]
    assert nepal.country == "NP" and nepal.extraction == "plain"
    assert ifrc.drop_sections == ["Education considerations", "Scientific foundation"]
    assert (nws.sections, nws.country, nws.topic_depth, nws.drop_sections, nws.extraction) == ("none", None, 1, [], "layout")


@pytest.mark.parametrize("bad, message", [
    ("sources:\n  - id: a\n    title: A\n    file: a.pdf\n    colour: red\n", "colour"),
    ("sources:\n  - id: a\n    file: a.pdf\n", "title"),
    ("sources:\n  - id: a\n    title: A\n    file: a.pdf\n    sections: magic\n", "sections"),
    ("sources:\n  - id: a\n    title: A\n    file: a.pdf\n    pages: ten\n", "pages"),
    ("sources:\n  - id: a\n    title: A\n    file: a.pdf\n    country: Nepal\n", "country"),
    ("sources:\n  - id: a\n    title: A\n    file: a.pdf\n  - id: a\n    title: B\n    file: b.pdf\n", "twice"),
    ("just text\n", "sources"),
], ids=["unknown key", "missing title", "bad sections", "bad pages", "bad country", "repeated id", "not a list"])
def test_a_mistake_in_the_file_is_an_error_that_names_it(tmp_path, bad, message):
    with pytest.raises(sources.SourcesError, match=message):
        sources.load(write(tmp_path, bad))


def test_page_ranges():
    assert sources.parse_pages("5") == [(5, 5)]
    assert sources.parse_pages("3-5, 9") == [(3, 5), (9, 9)]
    assert sources.parse_pages("13-") == [(13, None)]  # open-ended: from page 13 to the last page
    assert sources.parse_pages(None) is None
    assert sources.Source("a", "A", "a.pdf", pages=[(13, None), (2, 3)]).page_numbers(total=15) == [2, 3] + list(range(13, 16))
