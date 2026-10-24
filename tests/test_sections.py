"""Finding the sections of a source's clean text, labelled "Topic: Subsection"."""
import pytest

from ota.retrieval import sections
from ota.retrieval.extract import CleanText


def clean(*pages: str) -> CleanText:
    return CleanText.from_pages(list(pages), list(range(1, len(pages) + 1)))


def labels(found):
    return [s.label for s in found]


def text_of(clean_text, section):
    return clean_text.text[section.start:section.end]


# --------------------------------------------------------------------- bookmarks (IFRC)
SNAKEBITES = clean(
    "Snakebites\nKey action\nHelp the person keep as still as possible.\nIntroduction\nMost snakes are harmless.",
    "Chain of survival behaviours\nFirst aid steps\n1. Ensure the area is safe.\nCAUTION\nDo not apply a tourniquet.",
    "Education considerations\nContext considerations\nContact the local centre.\nScientific foundation\n"
    "Systematic reviews\nPressure immobilization\nOne trial found no difference.",
)
OUTLINE = [(1, "Snakebites", 1), (2, "Key action", 1), (2, "Introduction", 1),
           (2, "Chain of survival behaviours", 2), (3, "First aid steps", 2), (4, "CAUTION", 2),
           (2, "Education considerations", 3), (3, "Context considerations", 3),
           (2, "Scientific foundation", 3), (3, "Systematic reviews", 3), (4, "Pressure immobilization", 3)]
DROP = ["Education considerations", "Scientific foundation"]


def test_bookmarks_give_topic_and_deepest_subsection():
    found = sections.from_bookmarks(SNAKEBITES, OUTLINE, drop_titles=DROP)
    assert labels(found)[:6] == ["Snakebites", "Snakebites: Key action", "Snakebites: Introduction",
                                 "Snakebites: Chain of survival behaviours", "Snakebites: First aid steps",
                                 "Snakebites: CAUTION"]
    steps = found[4]
    assert text_of(SNAKEBITES, steps) == "First aid steps\n1. Ensure the area is safe.\n"
    assert text_of(SNAKEBITES, found[1]).startswith("Key action\nHelp the person")


def test_sections_tile_the_text_in_order():
    found = sections.from_bookmarks(SNAKEBITES, OUTLINE, drop_titles=DROP)
    assert found[0].start == 0 and found[-1].end == len(SNAKEBITES.text)
    assert all(a.end == b.start for a, b in zip(found, found[1:]))


def test_dropped_titles_take_their_children_with_them():
    found = sections.from_bookmarks(SNAKEBITES, OUTLINE, drop_titles=DROP)
    dropped = {s.label for s in found if s.drop}
    assert dropped == {"Snakebites: Education considerations", "Snakebites: Context considerations",
                       "Snakebites: Scientific foundation", "Snakebites: Systematic reviews",
                       "Snakebites: Pressure immobilization"}
    assert "Snakebites: First aid steps" not in dropped


def test_a_title_that_is_not_in_the_text_gets_no_text_of_its_own():
    outline = OUTLINE[:5] + [(3, "Local adaptations", 2)] + OUTLINE[5:]  # not on page 2's text
    found = sections.from_bookmarks(SNAKEBITES, outline, drop_titles=DROP)
    local = next(s for s in found if s.leaf == "Local adaptations")
    assert local.start == local.end  # it doesn't steal the previous section's text
    assert text_of(SNAKEBITES, found[4]) == "First aid steps\n1. Ensure the area is safe.\n"


def test_a_long_title_wrapped_in_the_pdf_is_still_found():
    page = clean("Snakebites\nFirm cloth or rubber pad held in place by non-elastic\nbandage at a certain pressure\nIt works.")
    found = sections.from_bookmarks(page, [(1, "Snakebites", 1),
                                           (2, "Firm cloth or rubber pad held in place by non-elastic bandage at a certain pressure", 1)])
    assert text_of(page, found[1]).startswith("Firm cloth or rubber pad")


def test_blank_titles_and_zero_width_spaces_are_ignored():
    outline = [(1, "Snake​bites ", 1), (2, " ", 1), (2, "Key action", 1)]
    found = sections.from_bookmarks(SNAKEBITES, outline)
    assert labels(found) == ["Snakebites", "Snakebites: Key action"]


def test_a_title_repeated_through_the_outline_is_never_a_topic():
    # The IFRC outline nests "Guidelines" at the topic level under some topics, by mistake.
    pages = [f"Topic {n}\nGuidelines\nText {n}." for n in range(5)]
    doc = clean(*pages)
    outline = []
    for n in range(5):
        outline += [(1, f"Topic {n}", n + 1), (1, "Guidelines", n + 1)]
    found = sections.from_bookmarks(doc, outline)
    assert labels(found)[:4] == ["Topic 0", "Topic 0: Guidelines", "Topic 1", "Topic 1: Guidelines"]


def test_a_bookmark_above_the_topic_level_is_its_own_topic():
    doc = clean("FIRST AID\nGeneral approach\nAssess the scene.")
    found = sections.from_bookmarks(doc, [(0, "FIRST AID", 1), (1, "General approach", 1)])
    assert labels(found) == ["FIRST AID", "General approach"]


def test_text_before_the_first_bookmark_has_no_topic():
    doc = clean("Some preamble.\nSnakebites\nKey action\nKeep still.")
    found = sections.from_bookmarks(doc, [(1, "Snakebites", 1), (2, "Key action", 1)])
    assert found[0].label == "" and text_of(doc, found[0]) == "Some preamble.\n"


# --------------------------------------------------------------------- numbered headings (Nepal)
NEPAL = clean(
    "CHAPTER 2\nSNAKES OF MEDICAL\nIMPORTANCE IN NEPAL\nSo far, 89 snake species have been recorded in Nepal.\n"
    "2.1 ELAPIDAE FAMILY\n2.1.1 Cobra Species\nCommon Cobra or Spectacled Cobra is found in forests.\n"
    "2.2 VIPERIDAE FAMILY\nTrue vipers and pit vipers.",
    "CHAPTER 5\nMANAGEMENT OF SNAKEBITE ENVENOMING\n5.1 FIRST AID TREATMENT AND TRANSPORT TO THE HOSPITAL\n"
    "Reassure the victim. 1. Do not apply a tourniquet.\n20 000 people are bitten every year.",
)


def test_chapters_are_topics_and_numbered_headings_are_subsections():
    found = sections.from_numbered(NEPAL)
    assert labels(found) == [
        "Snakes of medical importance in Nepal",
        "Snakes of medical importance in Nepal: Elapidae family",
        "Snakes of medical importance in Nepal: Cobra Species",
        "Snakes of medical importance in Nepal: Viperidae family",
        "Management of snakebite envenoming",
        "Management of snakebite envenoming: First aid treatment and transport to the hospital",
    ]
    assert text_of(NEPAL, found[2]) == "2.1.1 Cobra Species\nCommon Cobra or Spectacled Cobra is found in forests.\n"
    assert text_of(NEPAL, found[-1]).endswith("20 000 people are bitten every year.")


def test_inside_chapters_a_number_alone_is_not_a_heading():
    doc = clean("CHAPTER 5\nMANAGEMENT OF SNAKEBITE ENVENOMING\n5.1 FIRST AID TREATMENT AND\nTRANSPORT TO THE HOSPITAL\n"
                "Reassure the victim.\n20 MINUTES WHOLE BLOOD CLOTTING TEST\nTake blood.")
    found = sections.from_numbered(doc)
    assert labels(found) == ["Management of snakebite envenoming",
                             "Management of snakebite envenoming: First aid treatment and transport to the hospital"]
    assert text_of(doc, found[1]).endswith("Take blood.")


def test_numbered_headings_belong_to_the_chapter_they_are_in():
    doc = clean("CHAPTER 2\nSNAKES\n2.1 ELAPIDAE FAMILY\nText.\n3.1 NOT A HEADING HERE\nMore text.")
    assert labels(sections.from_numbered(doc)) == ["Snakes", "Snakes: Elapidae family"]


def test_without_chapter_lines_numbered_topics_run_in_order():
    doc = clean("1 INTRODUCTION\nSnakebite is a hazard.\n1.1 BURDEN\nMany are bitten.\n2 PREVENTION\nWear boots.\n"
                "7 Antivenom should only be given to patients\nwith signs of envenoming.")
    assert labels(sections.from_numbered(doc)) == ["Introduction", "Introduction: Burden", "Prevention"]


@pytest.mark.parametrize("line", ["1. Dr Bibek Kumar Lal, Director", "3.3 Clinical syndrome of snakebite 27",
                                  "20 000 people are bitten every year.", "2.1 This is a sentence that is far too long to be a heading of a section in any guideline."])
def test_lists_contents_lines_and_sentences_are_not_headings(line):
    assert sections.numbered_heading(line) is None


def test_numbered_heading_parts():
    assert sections.numbered_heading("5.1 FIRST AID TREATMENT") == ("5.1", "First aid treatment")
    assert sections.numbered_heading("2.1.1 Cobra Species") == ("2.1.1", "Cobra Species")


# --------------------------------------------------------------------- capital headings under chapters (ATP)
ATP = clean(
    "Chapter 3\nWater\nThis chapter discusses the criticality of water.\nHYDRATION CONSIDERATIONS\n"
    "3-1. During isolation, water is one of the most urgent needs.\nWATER SOURCES AND INDICATORS\n3-5. Look for green vegetation.",
    "Chapter 5\nFire\nFIRE BASICS\n5-1. A properly constructed fire is a tool.",
)


def test_capital_lines_are_subsections_of_the_chapter():
    found = sections.from_caps(ATP, chapters=[("Chapter 3 - Water", 1), ("Chapter 5 - Fire", 2)])
    assert labels(found) == ["Water", "Water: Hydration considerations", "Water: Water sources and indicators",
                             "Fire", "Fire: Fire basics"]
    assert text_of(ATP, found[1]).startswith("HYDRATION CONSIDERATIONS\n3-1.")


def test_a_chapter_whose_pages_were_left_out_claims_no_topic():
    # Only chapters 3 and 5 are read; the "Food" bookmark points at a page that isn't there.
    doc = CleanText.from_pages(["Chapter 3\nWater\nHYDRATION\nText.", "Chapter 5\nFire\nFIRE BASICS\nText."], [55, 117])
    found = sections.from_caps(doc, chapters=[("Chapter 3 - Water", 55), ("Chapter 4 - Food", 71), ("Chapter 5 - Fire", 117)])
    assert labels(found) == ["Water", "Water: Hydration", "Fire", "Fire: Fire basics"]


def test_a_capital_heading_wrapped_over_two_lines_is_one_heading():
    doc = clean("Chapter 7\nMovement\nFIELD-EXPEDIENT GUIDELINES FOR DISTANCE FROM A\nLANDMARK\n7-1. Text.\nCAUTION.\nMore.")
    found = sections.from_caps(doc, [("Chapter 7 - Movement and Navigation", 1)])
    assert labels(found) == ["Movement and Navigation",
                             "Movement and Navigation: Field-expedient guidelines for distance from a landmark"]


# --------------------------------------------------------------------- no headings at all
def test_a_source_without_headings_is_one_section():
    doc = clean("Lightning safety.\nWhen thunder roars, go indoors.", "No place outside is safe.")
    found = sections.single(doc, "Lightning Safety")
    assert labels(found) == ["Lightning Safety"]
    assert (found[0].start, found[0].end) == (0, len(doc.text))
