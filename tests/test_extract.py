"""Turning a PDF's pages into clean text (docs/INTERFACES.md, "Cleaned source text")."""
from ota.retrieval import extract


# --------------------------------------------------------------------- one line
def test_ligatures_and_zero_width_spaces_are_fixed():
    assert extract.clean_line("ﬁrst  aid  for  snake​bites") == "first aid for snakebites"


def test_layout_indentation_and_double_spaces_go():
    assert extract.clean_line("           Most  snakes  are  harmless  to  humans.  ") == "Most snakes are harmless to humans."


def test_bullet_glyphs_become_dashes():
    # IFRC uses ●, the army manual's symbol font comes out as "z" and "x" (two or more spaces after it).
    assert extract.clean_line("    ●   Wear appropriate footwear.") == "- Wear appropriate footwear."
    assert extract.clean_line("             z     Do not eat snow.") == "- Do not eat snow."
    assert extract.clean_line("                 x  Snow and ice") == "- Snow and ice"
    assert extract.clean_line("z is the last letter") == "z is the last letter"  # one space: a word, not a bullet


# --------------------------------------------------------------------- one page
def test_blank_lines_collapse_and_edges_are_trimmed():
    assert extract.page_lines("\n\n  Heading\n\n\n\nBody line.\n  \n") == ["Heading", "", "Body line."]


def test_a_word_broken_at_a_line_end_is_joined():
    assert extract.join_lines(["mild hypo-", "thermia is common."]) == "mild hypothermia is common."
    assert extract.join_lines(["a well-", "Known risk"]) == "a well-\nKnown risk"  # a capital: a real hyphen


# --------------------------------------------------------------------- many pages
def pages_with_running_lines():
    return [["Chapter 3", "", f"Line {n} opens this page.", *[f"Paragraph {i} on page {n}." for i in range(5)],
             f"3-{n}   ATP 3-50.21   September 2018"] for n in range(1, 6)]


def test_lines_repeated_at_the_top_or_bottom_of_pages_are_removed():
    cleaned = extract.clean_pages(pages_with_running_lines())
    assert len(cleaned) == 5
    for n, text in enumerate(cleaned, 1):
        assert "Chapter 3" not in text
        assert "ATP 3-50.21" not in text
        assert text.startswith(f"Line {n} opens this page.")
        assert f"Paragraph 4 on page {n}." in text  # body text at the bottom of the page stays


def test_page_numbers_on_their_own_line_are_removed():
    pages = [["19", "Some text on the page.", "ix"], ["20", "More text.", "x"]]
    assert extract.clean_pages(pages) == ["Some text on the page.", "More text."]


def test_a_heading_at_the_top_of_one_page_is_kept():
    pages = pages_with_running_lines()
    pages[2].insert(0, "Guidelines")  # appears first on a single page: a heading, not a running header
    assert extract.clean_pages(pages)[2].startswith("Guidelines")


def test_a_subsection_heading_that_opens_a_few_pages_is_not_a_running_header():
    # IFRC's 56 topics each start a page with their title and "Key action"; the footer is on every page.
    pages = [[f"Topic {n}", "Key action", f"Body of page {n}.", "FIRST AID"] if n % 5 == 0
             else [f"Body line {n} starts here.", f"More body {n}.", "FIRST AID"] for n in range(20)]
    cleaned = extract.clean_pages(pages)
    assert all("FIRST AID" not in text for text in cleaned)
    assert cleaned[0].startswith("Topic 0\nKey action")


def test_few_pages_keep_everything():
    pages = [["Snakebites", "Key action", "Keep still."], ["Hypothermia", "Key action", "Warm them."]]
    assert extract.clean_pages(pages) == ["Snakebites\nKey action\nKeep still.", "Hypothermia\nKey action\nWarm them."]


def test_the_cleaned_text_records_where_each_page_starts():
    clean = extract.CleanText.from_pages(["First page text.", "", "Third page text."], page_numbers=[4, 5, 6])
    assert clean.text == "First page text.\n\nThird page text."
    assert clean.pages == [4, 6]  # an empty page (a figure) is left out
    assert [clean.text[start:start + 5] for start in clean.page_starts] == ["First", "Third"]
    assert clean.page_start(6) == clean.page_starts[1]
    assert clean.page_start(5) == clean.page_starts[1]  # a missing page points at the next one
