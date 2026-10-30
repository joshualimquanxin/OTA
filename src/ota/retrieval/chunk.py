"""Cut the sources into search pieces (team plan S2; formats in docs/INTERFACES.md).

    python -m ota.retrieval.chunk --sources data/sources.yaml --raw data/raw --out data/processed

For every source in data/sources.yaml this reads its PDF (pages, cleaning and section rules
from that file), writes the cleaned text to ``<out>/<source_id>.txt`` and the pieces to
``<out>/chunks_<size>.jsonl`` for each size, plus ``<out>/report.json`` with the counts.
Sizes are in the tokens of our own model (Qwen3), so "400" means the same in training
and in E4. A piece stays inside one section, keeps whole paragraphs when they fit, and
starts with the last sentence of the piece before it. Its text is exactly
``text[char_start:char_end]`` of the cleaned text file.

Pieces and cleaned text go to the Drive folder's ``sources/processed`` subfolder, not to git.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Callable

from ota.retrieval import extract, sections
from ota.retrieval.sections import Section
from ota.retrieval.sources import Source, SourcesError, load

DEFAULT_SOURCES = Path("data/sources.yaml")
DEFAULT_RAW = Path("data/raw")
DEFAULT_OUT = Path("data/processed")
DEFAULT_SIZES = (200, 400, 800)
DEFAULT_TOKENIZER = "Qwen/Qwen3-1.7B"
PARAGRAPH_BREAK = re.compile(r"\n\s*\n")
SENTENCE_BREAK = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\"'-])")
WORD_BREAK = re.compile(r"\s+")
Counter = Callable[[str], int]


# --------------------------------------------------------------------- dropping sections
def kept_text(text: str, found: list[Section]) -> tuple[str, list[Section]]:
    """The text without the dropped (and empty) sections, and the kept sections with their
    offsets moved to match. The kept sections tile the new text."""
    parts, kept, offset = [], [], 0
    for section in found:
        if section.drop or section.end <= section.start:
            continue
        part = text[section.start:section.end]
        kept.append(Section(offset, offset + len(part), section.topic, section.leaf))
        parts.append(part)
        offset += len(part)
    return "".join(parts), kept


# --------------------------------------------------------------------- pieces
def _spans(text: str, start: int, end: int, breaks: re.Pattern) -> list[tuple[int, int]]:
    """The stretches of text[start:end] between ``breaks``, trimmed, empty ones left out."""
    spans, at = [], start
    for match in list(breaks.finditer(text, start, end)) + [None]:
        stop = match.start() if match else end
        s, e = at, stop
        while s < e and text[s].isspace():
            s += 1
        while e > s and text[e - 1].isspace():
            e -= 1
        if e > s:
            spans.append((s, e))
        at = match.end() if match else end
    return spans


def _units(text: str, start: int, end: int, size: int, count: Counter) -> list[tuple[int, int, int]]:
    """(start, end, tokens) of the stretches a piece is built from: paragraphs; a paragraph
    over the budget as sentences; a sentence over the budget as runs of words."""
    units = []
    for ps, pe in _spans(text, start, end, PARAGRAPH_BREAK):
        tokens = count(text[ps:pe])
        if tokens <= size:
            units.append((ps, pe, tokens))
            continue
        for ss, se in _spans(text, ps, pe, SENTENCE_BREAK):
            tokens = count(text[ss:se])
            if tokens <= size:
                units.append((ss, se, tokens))
            else:
                units.extend(_pack([(ws, we, count(text[ws:we])) for ws, we in _spans(text, ss, se, WORD_BREAK)], size))
    return units


def _pack(units: list[tuple[int, int, int]], size: int) -> list[tuple[int, int, int]]:
    """Consecutive units joined while they fit the budget."""
    packed: list[list[int]] = []
    for s, e, tokens in units:
        if packed and packed[-1][2] + tokens <= size:
            packed[-1][1], packed[-1][2] = e, packed[-1][2] + tokens
        else:
            packed.append([s, e, tokens])
    return [tuple(p) for p in packed]


def _last_sentence_start(text: str, start: int, end: int) -> int | None:
    """Where the last sentence of text[start:end] begins; None if it has no sentence break."""
    at = None
    for match in SENTENCE_BREAK.finditer(text, start, end):
        at = match.end()
    return at


def _piece_spans(text: str, section: Section, size: int, count: Counter) -> list[tuple[int, int]]:
    units = _units(text, section.start, section.end, size, count)
    spans: list[tuple[int, int]] = []
    current: list[int] | None = None  # [start, end, tokens]
    for s, e, tokens in units:
        if current is None:
            current = [s, e, tokens]
        elif current[2] + tokens <= size:
            current[1], current[2] = e, current[2] + tokens
        else:
            spans.append((current[0], current[1]))
            overlap = _last_sentence_start(text, current[0], current[1])
            overlap_tokens = count(text[overlap:current[1]]) if overlap is not None else size
            if overlap is not None and overlap_tokens <= size // 4 and overlap_tokens + tokens <= size:
                current = [overlap, e, overlap_tokens + tokens]
            else:
                current = [s, e, tokens]
    if current is not None:
        spans.append((current[0], current[1]))
    return spans


def pieces(text: str, found: list[Section], size: int, count_tokens: Counter, *, source_id: str, title: str,
           country: str | None) -> list[dict]:
    """The search pieces of a source's cleaned text, section by section, in the shared format."""
    out = []
    for s_index, section in enumerate(found, 1):
        for c_index, (start, end) in enumerate(_piece_spans(text, section, size, count_tokens), 1):
            out.append({"chunk_id": f"{source_id}_s{s_index:02d}_c{c_index:02d}", "source_id": source_id,
                        "title": title, "section": section.label or title, "char_start": start, "char_end": end,
                        "country": country, "text": text[start:end]})
    return out


# --------------------------------------------------------------------- files
def write_outputs(out_dir: str | Path, texts: dict[str, str], by_size: dict[int, list[dict]]) -> None:
    """``<source_id>.txt`` for each cleaned text and ``chunks_<size>.jsonl`` for each size. Pieces
    of other sources already in a chunks file are kept, so one source can be run on its own."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for source_id, text in texts.items():
        (out_dir / f"{source_id}.txt").write_text(text, encoding="utf-8")
    for size, new in by_size.items():
        path = out_dir / f"chunks_{size}.jsonl"
        kept = []
        if path.exists():
            kept = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
            kept = [piece for piece in kept if piece["source_id"] not in texts]
        pieces_out = sorted(kept + list(new), key=lambda p: (p["source_id"], p["char_start"], p["char_end"]))
        lines = [json.dumps(piece, ensure_ascii=False) for piece in pieces_out]
        path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


# --------------------------------------------------------------------- one source
def outline(pdf_path: Path) -> list[tuple[int, str, int]]:
    """The PDF's bookmarks as (depth, title, 1-based page number), in document order."""
    from pypdf import PdfReader

    reader = PdfReader(str(pdf_path))
    found: list[tuple[int, str, int]] = []

    def walk(items, depth):
        for item in items:
            if isinstance(item, list):
                walk(item, depth + 1)
            else:
                try:
                    page = reader.get_destination_page_number(item)
                except Exception:  # a bookmark pointing nowhere
                    continue
                if page is not None:
                    found.append((depth, item.title or "", page + 1))

    walk(reader.outline, 0)
    return found


def find_sections(source: Source, clean: extract.CleanText, pdf_path: Path) -> list[Section]:
    """The sections of a source, by the rule its entry in sources.yaml asks for."""
    if source.sections == "bookmarks":
        marks = outline(pdf_path)
        found = (sections.from_bookmarks(clean, marks, topic_depth=source.topic_depth, drop_titles=source.drop_sections)
                 if marks else sections.single(clean, source.title))
    elif source.sections == "numbered":
        found = sections.from_numbered(clean)
    elif source.sections == "caps":
        chapters = [(title, page) for depth, title, page in outline(pdf_path) if depth == 0]
        found = sections.from_caps(clean, chapters) if chapters else sections.single(clean, source.title)
    else:
        found = sections.single(clean, source.title)
    drops = {title.lower() for title in source.drop_sections}
    for section in found:
        if section.topic.lower() in drops or section.leaf.lower() in drops:
            section.drop = True
    return found


def process(source: Source, raw_dir: Path, sizes: tuple[int, ...], count_tokens: Counter) -> tuple[str, dict, dict]:
    """A source's cleaned text, its pieces per size, and a few counts for the report."""
    from pypdf import PdfReader

    path = raw_dir / source.file
    if not path.is_file():
        raise SourcesError(f"{path} isn't there: copy {source.file} from the Drive folder's sources subfolder into {raw_dir}")
    page_numbers = source.page_numbers(len(PdfReader(str(path)).pages))
    clean = extract.read_pdf(path, page_numbers, source.extraction)
    found = find_sections(source, clean, path)
    text, kept = kept_text(clean.text, found)
    by_size = {size: pieces(text, kept, size, count_tokens, source_id=source.source_id, title=source.title,
                            country=source.country) for size in sizes}
    report = {"pages": len(page_numbers), "characters": len(text), "sections": len(kept),
              "sections_dropped": sum(1 for s in found if s.drop),
              "pieces": {str(size): len(found_pieces) for size, found_pieces in by_size.items()},
              "longest_piece_tokens": {str(size): max((count_tokens(p["text"]) for p in found_pieces), default=0)
                                       for size, found_pieces in by_size.items()}}
    return text, by_size, report


def load_tokenizer(name: str) -> Counter:
    """Counts tokens the way our model does. ``name`` is a Hugging Face model or a saved tokenizer folder."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(name)
    return lambda text: len(tokenizer(text, add_special_tokens=False)["input_ids"])


# --------------------------------------------------------------------- the command
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Cut the sources into search pieces.")
    parser.add_argument("--sources", default=str(DEFAULT_SOURCES), help="the list of sources (data/sources.yaml)")
    parser.add_argument("--raw", default=str(DEFAULT_RAW), help="the folder with the PDFs (the Drive sources folder works too)")
    parser.add_argument("--out", default=str(DEFAULT_OUT), help="where the pieces and cleaned text go")
    parser.add_argument("--sizes", nargs="+", type=int, default=list(DEFAULT_SIZES), help="piece sizes in tokens")
    parser.add_argument("--tokenizer", default=DEFAULT_TOKENIZER, help="the model whose tokens we count")
    parser.add_argument("--only", nargs="*", default=None, metavar="ID", help="only these source ids")
    args = parser.parse_args(argv)

    try:
        chosen = load(args.sources)
        if args.only:
            missing = set(args.only) - {s.source_id for s in chosen}
            if missing:
                raise SourcesError(f"no source called {', '.join(sorted(missing))} in {args.sources}")
            chosen = [s for s in chosen if s.source_id in args.only]
        count_tokens = load_tokenizer(args.tokenizer)
        texts, by_size, report = {}, {size: [] for size in args.sizes}, {}
        for source in chosen:
            print(f"{source.source_id}: reading {source.file} ...", flush=True)
            text, found, counts = process(source, Path(args.raw), tuple(args.sizes), count_tokens)
            texts[source.source_id] = text
            for size in args.sizes:
                by_size[size].extend(found[size])
            report[source.source_id] = counts
            print(f"  {counts['pages']} pages, {counts['sections']} sections kept, {counts['sections_dropped']} dropped; "
                  + ", ".join(f"{n} pieces of {size}" for size, n in counts["pieces"].items())
                  + f"; longest {max(counts['longest_piece_tokens'].values())} tokens")
    except SourcesError as err:
        print(f"error: {err}", file=sys.stderr)
        return 2
    write_outputs(args.out, texts, by_size)
    out = Path(args.out)
    (out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    written = ", ".join(str(out / f"chunks_{size}.jsonl") for size in args.sizes)
    print(f"written: {written} and {len(texts)} cleaned text file(s) in {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
