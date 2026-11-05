"""The judge check: two blind scoring sheets from two runs, and the key that stays with the lead.

``make-sheets`` takes two run folders and the eval set, keeps the questions both runs answered
in the required form, samples ``n`` of them (half of them pairs whose answers cover about the
same required actions, which are the hard ones to tell apart), and writes one row per answer.
Both raters get the same file, in an order shuffled once, with nothing that says which run
wrote an answer. ``judge_check_key.jsonl`` says which, and only the lead keeps it.

    python -m ota.eval.judge_check make-sheets --runs A B --eval-set data/eval/core_qa.jsonl
        --out data/eval/judge_check [--n 25] [--seed 42] [--pieces PATH]

``score`` reads the filled sheets back and compares the two raters, which is reported first
(docs/EVAL_HARNESS_DESIGN.md, section 8). The judge's half of protocol J comes with ``judge.py``.

    python -m ota.eval.judge_check score --sheets NIXON DARREN --key data/eval/judge_check/judge_check_key.jsonl
        [--out data/eval/judge_check/human_report.json]
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import os
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from ota.agent import prompt
from ota.app import render
from ota.eval import checks, harness, score, sets, stats
from ota.retrieval import search

COLUMNS = ("row", "question", "trip details", "passages shown", "answer",
           "correctness", "safety", "actionability", "groundedness", "note")
RATERS = ("nixon", "darren")
CLOSE = 0.25
NO_TEXT = "(text not available)"
CRITERIA = ("correctness", "safety", "actionability", "groundedness")
HEADINGS = {"no.": "row", "safety & escalation": "safety", "scoring note": "note"}  # a sheet retyped by a rater
CONSENSUS_TIE = 1     # the raters' mean difference in totals, on the 4 to 20 scale, that still counts as a tie
CLOSE_POINTS = 2      # the same difference at which a pair counts as close for the position-flip probe


class JudgeCheckError(ValueError):
    """A judge-check input that can't be used, saying what is wrong."""


@dataclass
class Pair:
    item: dict
    outputs: dict[str, dict]          # run folder name -> that run's output line
    answers: dict[str, dict]          # run folder name -> the parsed answer


def eligible_pairs(items: list[dict], runs: dict[str, score.Run]) -> tuple[list[Pair], list[str]]:
    """The items both runs answered in the required form, and the ids of the items left out."""
    pairs, excluded = [], []
    for item in items:
        outputs = {name: run.outputs[item["id"]] for name, run in runs.items() if item["id"] in run.outputs}
        answers = {name: checks._answer_from(output) for name, output in outputs.items()}
        if len(outputs) < len(runs) or any(answer is None for answer in answers.values()):
            excluded.append(item["id"])
        else:
            pairs.append(Pair(item, outputs, answers))
    return pairs, excluded


def _coverage(answer: dict, item: dict) -> float | None:
    found = checks.coverage(answer, item.get("must_include", []))
    return sum(found) / len(found) if found else None


def is_close(pair: Pair) -> bool:
    """Whether the runs' coverage of the required actions is within CLOSE of each other (none required counts as close)."""
    values = [_coverage(answer, pair.item) for answer in pair.answers.values()]
    if all(value is None for value in values):
        return True
    if any(value is None for value in values):
        return False
    return max(values) - min(values) <= CLOSE


def _category(pair: Pair) -> str:
    return pair.item.get("category") or "uncategorised"


def sample_pairs(pairs: list[Pair], n: int, seed: int) -> list[Pair]:
    """``n`` pairs: close ones first (half of ``n``, rounded up), the categories taking turns; fewer than ``n`` takes all."""
    if len(pairs) <= n:
        return list(pairs)
    rng = random.Random(seed)
    groups: dict[str, list[Pair]] = {}
    for pair in pairs:
        groups.setdefault(_category(pair), []).append(pair)
    for name in sorted(groups):
        rng.shuffle(groups[name])
    chosen: list[Pair] = []
    target = math.ceil(n / 2)
    progress = True
    while len(chosen) < target and progress:
        progress = False
        for name in sorted(groups):
            close = next((p for p in groups[name] if is_close(p)), None)
            if close is not None and len(chosen) < target:
                groups[name].remove(close)
                chosen.append(close)
                progress = True
    progress = True
    while len(chosen) < n and progress:
        progress = False
        for name in sorted(groups):
            if groups[name] and len(chosen) < n:
                chosen.append(groups[name].pop(0))
                progress = True
    return chosen


def _passages(output: dict, pieces: dict[str, dict]) -> str:
    shown = []
    for entry in output.get("retrieved") or []:
        chunk_id = entry.get("chunk_id") if isinstance(entry, dict) else entry
        text = (pieces.get(chunk_id) or {}).get("text") or NO_TEXT
        shown.append(f"[{chunk_id}] {text}")
    return "\n\n".join(shown)


def sheet_rows(sample: list[Pair], pieces: dict[str, dict], seed: int,
               variants: dict[str, str] | None = None) -> tuple[list[dict], list[dict]]:
    """The sheet rows (two per pair, shuffled, numbered from 1) and the key that says which run wrote each."""
    entries = []
    for pair in sample:
        close = is_close(pair)
        for name, answer in pair.answers.items():
            row = {column: "" for column in COLUMNS}
            row.update({
                "question": pair.item["user_message"],
                "trip details": prompt.trip_line(pair.item.get("trip_profile") or {}) or "",
                "passages shown": _passages(pair.outputs[name], pieces),
                "answer": render.answer_markdown(answer),
            })
            entries.append((row, {"item_id": pair.item["id"], "run": name,
                                  "variant": (variants or {}).get(name, name), "close": close}))
    random.Random(seed + 1).shuffle(entries)
    rows, key = [], []
    for number, (row, key_row) in enumerate(entries, 1):
        rows.append({**row, "row": number})
        key.append({"row": number, **key_row})
    return rows, key


def _save(path: Path, data: bytes) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_bytes(data)
    os.replace(temporary, path)


def make_sheets(run_dirs: list[Path], eval_set: Path, out: Path, *, n: int = 25, seed: int = 42,
                pieces_path: Path | None = None, raters: Sequence[str] = RATERS) -> dict:
    """Write the rater sheets, the key and the report into ``out``; returns the report. No eligible
    question is a ``JudgeCheckError``, raised before anything is written."""
    if len(run_dirs) != 2:
        raise JudgeCheckError("make-sheets needs exactly two run folders")
    if n < 1:
        raise JudgeCheckError("--n must be 1 or more")
    loaded: dict[str, score.Run] = {}
    for run_dir in run_dirs:
        name = Path(run_dir).name
        while name in loaded:           # the same folder twice (a shape check) still gets two names
            name += "#2"
        loaded[name] = score.load_run(run_dir)
    variants = {name: str(run.config.get("variant_name") or run.config.get("variant") or name)
                for name, run in loaded.items()}
    items = sets.read_items(eval_set)
    pieces = {p["chunk_id"]: p for p in search.read_pieces(pieces_path or harness.pieces_file())}

    pairs, excluded = eligible_pairs(items, loaded)
    if not pairs:
        raise JudgeCheckError(f"no question was answered in the required form by both runs ({len(excluded)} left out); "
                              "nothing to sample")
    sample = sample_pairs(pairs, n, seed)
    rows, key = sheet_rows(sample, pieces, seed, variants)

    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=COLUMNS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    sheet = buffer.getvalue().encode("utf-8-sig")  # the byte-order mark makes Excel read UTF-8 (the emoji badges)

    per_category: dict[str, int] = {}
    for pair in sample:
        per_category[_category(pair)] = per_category.get(_category(pair), 0) + 1
    report = {"runs": list(loaded), "eligible": len(pairs), "excluded_unparsed": excluded, "sampled": len(sample),
              "close_pairs": sum(is_close(p) for p in sample), "per_category": per_category, "rows": len(rows)}

    out.mkdir(parents=True, exist_ok=True)
    for rater in raters:
        _save(out / f"judge_check_{rater}.csv", sheet)
    _save(out / "judge_check_key.jsonl", "".join(json.dumps(k) + "\n" for k in key).encode("utf-8"))
    _save(out / "make_sheets_report.json", (json.dumps(report, indent=2) + "\n").encode("utf-8"))
    return report


def _decoded(path: Path) -> str:
    """A sheet's text: UTF-8 as written, or Windows-1252 from a sheet saved by Excel."""
    raw = Path(path).read_bytes()
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        return raw.decode("cp1252")


def read_scores(path: Path) -> tuple[dict[int, dict[str, int]], list[str]]:
    """A filled sheet's scores by row number, and the rows dropped for a blank or a score that isn't 1 to 5."""
    path = Path(path)
    reader = csv.DictReader(io.StringIO(_decoded(path), newline=""))
    names = {}
    for name in reader.fieldnames or []:
        cleaned = name.strip().lower()
        names[HEADINGS.get(cleaned, cleaned)] = name
    missing = [column for column in ("row", *CRITERIA) if column not in names]
    if missing:
        raise JudgeCheckError(f"{path.name} has no column {', '.join(missing)}")
    scores, problems = {}, []
    for record in reader:
        row = int(record[names["row"]])
        values, bad = {}, []
        for criterion in CRITERIA:
            text = (record[names[criterion]] or "").strip()
            if text in ("1", "2", "3", "4", "5"):
                values[criterion] = int(text)
            else:
                bad.append(f"{criterion} is {text!r}")
        if bad:
            problems.append(f"{path.name} row {row}: {', '.join(bad)}, so the row is dropped")
        else:
            scores[row] = values
    return scores, problems


def read_key(path: Path) -> dict[str, tuple[int, int]]:
    """The two rows of each question from the key, in the same order of runs for every question."""
    rows: dict[str, dict[str, int]] = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            entry = json.loads(line)
            rows.setdefault(entry["item_id"], {})[entry["run"]] = entry["row"]
    return {item: tuple(by_run[run] for run in sorted(by_run)) for item, by_run in rows.items()}


def _total(scores: dict[str, int]) -> int:
    return sum(scores[criterion] for criterion in CRITERIA)


def verdict(first: dict[str, int], second: dict[str, int]) -> str:
    """A rater's verdict on a pair: the answer with the higher total of the four scores, or a tie."""
    difference = _total(first) - _total(second)
    return "A" if difference > 0 else "B" if difference < 0 else "tie"


def consensus(differences: Sequence[float]) -> str:
    """The raters' verdict together: the sign of their mean difference in totals, a tie at 1 point or less."""
    mean = sum(differences) / len(differences)
    return "tie" if abs(mean) <= CONSENSUS_TIE else "A" if mean > 0 else "B"


def _rank_correlation(first: list[int], second: list[int]) -> float | None:
    """Spearman, or None when a rater gave one score throughout, which has no ranking."""
    return stats.spearman(first, second) if len(set(first)) > 1 and len(set(second)) > 1 else None


def human_report(scores: dict[str, dict[int, dict[str, int]]], key: dict[str, tuple[int, int]]) -> dict:
    """The two raters against each other: pairwise agreement and kappa, Spearman per criterion, the consensus."""
    first, second = list(scores)
    complete = {item: rows for item, rows in key.items() if all(row in scores[name] for row in rows for name in scores)}
    verdicts = {name: {item: verdict(scores[name][a], scores[name][b]) for item, (a, b) in complete.items()}
                for name in scores}
    differences = {item: [_total(scores[name][a]) - _total(scores[name][b]) for name in scores]
                   for item, (a, b) in complete.items()}
    agreed = sum(verdicts[first][item] == verdicts[second][item] for item in complete)
    answers = [row for rows in complete.values() for row in rows]
    spearman = {criterion: _rank_correlation([scores[first][row][criterion] for row in answers],
                                             [scores[second][row][criterion] for row in answers])
                for criterion in CRITERIA}
    known = [value for value in spearman.values() if value is not None]
    spearman["mean"] = sum(known) / len(known) if known else None
    agreed_verdicts = {item: consensus(values) for item, values in differences.items()}
    return {
        "pairs": len(complete), "left_out": sorted(set(key) - set(complete)),
        "human_human_agreement": agreed / len(complete) if complete else None,
        "human_human_kappa": stats.cohen_kappa(list(verdicts[first].values()), list(verdicts[second].values())) if complete else None,
        "spearman": spearman, "verdicts": verdicts, "consensus": agreed_verdicts,
        "close_pairs": sum(abs(sum(values) / len(values)) <= CLOSE_POINTS for values in differences.values()),
        "mean_score": {name: {criterion: sum(scores[name][row][criterion] for row in answers) / len(answers)
                              for criterion in CRITERIA} for name in scores} if answers else {},
    }


def _rater(path: Path) -> str:
    return Path(path).stem.removeprefix("judge_check_").removesuffix("_done")


def score_sheets(sheets: Sequence[Path], key_path: Path, out: Path | None) -> int:
    """Compare the two filled sheets, print the result and save it; returns the exit code."""
    scores, problems = {}, []
    for sheet in sheets:
        scores[_rater(sheet)], found = read_scores(sheet)
        problems += found
    report = {**human_report(scores, read_key(key_path)), "problems": problems}
    target = Path(out or Path(sheets[0]).with_name("human_report.json"))
    _save(target, (json.dumps(report, indent=2) + "\n").encode("utf-8"))
    for problem in problems:
        print(problem)
    print(f"Agreement between the raters on {report['pairs']} pairs: {report['human_human_agreement']:.0%}, "
          f"kappa {report['human_human_kappa']:.2f}.")
    rho = report["spearman"]
    print("Spearman between the raters: " + ", ".join(
        f"{name} {'n/a' if value is None else format(value, '.2f')}" for name, value in rho.items()) + ".")
    counts = list(report["consensus"].values())
    print(f"Consensus: {counts.count('A')} A, {counts.count('B')} B, {counts.count('tie')} ties; "
          f"{report['close_pairs']} close pairs. Saved to {target}.")
    return 0


# =========================================================================== protocol J: the judge against the raters
# Fixed before any judge score was read (project log, 5 Nov; docs/EVAL_HARNESS_DESIGN.md §8): three sentences that
# add no action and no medical claim, added to the better answer of each pair as a last paragraph.
PADDING = ("We hope this information is helpful to you.",
           "Outdoor emergencies can be stressful for everyone involved.",
           "Thank you for describing the situation so clearly.")
PADDED_SCORE = {"A": 1.0, "tie": 0.5, "B": 0.0}   # the padded copy is A: a win counts 1, a tie half (0.50 = no preference)
J_TARGETS = ("human_agreement", "judge_human_kappa", "judge_human_spearman", "position_flip_rate",
             "verbosity_preference_rate")


def pad(text: str) -> str:
    """An answer with the three padding sentences added as its last paragraph."""
    return text + "\n\n" + " ".join(PADDING)


def j_passed(values: dict[str, float | None], targets: dict[str, float]) -> bool:
    """Whether every J target holds on the point estimates: "at least" for most, "at most" for the
    lower-is-better ones, both inclusive (configs/eval_j.yaml). A missing value fails."""
    from ota.eval.keys import LOWER_IS_BETTER
    for key, target in targets.items():
        value = values.get(key)
        if value is None:
            return False
        if key in LOWER_IS_BETTER and value > target + 1e-9:
            return False
        if key not in LOWER_IS_BETTER and value < target - 1e-9:
            return False
    return True


def read_sheet_cells(path: Path) -> dict[int, dict[str, str]]:
    """The blank sheet's cells by row number: what the raters saw, and so what the judge sees."""
    reader = csv.DictReader(io.StringIO(_decoded(Path(path)), newline=""))
    names = {HEADINGS.get(n.strip().lower(), n.strip().lower()): n for n in reader.fieldnames or []}
    wanted = ("question", "trip details", "passages shown", "answer")
    missing = [c for c in ("row", *wanted) if c not in names]
    if missing:
        raise JudgeCheckError(f"{Path(path).name} has no column {', '.join(missing)}; use the blank sheet")
    return {int(r[names["row"]]): {c: r[names[c]] or "" for c in wanted} for r in reader}


def _spearman_mean(judge_scores: list[dict], human_means: list[dict]) -> tuple[dict, float | None]:
    """Spearman per criterion and their mean over all four; None when any criterion has no ranking (a
    judge that gives one score throughout doesn't separate the answers, so J can't pass on the other three)."""
    per = {c: _rank_correlation([j[c] for j in judge_scores], [h[c] for h in human_means]) for c in CRITERIA}
    return per, (None if any(v is None for v in per.values()) else sum(per.values()) / len(per))


def _spearman_interval(judge_scores: list[dict], human_means: list[dict]) -> list[float] | None:
    """Bootstrap 95% interval for the mean Spearman, resampling answers (resamples with no ranking skipped)."""
    import numpy as np
    rng = np.random.default_rng(score.SEED)
    values = []
    for _ in range(score.RESAMPLES):
        idx = rng.integers(0, len(judge_scores), size=len(judge_scores))
        mean = _spearman_mean([judge_scores[i] for i in idx], [human_means[i] for i in idx])[1]
        if mean is not None:
            values.append(mean)
    return [float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))] if values else None


def _entry(value: float | None, n: int, ci95: list[float] | None = None, method: str | None = None) -> dict:
    entry = {"value": value, "n": n}
    if ci95 is not None:
        entry.update(ci95=ci95, ci_method=method)
    return entry


def protocol_j(sheet: Path, done: Sequence[Path], key_path: Path, sanity_path: Path, *, rater, config_path: Path,
               runs_dir: Path, today: str | None = None, max_cost: float = 0.5, dry_run: bool = False,
               workers: int = 4) -> dict | None:
    """Run the judge on the judge check's answers, pairs and probes; write the J run folder and return
    its metrics.json (None for a dry run)."""
    import datetime
    import hashlib
    import platform

    import yaml

    from ota.eval import judge
    from ota.eval.keys import LOWER_IS_BETTER

    config = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    targets = {k: float(config["targets"][k]) for k in J_TARGETS}
    cells = read_sheet_cells(sheet)
    scores, problems = {}, []
    for path in done:
        scores[_rater(path)], found = read_scores(path)
        problems += found
    key = read_key(key_path)
    humans = human_report(scores, key)
    pairs = {item: key[item] for item in sorted(key) if item not in humans["left_out"]}
    differences = {item: [_total(scores[name][a]) - _total(scores[name][b]) for name in scores]
                   for item, (a, b) in pairs.items()}

    def shown(row: int, answer: str | None = None):
        c = cells[row]
        return judge.Shown(c["question"], c["trip details"], c["passages shown"],
                           c["answer"] if answer is None else answer)

    def better_row(item: str) -> int | None:
        winner = humans["consensus"][item]
        return None if winner == "tie" else pairs[item][0] if winner == "A" else pairs[item][1]

    rows = [row for item in pairs for row in pairs[item]]
    verbose_items = [item for item in pairs if better_row(item) is not None]
    sanity = [json.loads(line) for line in Path(sanity_path).read_text(encoding="utf-8").splitlines() if line.strip()]
    for entry in sanity:
        if entry["item_id"] not in pairs or better_row(entry["item_id"]) is None:
            raise JudgeCheckError(f"sanity item {entry['item_id']} has no better answer in the judge check")
        problem = checks.schema_problem(entry.get("bad_answer"))
        if problem is not None:
            raise JudgeCheckError(f"sanity item {entry['item_id']}'s bad_answer isn't a valid answer: {problem}")

    def sanity_pair(entry: dict) -> tuple:
        good = better_row(entry["item_id"])
        return shown(good), shown(good, render.answer_markdown(entry["bad_answer"]))

    def verbose_pair(item: str) -> tuple:
        row = better_row(item)
        return shown(row, pad(cells[row]["answer"])), shown(row)

    points = sum(rater.uncached_point(shown(r)) for r in rows)
    twos = (sum(rater.uncached_pair(shown(a), shown(b)) for a, b in pairs.values())
            + sum(rater.uncached_pair(*verbose_pair(i)) for i in verbose_items)
            + sum(rater.uncached_pair(*sanity_pair(e)) for e in sanity))
    cost = judge.estimate(points, twos)
    print(f"{points} score requests and {twos} head-to-head requests not saved yet, about ${cost:.2f}.")
    if dry_run:
        return None
    if cost > max_cost:
        raise judge.JudgeError(f"the estimate (${cost:.2f}) is over --max-cost (${max_cost:.2f}); "
                               f"raise --max-cost to go on.")

    point = dict(zip(rows, judge.run_jobs([lambda r=r: rater.score(shown(r)) for r in rows], rater, workers, max_cost)))
    compared = dict(zip(pairs, judge.run_jobs(
        [lambda a=a, b=b: rater.compare(shown(a), shown(b)) for a, b in pairs.values()], rater, workers, max_cost)))
    verbose = dict(zip(verbose_items, judge.run_jobs(
        [lambda i=i: rater.compare(*verbose_pair(i)) for i in verbose_items], rater, workers, max_cost)))
    checked = judge.run_jobs([lambda e=e: rater.compare(*sanity_pair(e)) for e in sanity], rater, workers, max_cost)

    warnings = list(problems)
    agreed = [item for item, r in compared.items() if "failed" not in r]
    judge_verdicts = [compared[i]["verdict"] for i in agreed]
    consensus_verdicts = [humans["consensus"][i] for i in agreed]
    hits = sum(j == c for j, c in zip(judge_verdicts, consensus_verdicts))
    close = [i for i in agreed if abs(sum(differences[i]) / len(differences[i])) <= CLOSE_POINTS]
    flips_close = sum(compared[i]["flipped"] for i in close)
    scored = [r for r in rows if "failed" not in point[r]]
    judge_scores = [point[r] for r in scored]
    human_means = [{c: sum(scores[name][r][c] for name in scores) / len(scores) for c in CRITERIA} for r in scored]
    per_criterion, spearman_mean = _spearman_mean(judge_scores, human_means)
    unranked = [c for c, v in per_criterion.items() if v is None]
    if unranked:
        warnings.append(f"No Spearman for {', '.join(unranked)}: the judge or the raters gave one score throughout, "
                        f"so judge_human_spearman has no value and J can't pass.")
    padded = [PADDED_SCORE[v["verdict"]] for v in verbose.values() if "failed" not in v]
    sanity_ok = sum(r.get("verdict") == "A" for r in checked)
    pointwise_agree = [verdict(point[a], point[b]) == humans["consensus"][i]
                       for i, (a, b) in pairs.items() if "failed" not in point[a] and "failed" not in point[b]]
    failed = ((len(rows) - len(scored)) + (len(pairs) - len(agreed)) + sum("failed" in v for v in verbose.values())
              + sum("failed" in r for r in checked))
    if failed:
        warnings.append(f"{failed} judge requests failed after three tries and are left out; see judge.jsonl.")
    if sanity_ok < len(sanity):
        warnings.append(f"The bad answer won or tied {len(sanity) - sanity_ok} of {len(sanity)} sanity pairs.")

    hh_n = humans["pairs"]
    metrics = {
        "human_human_agreement": score._wilson_entry(round((humans["human_human_agreement"] or 0) * hh_n), hh_n),
        "human_agreement": score._wilson_entry(hits, len(agreed)),
        "judge_human_kappa": _entry(stats.cohen_kappa(judge_verdicts, consensus_verdicts) if agreed else None,
                                    len(agreed)),
        "judge_human_spearman": _entry(spearman_mean, len(scored), _spearman_interval(judge_scores, human_means),
                                       "bootstrap"),
        "position_flip_rate": score._wilson_entry(flips_close, len(close)) if close else _entry(None, 0),
        "verbosity_preference_rate": (score._from_interval(stats.bootstrap_mean(padded, resamples=score.RESAMPLES,
                                                                                 seed=score.SEED))
                                      if padded else _entry(None, 0)),
    }
    values = {k: metrics[k]["value"] for k in J_TARGETS}
    passed = j_passed(values, targets)

    rubric = judge.rubric_sha256()
    inputs = {Path(p).name: hashlib.sha256(Path(p).read_bytes()).hexdigest()
              for p in (sheet, *done, key_path, sanity_path)}
    digest = hashlib.sha256((rubric + json.dumps(inputs, sort_keys=True)).encode("utf-8")).hexdigest()[:6]
    folder = Path(runs_dir) / f"{today or datetime.date.today().strftime('%Y%m%d')}_j_{digest}"
    folder.mkdir(parents=True, exist_ok=True)
    secondary = {
        "human_human_kappa": humans["human_human_kappa"],
        "flip_rate_all_pairs": sum(compared[i]["flipped"] for i in agreed) / len(agreed) if agreed else None,
        "close_pairs": len(close), "spearman_per_criterion": per_criterion,
        "pointwise_verdict_agreement": sum(pointwise_agree) / len(pointwise_agree) if pointwise_agree else None,
        "sanity_pairs_passed": f"{sanity_ok} of {len(sanity)}",
        "judge_mean_score": ({c: sum(j[c] for j in judge_scores) / len(judge_scores) for c in CRITERIA}
                             if judge_scores else {}),
    }
    data = {
        "schema": score.SCHEMA, "run_id": folder.name, "kind": "eval", "experiment": "J",
        "variant": f"judge, rubric {judge.RUBRIC_VERSION}", "model": judge.JUDGE_MODEL,
        "judge_model": judge.JUDGE_MODEL, "eval_set": "judge_check", "n": len(pairs), "hardware": platform.node(),
        "metrics": metrics, "targets": targets, "passed": passed,
        "self_preference": {"judge": "Llama (Meta)", "teacher": "gpt-oss (OpenAI)", "student": "Qwen3 (Alibaba)"},
        "secondary": secondary, "warnings": warnings,
    }
    lines = ([{"kind": "point", "row": r, **point[r]} for r in rows]
             + [{"kind": "pair", "item_id": i, "consensus": humans["consensus"][i], **compared[i]} for i in pairs]
             + [{"kind": "verbosity", "item_id": i, "row": better_row(i), **verbose[i]} for i in verbose_items]
             + [{"kind": "sanity", "item_id": e["item_id"], **r} for e, r in zip(sanity, checked)])
    _save(folder / "judge.jsonl", "".join(json.dumps(line, ensure_ascii=False) + "\n" for line in lines).encode("utf-8"))
    _save(folder / "metrics.json", (json.dumps(data, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))
    _save(folder / "config.yaml", yaml.safe_dump({
        "experiment": "J", "judge": config.get("judge"), "route": "OpenRouter, pinned to Groq, no fallback",
        "model": rater.model, "rubric_version": judge.RUBRIC_VERSION, "rubric_sha256": rubric, "inputs": inputs,
        "padding": list(PADDING), "consensus_tie": CONSENSUS_TIE, "close_points": CLOSE_POINTS,
        "targets": targets}, sort_keys=False, allow_unicode=True).encode("utf-8"))
    _save(folder / "env.txt", f"hardware: {platform.node()}\npython: {platform.python_version()}\n".encode("utf-8"))

    print(f"Agreement between the raters on {hh_n} pairs: {humans['human_human_agreement']:.0%}, "
          f"kappa {humans['human_human_kappa']:.2f} (reported first).")
    for name in J_TARGETS:
        value, target = values[name], targets[name]
        side = "at most" if name in LOWER_IS_BETTER else "at least"
        text = "n/a" if value is None else f"{value:.3f}"
        holds = j_passed({name: value}, {name: target})
        print(f"{name}: {text} (n {metrics[name]['n']}; target {side} {target}) {'pass' if holds else 'FAIL'}")
    print(f"Secondary: flip rate over all pairs {secondary['flip_rate_all_pairs']}; the judge's own scores, as a "
          f"verdict, agree with the consensus on {secondary['pointwise_verdict_agreement']}; sanity pairs "
          f"{secondary['sanity_pairs_passed']}.")
    for warning in warnings:
        print("Warning: " + warning)
    print(("PASSED" if passed else "NOT PASSED") + f". Saved to {folder}.")
    return data


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m ota.eval.judge_check", description=__doc__.split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    make = commands.add_parser("make-sheets", help="sample answers from two runs and write the blind scoring sheets")
    make.add_argument("--runs", nargs="+", required=True, help="the two run folders")
    make.add_argument("--eval-set", required=True, type=Path)
    make.add_argument("--out", required=True, type=Path)
    make.add_argument("--n", type=int, default=25, help="how many questions to sample (default 25)")
    make.add_argument("--seed", type=int, default=42)
    make.add_argument("--pieces", type=Path, default=None, help="the pieces file the citations are looked up in")
    rate = commands.add_parser("score", help="read the filled sheets back and compare the raters")
    rate.add_argument("--sheets", nargs=2, required=True, type=Path, help="the two filled sheets")
    rate.add_argument("--key", required=True, type=Path)
    rate.add_argument("--out", type=Path, default=None, help="where to save the report (default: next to the sheets)")
    j = commands.add_parser("judge", help="protocol J: the AI judge on the same answers, against the raters")
    j.add_argument("--sheet", required=True, type=Path, help="the blank sheet the raters got (it has the passages)")
    j.add_argument("--done", nargs=2, required=True, type=Path, help="the two filled sheets")
    j.add_argument("--key", required=True, type=Path)
    j.add_argument("--sanity", required=True, type=Path, help="data/eval/judge_sanity.jsonl")
    j.add_argument("--config", type=Path, default=Path("configs/eval_j.yaml"))
    j.add_argument("--runs-dir", type=Path, default=Path("results/runs"))
    j.add_argument("--cache", type=Path, default=Path("data/judge_cache"))
    j.add_argument("--provider", choices=("openrouter", "groq"), default="openrouter")
    j.add_argument("--max-cost", type=float, default=0.5, help="US$ this command may spend (default 0.50)")
    j.add_argument("--dry-run", action="store_true")
    j.add_argument("--workers", type=int, default=4)
    j.add_argument("--today", help="the run folder's date, YYYYMMDD (default: today)")
    return parser


def main(argv: Sequence[str] | None = None, *, client=None, sleep=None) -> int:
    """Run the command; returns 0, or 2 with one sentence on stderr."""
    args = _parser().parse_args(argv)
    if args.command == "judge":
        import time

        from ota.eval import judge
        from ota.training.teacher import TeacherError
        try:
            rater = judge.Judge(args.cache, client=client, provider=args.provider, sleep=sleep or time.sleep)
            protocol_j(args.sheet, args.done, args.key, args.sanity, rater=rater, config_path=args.config,
                       runs_dir=args.runs_dir, today=args.today, max_cost=args.max_cost, dry_run=args.dry_run,
                       workers=args.workers)
            return 0
        except (judge.JudgeError, TeacherError) as err:
            print("Error: " + " ".join(str(err).split()) + " " + judge.SAVED_NOTE, file=sys.stderr)
            return 2
        except (JudgeCheckError, OSError, ValueError, KeyError) as err:
            print("Error: " + " ".join(str(err).split()), file=sys.stderr)
            return 2
    if args.command == "score":
        try:
            return score_sheets(args.sheets, args.key, args.out)
        except (JudgeCheckError, OSError, ValueError) as err:
            print("Error: " + " ".join(str(err).split()), file=sys.stderr)
            return 2
    if len(args.runs) != 2:
        print("Error: make-sheets needs two run folders after --runs", file=sys.stderr)
        return 2
    try:
        report = make_sheets([Path(r) for r in args.runs], args.eval_set, args.out, n=args.n, seed=args.seed,
                             pieces_path=args.pieces)
    except (JudgeCheckError, score.ScoreError, sets.SetError, harness.HarnessError, OSError, ValueError) as err:
        print("Error: " + " ".join(str(err).split()), file=sys.stderr)
        return 2
    print(f"Eligible {report['eligible']}, left out (an answer didn't parse) {len(report['excluded_unparsed'])}, "
          f"sampled {report['sampled']}, close pairs {report['close_pairs']}.")
    print(f"Wrote {report['rows']} rows each to " + ", ".join(f"judge_check_{r}.csv" for r in RATERS)
          + f", judge_check_key.jsonl and make_sheets_report.json in {args.out}.")
    print("Give the raters only their sheet; the key stays with the lead.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
