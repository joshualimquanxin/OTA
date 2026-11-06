"""The taxonomy's counts: causes in CAUSES order, successes and unscored items apart, item lists per cause."""
import json

import yaml

from ota.eval import taxonomy
from ota.eval.checks import CAUSES


def folder(tmp_path, name, rows):
    run = tmp_path / name
    run.mkdir()
    (run / "config.yaml").write_text(yaml.safe_dump({"variant_name": name}), encoding="utf-8")
    (run / "outputs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return run


def test_counts_put_each_item_in_one_row(tmp_path):
    rows = [{"item_id": "a", "task_success": True, "failure_cause": None},
            {"item_id": "b", "task_success": False, "failure_cause": "retrieval miss"},
            {"item_id": "c", "task_success": False, "failure_cause": "retrieval miss"},
            {"item_id": "d"}]
    run = taxonomy.load_run(folder(tmp_path, "e1-sft-3ep", rows))
    assert taxonomy.counts(run) == {taxonomy.SUCCESS: 1, "retrieval miss": 2, taxonomy.UNSCORED: 1}
    assert taxonomy.items_with(run, "retrieval miss") == ["b", "c"]


def test_the_table_lists_every_cause_in_order_with_one_column_per_run(tmp_path):
    one = folder(tmp_path, "e1-b0", [{"item_id": "a", "task_success": False, "failure_cause": "format / schema error"}])
    two = folder(tmp_path, "e1-b1", [{"item_id": "a", "task_success": True}])
    text = taxonomy.render([taxonomy.load_run(one), taxonomy.load_run(two)])
    lines = text.splitlines()
    assert lines[0] == "| Cause | e1-b0 | e1-b1 |"
    assert [line.split(" | ")[0][2:] for line in lines[2:2 + len(CAUSES)]] == list(CAUSES)
    assert "| format / schema error | 1 | 0 |" in text and "| (task succeeded) | 0 | 1 |" in text
    assert "(not scored)" not in text and "| **total** | 1 | 1 |" in text


def test_the_command_lists_one_causes_items(tmp_path, capsys):
    run = folder(tmp_path, "e1-sft-3ep", [{"item_id": "core-0037", "task_success": False,
                                           "failure_cause": "reasoning error"}])
    assert taxonomy.main([str(run), "--items", "reasoning error"]) == 0
    assert "- e1-sft-3ep (1): core-0037" in capsys.readouterr().out
    assert taxonomy.main([str(tmp_path / "missing")]) == 2
