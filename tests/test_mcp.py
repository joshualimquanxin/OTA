"""S6 (Search): the MCP tool server serves the trained tool table and answers as ``run_tool`` (project log row 177).

These tests define "done" for ``ota.tools.mcp_server`` and ``ota.tools.mcp_client``.
Each test starts the server as a subprocess over stdio, offline. The search test runs only when the
pieces file is on your laptop (Drive folder: sources/processed, see the handover README).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ota.agent import prompt
from ota.eval import harness
from ota.tools import registry
from ota.tools.mcp_client import McpTools, server_parameters

PIECES = Path("data/processed/chunks_400.jsonl")
CALLS = [
    ("emergency_contacts", {"country_code": "NP"}),
    ("emergency_contacts", {"country_code": "XX"}),
    ("heat_index", {"temp_c": 33, "rh": 80}),
    ("heat_index", {"temp_c": 33}),                       # a missing argument comes back as an error
    ("wind_chill", {"temp_c": -5, "wind_kmh": 30}),
    ("water_plan", {"hours": 6, "temp_c": 30, "exertion": "moderate", "people": 4}),
    ("daylight", {"lat": 27.7172, "lon": 85.3240, "date": "2026-10-24", "now": "16:05"}),
    ("casualty_report", {"time_of_incident": "14:10", "mechanism": "fell 3 m from a ledge",
                         "injuries_or_illness": "painful swollen ankle", "conscious": "alert", "breathing": "normal",
                         "treatment_given": ["rest", "cold pack"], "location_description": "Poon Hill trail",
                         "group_size": 4, "lat": 28.40, "lon": 83.70}),
    ("teleport", {"to": "Kathmandu"}),                    # not a tool
]


def as_json(value):
    return json.loads(json.dumps(value))


@pytest.mark.parametrize("name,value", [("PYTHONPATH", "/phone/OTA/src"), ("OTA_EMBEDDER", "plain"),
                                        ("HF_HUB_OFFLINE", "1"), ("LD_PRELOAD", "/phone/lib/libpython3.14.so")])
def test_the_server_gets_the_apps_settings(monkeypatch, name, value):
    """The phone needs these in the server too (project log row 186). The ``mcp`` library passes only HOME,
    LOGNAME, PATH, SHELL, TERM and USER on Linux unless it's given an environment, so the server died with
    ``No module named ota`` on the phone."""
    monkeypatch.setenv(name, value)
    assert server_parameters(None).env[name] == value


def test_the_server_serves_the_trained_tool_table_unchanged():
    with McpTools() as tools:
        served = tools.specs()
    assert [s["function"]["name"] for s in served] == [t["function"]["name"] for t in prompt.TOOLS]
    for spec, trained in zip(served, prompt.TOOLS):
        assert spec["function"]["description"] == trained["function"]["description"]
        assert spec["function"]["parameters"] == trained["function"]["parameters"]


@pytest.mark.parametrize("name,arguments", CALLS, ids=[f"{n}-{i}" for i, (n, _) in enumerate(CALLS)])
def test_each_tool_answers_as_run_tool(name, arguments):
    with McpTools() as tools:
        assert as_json(tools(name, arguments)) == as_json(registry.run_tool(name, arguments))


def test_search_answers_as_the_harness_search():
    if not PIECES.is_file():
        pytest.skip(f"{PIECES} isn't here: copy it from the Drive folder's sources/processed")
    query = {"query": "snake bite on the ankle", "k": 3, "country": "MY"}
    with McpTools(PIECES) as tools:
        assert as_json(tools("search_manuals", query)) == as_json(harness.tools_for(PIECES)("search_manuals", query))
