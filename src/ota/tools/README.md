# Tools (Nixon)

The six field tools the assistant can call, plus `search_manuals`, which wraps Xavier's search. Your tasks are T1 and T2 in the team plan; the tool table everything else reads is in [docs/INTERFACES.md](../../../docs/INTERFACES.md).

## How a tool works

A tool is a plain Python function with typed arguments and a docstring whose first line is the description in the tool table (the model reads that description). The assistant calls `run_tool(name, arguments)` in `registry.py`, which checks the arguments against the table and turns any problem into `{"error": "..."}` the model can act on. Try any tool from the command line:

```powershell
python -m ota.tools emergency_contacts country_code=NP
python -m ota.tools heat_index temp_c=33 rh=80
```

| File | Tool | State |
|---|---|---|
| `emergency.py` | `emergency_contacts` | Done: the worked example. T2 asks you to re-check the numbers (below) |
| `manuals.py` | `search_manuals` | Done (Joshua) |
| `mcp_server.py`, `mcp_client.py` | all seven, over MCP | **To build (S6, Xavier; docs/HANDOVER.md section 5):** the tool table served over MCP and its client; `tests/test_mcp.py` says when it's done. The app uses it only with `OTA_TOOLS=mcp` |
| `weather.py` | `heat_index`, `wind_chill` | Yours (T2) |
| `daylight.py` | `daylight` | Yours (T2) |
| `water.py` | `water_plan` | Yours (T2) |
| `casualty.py` | `casualty_report` | Yours (T2) |

## T1: confirm the tools (Mon 26 Oct)

Read the tool table in docs/INTERFACES.md and check each tool's inputs and outputs make sense for a hiker on a trail. Post "Tools OK" in the group chat, or the changes you want. After Monday the table is fixed, because the training data uses it.

## T2: write the five tools (Wed 28 Oct)

Each stub raises `NotImplementedError` and its docstring says the method, the formula's source and a worked check. Replace the `raise` with the code, keep the first docstring line as it is, and return exactly the fields the table promises.

Every tool has a reference test in [tests/test_tools.py](../../../tests/test_tools.py), marked `xfail` ("expected to fail") with the published value it expects. When a test passes, delete its `@pytest.mark.xfail` line. Run them with:

```powershell
pytest tests/test_tools.py
```

`daylight` needs the place's time zone, which latitude and longitude alone don't give; the `timezonefinder` package (in requirements.txt) works it out offline, so the tool's arguments don't change.

Also part of T2: check each emergency number on an official page and put that page's link and the day you checked in `emergency.py`. Checked on 24 Oct: Malaysia 999 and Japan 119 (UK FCDO health advice), Japan 110 (JNTO), Nepal 100, 102 and 101 (Government of Canada travel advice). Nepal's tourist police hotline 1144 still needs an official Nepal page.

## Later

Serving these over MCP (Topic 7) needs no change here: FastMCP takes the same typed functions and docstrings. Joshua does that wiring when the assistant is put together.
