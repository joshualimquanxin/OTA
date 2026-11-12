"""The field tools the assistant can call (team plan T1, T2; the tool table in docs/INTERFACES.md).

Each tool is a plain Python function with typed arguments and a one-line description, the
way the Topic 7 lab writes them; ``mcp_server.py`` serves the same functions over MCP. The
assistant calls ``run_tool(name, arguments)``, which checks the arguments against the table
the model was trained on (``ota.agent.prompt.TOOLS``) and turns any mistake or crash into
``{"error": "..."}`` the model can act on.

    python -m ota.tools heat_index temp_c=33 rh=80     # try any tool from the command line

All seven are written: ``emergency_contacts`` (the worked example), ``search_manuals`` (wraps
the search), and Nixon's five from T2: ``daylight``, ``heat_index``, ``wind_chill``,
``water_plan`` and ``casualty_report``. tests/test_tools.py has a reference test for each.
"""

from ota.tools.registry import FUNCTIONS, main, parse_arguments, run_tool

__all__ = ["FUNCTIONS", "main", "parse_arguments", "run_tool"]
