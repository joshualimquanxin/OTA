"""The field tools the assistant can call (team plan T1, T2; the tool table in docs/INTERFACES.md).

Each tool is a plain Python function with typed arguments and a one-line description, the
way the Topic 7 lab writes them, so serving them over MCP later needs no changes. The
assistant calls ``run_tool(name, arguments)``, which checks the arguments against the table
the model was trained on (``ota.agent.prompt.TOOLS``) and turns any mistake or crash into
``{"error": "..."}`` the model can act on.

    python -m ota.tools heat_index temp_c=33 rh=80     # try any tool from the command line

Finished: ``emergency_contacts`` (the worked example) and ``search_manuals`` (wraps the
search). To write (T2, Nixon): ``daylight``, ``heat_index``, ``wind_chill``, ``water_plan``
and ``casualty_report``; each stub says how, and tests/test_tools.py has a reference test
for each that passes once the tool is right.
"""

from ota.tools.registry import FUNCTIONS, main, parse_arguments, run_tool

__all__ = ["FUNCTIONS", "main", "parse_arguments", "run_tool"]
