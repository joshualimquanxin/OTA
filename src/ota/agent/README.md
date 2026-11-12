# The assistant (Joshua)

The prompt, the model backends and the loop that answers one question. The shared formats are in [docs/INTERFACES.md](../../../docs/INTERFACES.md).

| File | What it does |
|---|---|
| `prompt.py` | The tool table, the system prompts and the trip-details line. Three styles: `plain` (B0), `tuned` (the one the model is trained on) and `tuned-fewshot` (B1: the tuned prompt plus one worked example on IFRC's burns steps) |
| `backends.py` | One model turn at a time: a model through transformers on the cluster, through Ollama on the laptop, or a scripted stand-in for tests. Reads tool calls in both shapes the bases write: JSON (Qwen3, Granite) and XML (Qwen3.5, LFM3) |
| `loop.py` | Asks for a turn, runs the tool calls through `ota.tools.registry`, adds the replies, and stops at the answer or when the step or search budget is used up. `route` is E6's deterministic routing: code makes the first calls (the numbers on a red flag with a known country, then a search on the message) and the model only answers (project log row 151); E4's whole-chapter row hands it `search_reply`, the chapter its search returns instead (row 169) |
| `graph.py` | **Built by Nixon (T7; docs/HANDOVER.md section 6):** the same assistant as a LangGraph graph, giving `loop.answer`'s results, tested by `tests/test_graph.py`; the app's default since 12 Nov (project log row 185), `OTA_ENGINE=loop` goes back to `loop.py` |
| `country.py` | Which country gets emergency numbers: only one the trip form or the message names, so a guessed country gets no number (project log row 88). The loop calls it before `emergency_contacts` runs. |

The prompt file is the one the training data is made with, so a change to it changes what the model is trained on.

The app answers through this loop since 4 Nov: `src/ota/app/assistant.py` puts the safety layer (`ota.guardrails.safety`) around it (project log row 128).
