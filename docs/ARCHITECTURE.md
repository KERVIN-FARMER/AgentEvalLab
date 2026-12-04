# Architecture

The repository has two evaluation paths sharing a cutoff-safe episode layer.

| Component | Responsibility |
| --- | --- |
| `store.py`, `services.py` | Load patient CSV tables lazily into SQLite and expose clinical queries |
| `generate_multiturn_benchmark.py` | Build event-driven turns and retrospective action labels from local CSVs |
| `episode.py` | Allowlist demographics/admission fields and expose one safe turn without labels or future data |
| `run_agent.py`, `harness_adapters.py` | Run structured action trajectories through an API or installed local harness |
| `mcp_server.py` | Serve guarded single-turn views as MCP resources and a tool |
| `deterministic.py` | Match actions and report coverage, omissions, unmatched actions and redundancy locally |
| `scorer.py`, `normalizer.py`, `multiturn_scorer.py` | Optional model-backed normalization and judge checks |
| `mcq_context.py`, `mcq_protocol.py` | Validate/freeze contexts and questions, collect independent blind answers and score later |
| `scripts/build_professional_gt_mcq_pilot.py` | Orchestrate explicitly selected MCQ stages |

## Data boundaries

Raw benchmark JSON contains evaluator labels and retrospective metadata. Only
`Episode.agent_view()` belongs in ordinary agent requests. The MCP server uses
the same safe view; configure `MEDHARNESS_BENCHMARK_DIR` and bind a suitable host
when starting `uv run python -m medharnessbench.mcp_server`.

MCQ generation receives current safe evidence and same-turn evaluator labels.
Export freezes key-free questions separately from the answer sheet. `history_gt`
testing intentionally adds earlier safe turns and their labels, while withholding
the current key. See [MCQ_WORKFLOW.md](MCQ_WORKFLOW.md) for exact contracts.

Do not concatenate evaluator answers, generation checkpoints, historical contexts,
and blind question files into one test file. Their separate roles are necessary
for the experiment. Dataset versions remain separate because question wording,
coverage and option order may differ.
