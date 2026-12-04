# MedHarnessBench

**Traceable evaluation for clinical LLM agents: from patient timelines to independent tests and interpretable scorecards.**

Clinical agent experiments can produce convincing answers and misleading scores.
This project explores how to evaluate decisions across a patient timeline while
keeping future observations and evaluator labels out of ordinary agent inputs,
preserving failed responses, and making the meaning of each metric explicit.

A research and engineering project for **LLM applications, agent orchestration,
evaluation pipelines, structured outputs, and reproducibility**.

[Project case study](docs/CASE_STUDY.md) · [履歷與面試故事](docs/RESUME_STORY.md) · [Architecture](docs/ARCHITECTURE.md) · [Explore the synthetic example](#try-it-without-an-api-key)

## The engineering problem

A retrospective record tells us what happened; an agent should decide using only
what was available at the time. An evaluator also needs to distinguish a missing
action, an unmatched recommendation, an invalid response, and a provider error.
Combining those failures into one number makes model comparisons hard to trust.

MedHarnessBench separates these concerns into two connected evaluation paths:

- **Multi-turn actions:** cutoff-safe episode views, structured action responses,
  optional MCP access, and deterministic or model-backed scoring.
- **Multiple-choice evaluation:** independent generation, frozen questions,
  evaluator-only keys, independent response collection, and scoring after collection.

## What the project demonstrates

| Engineering decision | Why it matters | Evidence |
| --- | --- | --- |
| Versioned, allowlisted episode views | Withhold recorded actions, retrospective metadata and future observations | [episode.py](src/medharnessbench/episode.py), [tests](tests/test_episode.py) |
| Explicit JSON action and MCQ protocols | Track malformed outputs separately from scored choices | [runner](run_agent.py), [protocol](src/medharnessbench/mcq_protocol.py) |
| Frozen question/context fingerprints | Refuse incompatible resume and scoring artifacts | [protocol tests](tests/test_mcq_protocol_updates.py) |
| Separate collection and scoring | Keep answer keys and correctness feedback out of blind requests | [MCQ workflow](docs/MCQ_WORKFLOW.md) |
| Four CLI harness adapters plus a direct API runner | Compare execution paths through a shared trajectory format | [adapters](src/medharnessbench/harness_adapters.py) |
| Synthetic regression fixtures | Verify core behavior without patient records or model charges | [tests](tests/), [synthetic example](examples/synthetic/README.md) |

```mermaid
flowchart LR
    A[Private retrospective episodes] --> B[Cutoff-safe episode view]
    B --> C[Agent API or harness]
    C --> D[Structured trajectory]
    A --> E[Evaluator labels]
    D --> F[Scorecard]
    E --> F
    B --> G[Independent MCQ generation]
    E --> G
    G --> H[Frozen questions]
    G --> I[Evaluator answer sheet]
    H --> J[Independent blind collection]
    J --> K[Post-collection scoring]
    I --> K
```

Generation intentionally sees same-turn evaluator labels. Blind testing does not.
`history_gt` is a separate condition that supplies earlier safe turns and their
recorded actions, while withholding the current answer and future data.

## Scope and verified outcomes

- **15 patient episodes / 325 turns** in the local retrospective experimental
  corpus. Patient-derived records are excluded from this public repository.
- **219 offline regression tests passed** on Windows / Python 3.14.7 in the
  release preparation, including tests run from a clean extracted snapshot.
- **18 historical MCQ sets** passed local question/context/key consistency checks;
  **7 saved score artifacts** were recomputed locally with matching counts.
  These checks cover artifact consistency, not clinical validity.
- A synthetic artifact example can be inspected and rescored locally without
  API credentials. Its answer is scripted; it is not a model benchmark result.

One useful finding was an evaluation-design failure: a fixed generic stem
provided no patient situation in a question-only condition. A preserved 17-item
set had **0/17** label matches in question-only and **5/17** with historical-GT
context. The conditions supply different information. The low score cannot
establish improved difficulty or clinical quality; it shows why input conditions
and denominators belong beside every reported score.

Scores measure **agreement with retrospective recorded-action labels**.
They are not clinical accuracy, clinical validation, or evidence of patient benefit.
The planned larger experimental batch was only partly completed.

## Try it without an API key

Install Python 3.12+ and [uv](https://docs.astral.sh/uv/):

```sh
uv sync --group dev
uv run pytest tests
```

Inspect the [synthetic artifact walkthrough](examples/synthetic/README.md) for
an artificial safe view, four frozen choices, a separate evaluator sheet, a
scripted answer and its local score. Rescore those saved artifacts using the
existing MCQ CLI, without a model call:

```sh
uv run python scripts/build_professional_gt_mcq_pilot.py --stage score --patient-id synthetic_demo --questions examples/synthetic/test_input/questions.keyfree.json --answer-sheet examples/synthetic/evaluator/answer_sheet.synthetic.json --answers examples/synthetic/blind_answers/answers.simulated.json --output runs/synthetic_score_v1.json
```

**The answer is scripted; it is not a model benchmark result.** Use a new output
path for each run. These files illustrate artifact formats; they do not assert
a clinically validated answer or reproduce the standard item-generation stage.

All 219 existing tests use synthetic fixtures or mocked providers. Validation
was run on Python 3.14.7; Python 3.12 runtime and GitHub CI results have not been
verified. Ruff/type checks could not run locally because the installed Windows
tools returned error 216.

## Using your own permitted data and model

Original MIMIC-IV CSVs and patient-derived benchmark artifacts are not distributed.
Prepare your own data under its applicable access conditions. For a local
OpenAI-compatible endpoint, set `QWEN_API_KEY` in your environment:

```sh
uv run python run_agent.py --episodes /path/to/permitted/episodes --outdir runs/experiment_v1 --base-url http://localhost:8000/v1 --model YOUR_MODEL --no-tools
```

This command invokes a model service. The MCQ model stages similarly make
explicit provider calls; `prepare`, `export`, and `score` are local operations.
The current MCQ provider adapter uses environment credentials and Windows paths
that must be configured for your installation.

- [MCQ commands and information conditions](docs/MCQ_WORKFLOW.md)
- [Development and test commands](docs/DEVELOPMENT.md)
- [Optional local harness checks](docs/HARNESS_HEALTH.md)
- [Data access and release policy](docs/DATA_POLICY.md)
- [Project origins and attribution](CREDITS.md)

## Scope limits

This is a research prototype. Automated item audits do not establish a unique
clinical answer. Read-only sandboxes still permit reads; temporary workspaces and
prompt restrictions alone are not an audited no-tools security boundary.
The separate guideline OCR/RAG project and GPU deployment are not bundled here.
No production clinical deployment, clinical outcome improvement, or speed/cost
improvement is claimed.
