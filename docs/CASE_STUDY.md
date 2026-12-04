# AgentEvalLab case study: making clinical agent evaluation inspectable

## Problem

Comparing clinical LLM agents requires more than asking whether an answer sounds
reasonable. Retrospective patient records contain future information and action
labels. Execution failures, malformed JSON, incomplete episodes and changing
question wording can also alter the reported result without improving decisions.

The project goal was to build an evaluation pipeline where the inputs, protocol,
outputs and scoring assumptions could be inspected separately.

## System and decisions

**1. Define the agent's information boundary.** `Episode.agent_view()` exposes
allowlisted context and one sanitized turn. Recorded actions remain evaluator-side;
future observations and retrospective discharge cues are rejected or removed.
Tests check these boundaries with artificial patient episodes.

**2. Make outputs a data contract.** The action runner stores a rationale and
explicit action entries with status/evidence. Invalid responses retain parse
status and raw output. The MCQ collector requires a choice and a short public
justification, recording errors and timeouts separately from valid answers.

**3. Separate the model from the harness.** A direct API path and four installed
CLI adapters write comparable trajectory artifacts. The project includes synthetic
health checks because a successful subprocess exit does not prove the expected
answer or file-read behavior occurred.

**4. Freeze the experiment before collecting answers.** MCQ export balances and
freezes option positions, puts keys in an evaluator artifact, and fingerprints the
exact question/context set. Resume rejects incompatible modes and artifacts.
Scoring occurs after collection, without sending correctness feedback to the model.

**5. Keep scoring semantics explicit.** Deterministic matching reports omissions,
unmatched actions and redundancy. Model-backed clinical judgments are separate.
The MCQ score is exact agreement with a retrospective label, not a clinical
correctness claim. Historical artifacts are versioned rather than silently updated.

## Results and evidence

| Observation | Evidence and interpretation |
| --- | --- |
| Local corpus: 15 episodes / 325 turns | Experimental scale; private patient-derived files are excluded from the public release |
| 219 existing regression tests passed | Offline Windows / Python 3.14.7 validation, also repeated from the clean release snapshot |
| 18 MCQ sets passed artifact checks | Question/context/key consistency across historical versions, not 18 independent cohorts |
| Seven historical score files recomputed consistently | Reproducibility of saved exact-match counts, not a new inference experiment |
| One 17-item set: 0/17 question-only, 5/17 history-GT | Different information conditions; the generic question-only stem omitted clinical context |

The last finding changed how the experiment should be explained. A lower score
was initially interesting as a difficulty signal. Inspecting the actual request
showed that insufficient context could produce the same effect. Reporting the
input condition became as important as reporting the score.

The planned wider patient batch remains incomplete. No controlled latency,
cost-saving, production-usage or patient-outcome result has been established.

## Public demonstration

Inspect the [synthetic artifact walkthrough](../examples/synthetic/README.md)
and use the existing MCQ score command in the [README](../README.md#try-it-without-an-api-key)
to recompute its saved score without patient data or API access. The artificial
case and scripted answer demonstrate artifact flow only; no model is called.

## Next engineering priorities

- Add a clinically reviewed item set with explicit reviewer decisions and frozen
  provenance before making claims about decision quality.
- Compare model/harness variants on identical frozen inputs and report valid,
  failed, skipped and incomplete attempts with their denominators.
- Independently audit the runtime isolation boundary before claiming that a
  provider task is technically unable to access evaluator files.
- Measure latency/cost on a controlled workload before advertising optimization.

See [RESUME_STORY.md](RESUME_STORY.md) for a concise application/interview version.
