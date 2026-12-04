# Retrospective-action-label MCQ workflow

Public checkout note: patient-derived artifacts referenced below are private and
are not distributed here. Supply your own permitted episode data. For an offline
artificial example, inspect [the synthetic artifacts](../examples/synthetic/README.md)
and use the local score command in the [README](../README.md#try-it-without-an-api-key).

This is the authoritative workflow for the current runner. New generation uses a
fixed stem and four choices (one key and three distractors). Shared artifact
readers retain historical four- and five-choice compatibility; the current CLI
has no `--option-count` flag. Curated historical datasets are in
`benchmark_mcq/datasets/`; new outputs belong in the ignored `benchmark_mcq/pilot/`.
Exploratory insufficient-evidence candidate exports require explicit flags and
remain exploratory; inspect `--help` for the current interface.

## Current defaults and historical artifacts

New generation enforces the fixed stem and exactly three distractors. Five-choice
wording below describes compatibility in shared readers, not a current generation
flag. The default generation route skips insufficient evidence; the explicitly
requested exploratory candidate-export flags are exceptions and do not confer
validation. Some detailed examples later in this document describe older runs.
See [CASE_STUDY.md](CASE_STUDY.md) for the public account of verified limitations.

Read-only sandboxing permits reads. Temporary directories and prompt requests
not to use tools are not proof of a no-tools isolation boundary. Keep evaluator
artifacts outside the blind request workspace. Do not describe the current
provider adapter as an independently verified security boundary.

## Scope and interpretation

`scripts/build_professional_gt_mcq_pilot.py` generates exploratory MCQs from
`benchmark_fixed/` using `Episode.agent_view(turn_id, current_turn=turn_id)`.
The default generator is direct Codex `gpt-6.1-sol`; the default tested model is
direct Codex `gpt-6-luna`. Each request uses a fresh temporary directory, an
ephemeral Codex task, no user configuration, and a read-only sandbox. The runner
passes the Bianxie provider settings explicitly for `https://api.bianxie.ai/v1`
and disables Responses WebSockets for that endpoint; it reads the API key from
the existing `OPENAI_API_KEY` environment variable without storing it. Set
`--codex-node` and `--codex-cli` only when the installed Codex paths differ from
their Windows defaults. Every model request runs as a direct Codex task.

**The key is a same-turn recorded action, not a clinically adjudicated answer.**
Reported agreement (including fields called accuracy in legacy artifacts) is not
clinical accuracy or decision quality. Automated audits and surface flags do not
replace independent qualified clinical review. Preserve source benchmarks and old
pilot artifacts; use new filenames/checkpoints for new item versions.

## Plan and stage boundaries

There is no combined `all` stage. Only explicitly invoked `select`, `align`,
`generate`, `audit`, and `test` stages make model calls. `prepare`, `export`,
`score`, and legacy `report` are local-only.

1. **prepare:** create cutoff-safe per-turn views and keep action labels separately
   in evaluator cases. Exclude the terminal `discharge` turn by default and skip
   turns without labels. `discharge_planning` remains eligible. New cases also
   store a separate `history_context` built from all earlier safe turns and their
   recorded actions, including turns not eligible for questions. This field is
   never part of `agent_view` or a generator prompt.
2. **select / align (optional):** independently propose an action without labels,
   then compare it with same-turn labels in a separate evaluator request. Required
   for `--track strict_candidate`; default is `historical_gt_exploratory`.
3. **generate:** write a prospective stem, an exact same-turn label, a separate
   neutral `key_option_text`, and three plausible parallel distractors, yielding
   four total answer choices. Exactly
   one distractor replaces the weakest with an evidence-grounded contextual
   trap (stale data, guideline/context conflict, or over-treatment). Only the trap
   carries its pattern and cited rationale; other distractors have null metadata.
   Keep its rationale and source paths evaluator-side; the option itself stays
   concise and parallel. The generation prompt includes few-shot stale-data,
   guideline-versus-context, and over-treatment examples. Keep example rationales
   out of displayed choices. Treat them as patterns,
   not universal clinical rules: the current view must support the conflict, and
   GT alone cannot establish stability or key superiority. Do not infer current
   states or contraindications from old data or generic risk. Raw generator
   responses are checkpointed
   before parsing/validation so malformed or insufficient-evidence outputs can be
   recovered without another provider call. Insufficient-evidence responses are
   recorded as `generation_skip` rather than silently promoted to ready items.
   The generator sees only current safe data and same-turn evaluator GT (plus
   current-turn selection/alignment in the strict track), not historical contexts.
   It writes the MCQ, not a longitudinal patient summary or history-processing plan.
   New records mark `generation_input_protocol=current-turn-only-independent-v1`;
   this provenance is not retroactively assigned to old items.
4. **audit (optional):** inspect evidence, faithful key rendering, ambiguity,
   parallel options, cues, and hidden assumptions; store pass/revise/reject plus
   the audited item's fingerprint. Re-running this stage rechecks changed items
   and old reviews without fingerprints, and skips excluded items. Superseded
   reviews are retained in `audit_history`; preserve versioned checkpoints too.
   An automated pass is not clinical validation.
5. **export:** locally validate key provenance and prospective framing; balance
   key positions across A-D for the default four-choice set (A-E for compatible historical five-choice exports), shuffle deterministically with `--seed`, and freeze
   order. Write separate questions and evaluator answer sheet. Existing export
   destinations are refused. A SHA-256 fingerprint binds the exact question text
   and option order. Review flags and audit statuses stay evaluator-side.
   When prepared cases contain histories, also write a separate frozen context set
   bound to the exported question fingerprint; the evaluator sheet records its
   fingerprint. Legacy cases without a trusted admission-relative clock remain
   question-only; mixed legacy/history cases are rejected. A generation skip is
   recorded for review but never exported or tested. Every exported item is a
   complete, validated generated question and proceeds through blind testing and
   scoring.
6. **test:** `--test-mode question_only` (default) reads only frozen questions;
   `--test-mode history_gt` additionally reads frozen `--contexts`. Never load raw
   benchmarks, cases, checkpoints or answer sheets. Each independent request
   receives the stem/options and, in history_gt, basic patient context, all earlier
   safe turns with their GT, and the current safe turn without its GT. Preserve
   option order and request a choice plus a brief public justification in JSON.
   Write ungraded answers; do not score or provide correctness feedback.
7. **score:** after collection, locally join answers to the sheet. Verify
   fingerprints, patient IDs, turn IDs, key mappings, and response statuses. Write
   an evaluator-only graded answer sheet with per-turn results and denominators.
   Incomplete collection is refused unless `--allow-partial` is explicitly set.

All model stages require `--context-mode independent`; each request is an
ephemeral direct Codex task with no prior conversation memory. Generation receives only the current safe view and same-turn
evaluator labels. Neither test mode allows session carryover: history_gt supplies
frozen history on fresh requests, not previous model responses. Legacy `report` still
reads old evaluator checkpoints but does not administer or grade new blind tests.
The old evaluator-side `--stage test --cases ...` interface is deliberately rejected.

## Artifact contracts

**Question file (key-free, strict allowlist at every level):**

```json
{"items": [{"turn_id": 1, "stem": "... Which action is most appropriate?", "options": [
  {"label": "A", "text": "..."}, {"label": "B", "text": "..."},
  {"label": "C", "text": "..."}, {"label": "D", "text": "..."}
]}]}
```

Reject extra root/item/option fields, duplicate turn IDs, blank/duplicate options,
and labels other than A-D (A-E for historical five-choice artifacts).
Keys, effects, rationales, audits, generation
metadata and scores never belong in this file. Validation checks structure, not
semantic leakage hidden inside the text.

## Historical-GT context contract and visibility

`test_input/contexts.history_gt.json` is intentionally **not GT-free**: only
strictly earlier turns disclose retrospective GT. Questions remain a separate
strict key-free file. No current-turn key, future turn, audit, score or model
reasoning is permitted in a context. Basic context uses the existing allowlist
(age/sex and admission type/location), not identifiers, untimestamped diagnoses
or discharge outcomes.

```json
{
  "schema": "mcq-history-context-set-v1",
  "patient_id": "10009049",
  "questions_sha256": "<frozen question fingerprint>",
  "items": [{
    "context_version": "mcq-history-context-v1",
    "turn_id": 3,
    "patient_context": {"demographics": {"age": 50, "sex": "F"}},
    "history": [
      {"turn": "<safe turn 1 object>", "ground_truth_actions": ["Earlier action"]},
      {"turn": "<safe turn 2 object>", "ground_truth_actions": []}
    ],
    "current_turn": "<safe turn 3 object, without GT>"
  }]
}
```

The placeholder turn strings above represent objects with exactly `turn_id`,
`timestamp`, `time_since_admit_hours`, `turn_type`, `decision_point`, and
`available_data`. Context validation requires finite nonnegative cutoffs, unique
increasing historical IDs strictly before the current ID, nondecreasing hours
not beyond the current cutoff, and no observation timestamps beyond each turn's
cutoff. T1 has empty history. Context item IDs/order must exactly match questions.
The trusted local builder guarantees history completeness/provenance; structural
validation of a standalone context cannot prove these or detect semantic leakage
inside free-text/nested observations. Fingerprints are drift checks, not signatures.

Historical actions are records, not instructions to repeat treatment or proof of
optimality. This protocol changes the information condition: report **history_gt**
and **question_only** separately. A history-GT score is still retrospective-label
agreement, not clinical accuracy. Generation/audit still see current evidence only;
audit pass does not certify answer uniqueness under the additional historical data.

**Evaluator answer sheet:** `mcq-answer-sheet-v1`, patient ID, fingerprint, seed,
turn ID → correct letter, exact recorded label, display key text, audit status and
surface flags, manual curation, and whether the audit fingerprint matches the
current item (null means unknown for older reviews). Store in the run's `evaluator/`
subdirectory, outside the isolated test agent's workspace. Merely using sibling
folders in a repository is not a security boundary.

**Ungraded test answers:** patient ID, model, `test_mode`, protocol version,
question fingerprint, `contexts_sha256` (null for question_only), completion/counts
and entries containing `turn_id`, `answer`, `brief_reason`, and `response_status`.
Four-choice question-only protocol: `blind-independent-option-reason-v2`.
Four-choice history-GT protocol: `history-gt-independent-option-reason-v1`.
Five-choice protocols use `blind-independent-five-option-reason-v1` and
`history-gt-independent-five-option-reason-v1` respectively.
Requested model output:

```json
{"answer":"A","brief_reason":"A concise justification based on the stem."}
```

Require exactly these two fields, an uppercase A-D option for the default
four-choice set (A-E in compatible historical five-choice artifacts), and a nonempty public
justification of at most 400 characters (prompt requests 1–2 sentences, not
step-by-step reasoning). No keys or correctness. This resembles the existing
`patient_10006580_gpt61sol_all17_four_option_gpt6luna_answers.draft.json` with added
resume-integrity metadata. Old files without fingerprints are not silently resumed
or graded as new-protocol runs.

Statuses: `valid_choice`, `invalid_response`, `timeout`, `error`, `interrupted`.
Nonvalid statuses have null answers; partial timeout text is never scored. New
collection rejects bare letters, missing reasons, extra fields, and unstructured
prose. Fingerprinted v1 answer files remain locally scoreable but cannot resume
under v2: use a new answer file for the changed response protocol. Never fabricate
reasons for historical letter-only answers.
Answers save atomically before and after each attempt. A pre-call `interrupted`
marker prevents silent duplicate provider requests after a process is killed.
Ordinary resumption skips all attempts, including nonvalid ones. The explicit
`test --retry-errors` operation retries only `error` turns once; a successful retry
replaces the failed row, while a second error omits that turn from both the answer
and score records and records its ID in `omitted_turn_ids`. Other statuses (including
timeout, invalid response, and interrupted) are not retried by this option. Changed
mode, context fingerprint, model or response protocol requires a new answer file;
historical-GT answers cannot resume as question-only answers or vice versa. Use a
new answer file for other deliberate retests. Run only one writer per answer file;
concurrent administrations are not supported.

**Scored output:** `mcq-score-v1`, per-turn model answer, correct letter and
exact match and saved public justification; attempted/valid/timeout/invalid/error/interrupted/missing counts;
`exact_label_agreement_all_items` and `exact_label_agreement_valid_responses`.
Reason text is retained, not graded (`reasoning_scored=false`). Requesting reasons
changes the response protocol; it is not a controlled comparison with letter-only
runs. Missing/nonvalid responses are nonmatches in the all-items denominator and absent
from the valid-response denominator. Null valid-response agreement means no valid
answers. `complete` means every frozen item either has an attempt or is explicitly
omitted after a failed single retry. Omitted turns are excluded from score rows and
denominators and reported separately via `num_omitted` and `omitted_turn_ids`.
Explicitly partial scores must be reported as partial.
Score output includes mode/context identity. History-GT scoring requires the same
explicit mode and frozen contexts, with matching answer/context/evaluator-sheet
fingerprints; question-only scoring does not require or accept contexts.

## Bias-resistant construction and blind administration

- Ask what action is **most appropriate now**, based only on evidence available at
  the cutoff. Do not ask what was recorded/documented/done, refer to a retrospective
  key, or paraphrase its distinctive effect in the question.
- Make all four default options plausible, mutually distinguishable, parallel in
  response category, grammar, specificity, detail and length. Include exactly one
  contextually incorrect but plausible trap among the distractors, grounded in an
  explicit fact and supported evaluator-side; keep its rationale out of the option.
  Check timestamps before using stale data, and do not invent contraindications or
  acute findings. Do not
  give only the key a polished description or copy raw chart formatting into only
  one option.
- Turn 3 of patient 10006580 illustrates the time check: HbA1c 10.5% and glucose
  187 mg/dL both have `hours_from_admit=-1225.3` (about 51 days before admission),
  while the decision point is 6.8 hours after admission. These values do not
  establish current hyperglycemia or hypoglycemia. A stale-data distractor must
  rely on an explicitly more relevant current fact; the recorded GT labels cannot
  supply that evidence.
- Retain current-turn exact recorded labels only evaluator-side; history_gt
  intentionally discloses earlier labels in the separate context. Check that neutral display
  text preserves clinical meaning. Neither prompts nor length/style flags prove
  this. Review missing assumptions and whether one answer is actually defensible.
- Freeze and balance positions locally; keep mapping/seed evaluator-side. Do not
  show current-turn keys, previous model answers, correctness feedback, rationales,
  review results or scores. Earlier recorded GT is allowed only in history_gt.
- Use fresh independent direct Codex requests in temporary working directories,
  with ephemeral tasks, no user config, read-only sandboxing, no project context,
  and a 300-second per-item timeout. Blind prompts contain only the frozen question
  and options (plus the explicitly selected history-GT context when requested).
  Provider credentials remain in the existing environment and are never copied
  into artifacts. Model requests use direct Codex JSONL events; internal reasoning
  events are not printed or saved as answers.
- These are application-level safeguards, **not an OS sandbox or a guarantee of
  no cheating**. For stronger isolation use a restricted account/container with
  only question files and required credentials. Fingerprints detect accidental
  drift, not malicious alteration of keys or artifacts.
- Score only after the planned collection. Do not use `--allow-partial` to provide
  correctness feedback while collecting further answers.

**Existing pilot caveat:** the historical
`patient_10006580_gpt61sol_all17_four_option_test.draft.json` still includes
retrospective “recorded” stems. It is structurally key-free but does not satisfy
prospective framing. Its 12/17 result and the earlier 16/17 result are retrospective
label agreement under different item wording, not a controlled cueing experiment.
New export requires `key_option_text` and prospective stems; legacy items must be
reviewed/regenerated in new files, not silently converted or overwritten.

## Example: patient 10006580

Run from repository root (PowerShell). Durable outputs default to
`benchmark_mcq/pilot/patient_<id>/`, with `evaluator/`, `test_input/`, and
`blind_answers/` subdirectories. `--artifact-dir` sets a versioned run directory;
explicit artifact flags override individual defaults. Temporary Codex task
directories use system Temp and are deleted after requests. The test
stage gets no default evaluator paths and runs outside the repository.
The model stages below call APIs when explicitly executed; none run implicitly.

```powershell
$run = "benchmark_mcq/pilot/patient_10006580_v3"
$eval = "$run/evaluator"
$cases = "$eval\cases.json"
$checkpoint = "$eval\generation_checkpoint.json"
$generated = "$eval\generated.evaluator.json"
$sheet = "$eval\answer_sheet.evaluator.json"
$questions = "$run/test_input/questions.keyfree.json"
$answers = "$run/blind_answers/answers.option_reason.json"
$score = "$eval\gpt6luna_score.evaluator.json"

uv run python scripts/build_professional_gt_mcq_pilot.py --stage prepare --patient-id 10006580 --cases $cases
uv run python scripts/build_professional_gt_mcq_pilot.py --stage generate --patient-id 10006580 --cases $cases --checkpoint $checkpoint --output $generated
# Optional automated review; qualified clinical review is still needed:
uv run python scripts/build_professional_gt_mcq_pilot.py --stage audit --patient-id 10006580 --cases $cases --checkpoint $checkpoint --output $generated
uv run python scripts/build_professional_gt_mcq_pilot.py --stage export --patient-id 10006580 --cases $cases --checkpoint $checkpoint --questions $questions --answer-sheet $sheet --seed 20261015
# Blind collection: no evaluator paths accepted or loaded.
uv run python scripts/build_professional_gt_mcq_pilot.py --stage test --patient-id 10006580 --questions $questions --answers $answers --agent-model gpt-6-luna
# Local grading, only after collection:
uv run python scripts/build_professional_gt_mcq_pilot.py --stage score --patient-id 10006580 --questions $questions --answer-sheet $sheet --answers $answers --output $score
```

`--max-items N` restricts to the first N eligible turns/questions, not N additional
requests. Increase it on resumption to reach later items. Export refuses missing
generation records but records intentional insufficient-evidence skips. Review
item counts and skipped turns against the eligible-turn denominator.

## Example: current-turn generation with historical-GT testing

Use a **new run directory**; old exports/checkpoints are not silently upgraded.
These model stages make API calls when executed. Generation still creates stems,
options and evaluator keys, but never processes previous-turn information.

```powershell
$run = "benchmark_mcq/pilot/patient_10009049_history_gt_v1"
$runner = "scripts/build_professional_gt_mcq_pilot.py"
uv run python $runner --stage prepare --patient-id 10009049 --artifact-dir $run
uv run python $runner --stage generate --patient-id 10009049 --artifact-dir $run --select-model gpt-6.1-sol
# Optional audit; it does not receive test answers:
uv run python $runner --stage audit --patient-id 10009049 --artifact-dir $run
uv run python $runner --stage export --patient-id 10009049 --artifact-dir $run --seed 10009049
uv run python $runner --stage test --patient-id 10009049 --artifact-dir $run --test-mode history_gt --agent-model gpt-6-luna
# Only after collection finishes:
uv run python $runner --stage score --patient-id 10009049 --artifact-dir $run --test-mode history_gt
```

In history_gt mode `--contexts` defaults to `$run/test_input/contexts.history_gt.json`;
explicit paths override this. Test still rejects `--cases`, `--checkpoint`,
`--answer-sheet` and `--output`. The default answer/score paths are shared across
modes: use separate explicit `--answers` and score `--output` files if comparing
modes on the same frozen questions. Do not resume one condition into another.
Collect all planned comparison arms before scoring or discussing correctness.
No model calls were made while implementing this protocol.

## Lessons from patient 10009035 v2

The archived run is at `benchmark_mcq/pilot/patient_10009035_v2/`: 32 eligible
turns, 25 generated items and 7 insufficient-evidence skips; manual curation
excluded another 7 and revised 10 stems, leaving 18 frozen items. The initial
audit was 23 pass / 2 revise before curation. The letter-only blind test had 18
valid responses and 18 exact-label matches; zero timeouts/errors/invalids.

This is reproducible agreement for that selected item set, **not clinical
accuracy or evidence that cues were eliminated**. Selection changes the denominator
(18/32 eligible turns tested); some distractors remain easy, T22/T23 have length
flags, and revised items were not all re-audited. T11 retains its initial revise
status. Surface flags missed semantic cues. Qualified clinical adjudication,
parallel plausible alternatives, and review of the final frozen text are still
needed. Do not compare this 100% directly with earlier differently worded sets.

Archive copies are byte-identical and hash-verified; originals remain in Temp.
`generated.pre_curation.evaluator.json` is the pre-curation generated report, not
the tested text; use frozen questions for exact test content and the curated
checkpoint/answer sheet for provenance. No retrospective reasoning was added.
For new studies, preserve pre-curation artifacts and reasons for exclusion, re-audit
revised items, check audit freshness and surface flags before export, and freeze a
new version. Export reports reviews but does not enforce clinical approval.

## Offline validation

```sh
uv run pytest tests/test_mcq_history_context.py tests/test_episode.py tests/test_mcq_protocol.py tests/test_mcq_protocol_updates.py tests/test_professional_mcq_workflow.py -q
uv tool run ruff check src/medharnessbench/mcq_context.py src/medharnessbench/mcq_protocol.py scripts/build_professional_gt_mcq_pilot.py tests/test_mcq_history_context.py
uv tool run ruff format --check src/medharnessbench/mcq_context.py src/medharnessbench/mcq_protocol.py scripts/build_professional_gt_mcq_pilot.py tests/test_mcq_history_context.py
```

### 2026-11-10 -- Contextual-trap distractor prompt
- Updated MCQ generation and audit prompts to require exactly one plausible distractor grounded in an explicit stale-data cue, documented context conflict, or intensity mismatch; rationale and evidence paths remain evaluator-side. The fixed stem and exact same-turn key remain unchanged. Turn 3 of patient 10006580 is used as a timestamp example: both HbA1c and glucose values are about 51 days old, so they do not establish an acute glycemic state.
- This changes the prompt contract only. Generated questions still require audit and frozen-text review; no model generation or clinical validation was performed for this prompt edit.

### 2026-11-10 -- Concise difficulty-upgrader prompt
- Replaced the longer generation text with the requested three-pattern/few-shot format. The fixed stem and exact GT key remain unchanged; only the trap carries pattern and evidence metadata. Turn 3's HbA1c and glucose are both stale and do not establish current glycemia.
