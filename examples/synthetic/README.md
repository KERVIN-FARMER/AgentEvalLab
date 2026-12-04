# Artificial artifact walkthrough

These saved examples use artificial data and a scripted answer. No patient record,
API credential or model request was used. The files illustrate artifact formats;
the question is a demonstration rather than an output of the standard generation
stage or a clinically adjudicated item. The match rate is not a model score.

| Artifact | Purpose |
| --- | --- |
| [safe_view.synthetic.json](test_input/safe_view.synthetic.json) | Artificial episode input without evaluator labels |
| [questions.keyfree.json](test_input/questions.keyfree.json) | Four frozen choices without answer keys |
| [answer_sheet.synthetic.json](evaluator/answer_sheet.synthetic.json) | Artificial evaluator key and question fingerprint |
| [answers.simulated.json](blind_answers/answers.simulated.json) | Scripted response; no model was called |
| [score.simulated.json](evaluator/score.simulated.json) | Saved local score for the scripted response |

To recompute the score, run the following from the repository root after installing
its dependencies. This uses the existing source-code CLI and makes no model calls:

```sh
uv run python scripts/build_professional_gt_mcq_pilot.py --stage score --patient-id synthetic_demo --questions examples/synthetic/test_input/questions.keyfree.json --answer-sheet examples/synthetic/evaluator/answer_sheet.synthetic.json --answers examples/synthetic/blind_answers/answers.simulated.json --output runs/synthetic_score_v1.json
```

Use a new output path each time and leave these saved examples unchanged. The
expected result is one valid scripted answer and one exact label match.

The directories show separate artifact roles. Sibling directories alone do not
isolate an agent's read permissions: evaluator files must be kept outside an actual
blind-test workspace. This local scoring step deliberately reads both the collected
answer and evaluator key after collection.
