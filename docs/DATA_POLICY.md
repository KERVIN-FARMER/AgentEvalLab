# Data access and public release policy

The public portfolio contains source code, documentation, synthetic fixtures and
artificial saved examples. It excludes patient-derived episodes, MCQ datasets,
clinical contexts, patient-derived evaluator answer sheets, raw model answers
and logs. The clearly marked synthetic evaluator sheet is artificial.

The private local experimental corpus was derived from MIMIC-IV and contains 15
patient episodes and 325 turns. It remains local under the original access and
sharing conditions. De-identification does not itself grant redistribution rights.
Users conducting experiments must obtain their own permitted source data and
follow the applicable PhysioNet/MIMIC-IV and institutional conditions.

Aggregate counts in the README and case study describe locally verified artifacts;
they do not make the private corpus downloadable or clinically validated. Dataset
versions can reuse turns, so historical set counts are not independent cohorts.
No new data or software license is assigned by this release.

API credentials, personal harness configuration and the original Git history are
excluded. The history contained a personal credential; its owner should rotate it.
The new public history preserves contributor attribution in CREDITS.md.

New runs should use ignored runs/ or benchmark_mcq/pilot/ directories. Do not
commit model logs, patient contexts, keys, .env files or personal CLI configuration.
Review any future addition before publication; public test fixtures must remain
artificial and must not be copied from private patient records.
