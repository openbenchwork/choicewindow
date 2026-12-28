# Changelog

## v0.1.0 — 2026-12-28

Initial gated release.

### Added

- Pre-registered gate (`GATE.md`) with five success criteria and four kill criteria, frozen before implementation.
- Local deterministic `WordLevel` (whitespace) and byte-level `BPE` (`ByteLevel`) tokenizers built in-process with pinned `tokenizers==0.21.4`; no downloaded tokenizers or model weights.
- Independent causal-shift oracle (`oracle_layout`, `oracle_encode_pair`, `retained_context_ids`) matching the pinned `lm-eval==0.4.9.1` Hugging Face likelihood preparation path.
- `RecordingHFLM` subclassing the real pinned `lm_eval.models.huggingface.HFLM` with a deterministic recording replacement for model inference (`_model_call`) and a declared evidence-sensitive synthetic scorer (mechanism demonstration only).
- Grouped context/continuation JSONL fixture loader with declared evidence spans and context limits; 120 fixture questions across 2 tokenizer families x 3 context limits (60 equal controls, 40 unequal feasible, 20 unequal infeasible).
- Unequal-context detection, per-choice evidence-loss diagnostics, minimal common-context repair planning, explicit `evidence_cannot_fit` refusal, and repair verification from fresh real harness traces.
- Deterministic regeneration scripts: `experiments/generate_fixtures.py`, `experiments/run_experiment.py`, `experiments/check_gate.py`.
- Checked-in reports: `reports/gate.json`, `summary.json`, `oracle_check.json`, `detection.json`, `repair.json`, `synthetic_reversals.json`, `traces.jsonl` (480 original + 160 repaired traces), `findings.md`.
- CLI `choicewindow audit` and Python API; example fixture `examples/sample_questions.jsonl`.
- 35 tests (zero skipped), including live tests against the pinned HFLM path, gate freshness, and kill-criterion logic; Apache-2.0 license; packaging (`pyproject.toml`, `uv.lock`, `uv build`); GitHub Actions CI with offline and live jobs.

### Gate result

`gate_passed: true` — 480 real harness requests, 0 oracle mismatches, detection tp=60/fp=0/fn=0, repair verified=40/correct_refusals=20/changed_answers=0, synthetic winner reversals=40 (mechanism demonstration only; excluded from empirical model-performance claims). No kill criterion triggered.

### Known limitations

- Fixtures are locally constructed controlled questions, not a benchmark sample.
- Model inference is synthetic and deterministic; no pretrained model weights are loaded or evaluated.
- Repairs keep declared evidence spans as a minimal context and strip other context.
