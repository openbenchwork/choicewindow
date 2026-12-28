# choicewindow

Audit likelihood-based multiple-choice LLM evaluations for **within-question evidence inequality**: when longer answer choices silently cause more of the shared prompt to be truncated, different choices for the same question are evaluated against different evidence.

`choicewindow` exercises the real pinned `lm_eval` Hugging Face likelihood preparation path, reconstructs per-choice retained context with an independent oracle, flags questions whose choices do not see identical retained context, emits original and repaired token traces, verifies common-context repairs, and explicitly refuses repairs when the declared evidence cannot fit with the longest answer choice.

> **Gate status: PASSED** (`gate_passed: true`, `all_success_passed: true`, `kill_triggered: false`).
> All numbers below come from real runs of the checked-in code and fixtures; see `reports/gate.json`, `reports/summary.json`, `reports/traces.jsonl`, and `reports/findings.md`.
> **Synthetic winner reversals are a deterministic mechanism demonstration only and are excluded from empirical model-performance claims.**

## Honest snapshot (v0.1.0)

Pinned stack: `lm-eval==0.4.9.1`, `transformers==4.55.4`, `torch==2.8.0+cpu`, `tokenizers==0.21.4`, Python 3.11. CPU-only, offline at runtime, no model weights, no paid APIs, no secrets, no services/listeners.

| Pre-registered criterion | Threshold | Observed | Status |
|---|---|---:|---|
| **S1** Exercise 120 four-choice questions across two tokenizer families and three context limits, giving 480 real harness requests | `harness_requests == 480` | 480 original real HFLM requests (+160 repair-verification requests) | PASS |
| **S2** Match independently computed retained-context token IDs for all 480 requests | `oracle_mismatches == 0` | 0 (and 0 repair oracle mismatches across 160 repair traces) | PASS |
| **S3** Detect all 60 constructed unequal-context questions and flag none of the 60 equal-context controls | `tp == 60`, `fp == 0`, `fn == 0` | tp=60, fp=0, fn=0, tn=60; real-backend asymmetric questions=60 | PASS |
| **S4** Repair 40 feasible unequal-context questions with identical retained context across choices and unchanged continuation IDs; refuse all 20 infeasible evidence-retention cases | `repair.verified == 40`, `repair.correct_refusals == 20`, `repair.changed_answers == 0` | verified=40, correct_refusals=20, changed_answers=0 | PASS |
| **S5** Demonstrate >=12 choice-winner reversals with a declared deterministic evidence-sensitive synthetic scorer (mechanism demonstration only) | `synthetic_winner_reversals >= 12` | 40/40 feasible repairs reversed (synthetic mechanism demo only) | PASS |

Kill criteria (`real_backend_asymmetric_questions == 0`, any `oracle_mismatches > 0`, any `repair.changed_answers > 0`, failure of any success threshold) were all **not triggered**. See `GATE.md` and `experiments/check_gate.py`.

## What was and was not run

- **Run:** 120 constructed four-choice question instances = 2 locally built tokenizer families (`WordLevel` with whitespace pre-tokenizer; byte-level `BPE` with `ByteLevel` pre-tokenizer/decoder) x 3 context limits (32, 40, 48 tokens) x 20 questions per cell. 60 are equal-context controls; 60 are constructed unequal-context questions (40 feasible repairs, 20 infeasible evidence-retention cases). All 120 questions and all 40 feasible repairs were exercised through real `lm_eval==0.4.9.1` `HFLM.loglikelihood` request preparation, with model inference replaced by a deterministic recording replacement inside `HFLM._model_call`.
- **Not run:** No pretrained model weights were loaded or downloaded; no empirical model accuracy, benchmark validity study, or generation evaluation was performed. The synthetic scorer is a declared deterministic mechanism demonstration, not a model.

## Quick start

```bash
uv sync --locked

# Audit the two-question example fixture
uv run choicewindow audit \
  --input examples/sample_questions.jsonl \
  --output-dir .runtime/audit

# Deterministically regenerate fixtures and checked-in evidence
uv run python experiments/generate_fixtures.py
uv run python experiments/run_experiment.py
uv run python experiments/check_gate.py

# Verify
uv run ruff check .
uv run pytest -q          # 35 tests; offline subset with: uv run pytest -q -m "not live"
uv build
```

Expected sample CLI output: 2 questions audited, 1 unequal + 1 equal detected, 8 original requests, 4 repair-verification requests, written to `.runtime/audit/report.json` and `.runtime/audit/traces.jsonl`.

## CLI

```bash
choicewindow audit --input QUESTIONS.jsonl --output-dir .runtime/audit
```

Writes:

- `report.json` — per-question detection, retained-context lengths, per-choice evidence loss, repair feasibility/verification or explicit refusal reason, synthetic note.
- `traces.jsonl` — original and repaired per-choice token traces (`continuation_token_ids`, `retained_context_ids`, `input_token_ids`, oracle comparison, evidence spans retained/lost).

Fixtures are grouped JSONL, one question per line:

```json
{
  "id": "wordlevel-L32-uf-01",
  "tokenizer": "wordlevel",
  "max_length": 32,
  "context": "witness amber lorem ... answer : ",
  "continuations": ["amber", "cedar bloom", "flint river stone", "basalt basalt basalt basalt basalt"],
  "labels": ["A", "B", "C", "D"],
  "evidence_spans": [{"start": 0, "end": 13, "text": "witness amber"}],
  "fixture_category": "unequal_feasible"
}
```

- `tokenizer` selects one of the two locally built tokenizer families (`wordlevel`, `byte_bpe`). The local WordLevel vocabulary is fixed to the project's controlled fixture vocabulary; byte-level BPE handles arbitrary UTF-8 input without unknown tokens.
- `max_length` is the declared context limit in tokens.
- `evidence_spans` are character offsets into `context`; `text` is optional but validated when present.
- `fixture_category` is optional metadata used only for gate scoring; detection does not read it.

## Python API

```python
from choicewindow import (
    build_tokenizer,
    load_questions,
    oracle_layout,
    plan_repair,
    repaired_question,
    verify_repair_traces,
    HarnessRunner,
    build_synthetic_config,
)

tok = build_tokenizer("byte_bpe")
questions = load_questions("fixtures/questions.jsonl")
q = questions[0]
layout = oracle_layout(tok, q.context, q.continuations[0], q.max_length)
plan = plan_repair(q, tok)  # feasible plan or explicit refusal_reason
```

Key objects:

- `oracle_layout(tokenizer, context, continuation, max_length)` — independent causal-shift layout (`retained_context_ids`, `continuation_ids`, `input_ids`, `allowed_context_tokens`).
- `HarnessRunner(tokenizer_name, max_length, scorer_config)` — runs single or batched real `HFLM.loglikelihood` requests with a recording `_model_call`; `score_request()` returns a `RequestTrace`.
- `plan_repair(question, tokenizer)` — minimal common-context repair built from declared evidence spans, or explicit `evidence_cannot_fit` refusal.
- `verify_repair_traces(...)` — checks identical retained context, full context retention, evidence retention, unchanged continuation IDs, and oracle match from real traces.

## How it works (summary)

For causal LMs the pinned harness builds

```python
inp = (context_enc + continuation_enc)[-(max_length + 1):][:-1]
```

Because the final token is dropped from the input and logits predict the next token, a continuation of `m` tokens leaves at most `max_length - m + 1` context tokens (causal shift). Longer choices therefore see a shorter suffix of shared context. `choicewindow` compares the real recorded retained context token IDs across choices for each question, reports which declared evidence spans each choice lost, and plans a minimal common context that keeps all declared evidence and unchanged continuation IDs. If the minimal context exceeds `max_length - longest_continuation_tokens + 1`, repair is explicitly refused rather than silently dropping evidence.

See `docs/methodology.md` for full derivations, fixture construction, synthetic scorer definition, and verification rules.

## Prior art and limitations

**Prior art (bounded search, 2026-12-28, from proposal):**

- EleutherAI `lm-evaluation-harness` v0.4.9.1 Hugging Face backend (`lm_eval/models/huggingface.py`): the real scoring path truncates each combined context and continuation independently from the left.
- Harness issue #3421: requests an option to skip overlength examples; skipping long examples does not establish whether all retained alternatives saw the same evidence.
- Aleph Alpha's multiple-choice tokenization analysis ("Mind the Tokenizer"): investigates answer formatting and tokenization effects; this project targets within-question retained-evidence equality and verified common-context repair.
- Adjacent projects in this workspace (`promptshift`, `pplledger`) address release comparisons and sliding-window accounting respectively, not grouped within-question evidence equality.

**Limitations:**

- Fixtures are locally constructed controlled questions with declared evidence spans, not a sampled public benchmark.
- Inference is a deterministic synthetic scorer inside real `HFLM._model_call`; no model weights are loaded, and the 40 winner reversals are **mechanism demonstrations only**, excluded from empirical model-performance claims.
- The common-context repair keeps declared evidence spans as a minimal context and strips other context; inspect emitted repaired contexts to confirm task semantics beyond the declared evidence spans.
- Scope is the pinned `lm-eval==0.4.9.1` causal Hugging Face likelihood preparation path and two locally built tokenizer families (WordLevel and byte-level BPE) at context limits 32, 40, 48.
- This is a diagnostic/repair prototype, not a maintained upstream fix; no upstream issues or PRs were filed and no maintainer confirmation is claimed.

## Repository layout

```
GATE.md                      pre-registered criteria and kill criteria (frozen)
fixtures/questions.jsonl     120 grouped context/continuation questions (generated deterministically)
examples/sample_questions.jsonl  two-question CLI example
src/choicewindow/            local tokenizers, oracle, real-HFLM recorder, audit, repair, CLI
experiments/                 generate_fixtures.py, run_experiment.py, check_gate.py
reports/                     checked-in evidence: gate.json, summary.json, traces.jsonl, ...
tests/                       35 tests (live tests marked `live`)
docs/methodology.md          methodology and derivations
.runtime/                    ignored runtime artifacts
```

## License

Apache-2.0. See `LICENSE`.
