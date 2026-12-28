# choicewindow — pre-registered gate

Copied verbatim (thresholds frozen, never weakened) from the selected proposal in
`proposals/batch-18-selected.md` §1 before any implementation.

## Success criteria

| ID | Criterion (threshold) | Automated evidence | Check command |
|---|---|---|---|
| S1 | Exercise 120 four-choice questions across two tokenizer families and three context limits, giving 480 real harness requests. | `gate.json → harness_requests == 480` | `uv run python experiments/check_gate.py` |
| S2 | Match independently computed retained-context token IDs for all 480 requests. | `oracle_mismatches == 0` | `uv run python experiments/check_gate.py` |
| S3 | Detect all 60 constructed unequal-context questions and flag none of the 60 equal-context controls. | `detection.tp == 60`, `detection.fp == 0`, `detection.fn == 0` | `uv run python experiments/check_gate.py` |
| S4 | Repair 40 feasible unequal-context questions with identical retained context across choices and unchanged continuation IDs. Refuse all 20 infeasible evidence-retention cases. | `repair.verified == 40`, `repair.correct_refusals == 20`, `repair.changed_answers == 0` | `uv run python experiments/check_gate.py` |
| S5 | Demonstrate at least 12 choice-winner reversals using a declared deterministic evidence-sensitive synthetic scorer. Synthetic reversals are labelled mechanism demonstrations only and excluded from empirical model-performance claims. | `synthetic_winner_reversals >= 12` | `uv run python experiments/check_gate.py` |

## Kill criteria

- **K1:** `real_backend_asymmetric_questions == 0` (the real pinned lm-eval harness
  likelihood preparation path shows no asymmetric-context questions).
- **K2:** any `oracle_mismatches > 0` (our retained-context reconstruction disagrees
  with the real harness request preparation).
- **K3:** any `repair.changed_answers > 0` (a verified common-context repair changes
  a continuation token ID).
- **K4:** failure to meet any success threshold (S1–S5).

Synthetic winner reversals are mechanism demonstrations only and are never
reported as empirical model-performance results. No model weights, paid APIs,
secrets, or public services/listeners are used; runtime artifacts stay under
ignored `.runtime/`.

## Decision rule

All five success criteria must pass and no kill criterion may trigger. Only then
may a public repo, tag, and release be created. Otherwise nothing is published.

## Post-release distribution (not a gate criterion)

Stars, downloads, external adoption, upstream issues/PRs, or maintainer responses
are explicitly outside this gate and do not count toward it.
