# Methodology

## Problem

In likelihood-based multiple-choice evaluation, each answer choice is scored as a `(context, continuation)` pair. `choicewindow` audits whether all choices of a question are evaluated against the same retained context, or whether longer continuations silently truncate more of the shared context and remove decisive evidence for some choices.

## Real pinned harness path

The experiment pins `lm-eval==0.4.9.1`, `transformers==4.55.4`, `torch==2.8.0+cpu` (CPU wheels), and uses the real `lm_eval.models.huggingface.HFLM` / `TemplateLM` likelihood implementation:

1. `TemplateLM.loglikelihood` calls `_encode_pair(context, continuation)`. Trailing whitespace at the end of the context is shifted onto the start of the continuation; then `context_enc = tok_encode(context)` and `continuation_enc = tok_encode(context + continuation)[len(context_enc):]`.
2. `HFLM._loglikelihood_tokens` builds the causal input as
   `inp = (context_enc + continuation_enc)[-(max_length + 1):][:-1]`.
3. `RecordingHFLM` subclasses `HFLM` and overrides only `_model_call` (plus a transparent recording wrapper around `_encode_pair`). `_model_call` records each real prepared input token row and returns deterministic synthetic logits. No model weights are loaded; no network or Hub access is used at runtime.

`RecordingHFLM` is checked by live tests to be a subclass of real `HFLM` and to inherit `TemplateLM.loglikelihood` and `HFLM._loglikelihood_tokens`.

## Causal-shift retained-context derivation

Let the context tokens be `C` and continuation tokens be `K` with `m = |K|`. The combined sequence `C + K` is truncated from the left to the last `max_length + 1` tokens; the final token (the last continuation token) is then dropped from the model input because causal logits predict the next token.

- The input contains the retained context tokens followed by `K[:-1]`.
- The continuation always fits completely in the scored logits when `m <= max_length` (asserted by the harness).
- The number of context tokens retained is at most `max_length - (m - 1) = max_length - m + 1`.
- Retained context token IDs are the suffix of `C` of length `min(|C|, max_length - m + 1)`.

This explains the "causal shift": even when the continuation occupies the whole window (`m == max_length`), one context token remains in the input. `choicewindow/oracle.py` implements this independently from tokenizer IDs without calling lm-eval. The experiment compares oracle retained-context token IDs (and full input layout) with the recorded real HFLM input for every request.

Trailing whitespace at the end of the context is moved to the continuation by `_encode_pair`; the oracle reproduces this rule. All fixtures end with a single trailing space, and repairs preserve it so continuation token IDs stay unchanged.

## Fixtures

Generated deterministically by `experiments/generate_fixtures.py` into `fixtures/questions.jsonl`:

- 2 tokenizer families x 3 context limits (32, 40, 48) x 20 questions per cell = **120 four-choice questions**.
- Per cell: 10 equal-context controls and 10 constructed unequal-context questions.
- Across cells: **60 equal-context controls**; **60 constructed unequal** = **40 unequal-feasible** + **20 unequal-infeasible**.

Choices are fixed controlled answer phrases with continuation token lengths 1, 2, 3, and 5 under both tokenizers:

- A: `amber` (evidence-answer target)
- B: `cedar bloom`
- C: `flint river stone`
- D: `basalt basalt basalt basalt basalt` (longest; default-answer target)

Contexts begin with declared evidence `witness amber`, followed by filler, then a fixed query suffix and trailing space:

- **Equal control:** context length <= `max_length - m_longest + 1`, so all four choices retain the full identical context.
- **Unequal feasible:** context length = `R_longest + k` with `2 <= k <= m_longest - m_shortest`, so the shortest choice retains the full context including evidence, the longest choice truncates from the left and loses the declared evidence, and the declared evidence alone fits when combined with the longest continuation.
- **Unequal infeasible:** the declared evidence span itself tokenizes to more than `R_longest = max_length - m_longest + 1` tokens, so no common-context repair preserving that evidence and the complete longest continuation can fit.

Evidence spans are declared as character offsets (and validated text) in each JSONL record.

## Tokenizers

Built in-process locally with `tokenizers==0.21.4` and wrapped as `transformers.PreTrainedTokenizerFast`:

- **wordlevel:** `tokenizers.models.WordLevel` with fixed vocabulary and `Whitespace` pre-tokenizer.
- **byte_bpe:** `tokenizers.models.BPE` trained deterministically on a fixed local corpus, with `ByteLevel` pre-tokenizer and `ByteLevel` decoder, covering the 256-byte alphabet (arbitrary UTF-8 input decodes losslessly).

Both tokenizers set distinct `<pad>`, `<eos>`, and `<unk>` special tokens. The build is deterministic; signatures are hashed into `reports/summary.json`.

## Detection

A question is flagged as unequal-context when the retained shared-context token IDs recorded from the real harness requests are not identical across all of its choices. The detector uses only the real traces, not `fixture_category`. For each choice, declared evidence spans are mapped to context token indices via offset mapping and marked retained only if every token overlapping the span survives in the retained suffix. Reports show exactly which evidence spans each choice lost.

## Repair and refusal

For each detected unequal question, `plan_repair` constructs a minimal common context:

1. Take the declared evidence span texts in original order, join with single spaces, and preserve the original trailing whitespace.
2. Compute continuation token lengths and the allowed context budget under the longest continuation: `allowed = max_length - max_continuation_tokens + 1`.
3. If the candidate context token length exceeds `allowed`, refuse explicitly with `evidence_cannot_fit` (recording minimal tokens vs allowed tokens). If a continuation itself exceeds `max_length`, refuse with `continuation_exceeds_limit`.
4. Otherwise emit the repaired context and updated evidence span offsets.

Each feasible repair is verified through four fresh real harness requests (160 repair-verification requests total, reported separately from the 480 original evaluation requests):

- retained context token IDs identical across all four choices;
- full repaired context retained (no truncation for any choice);
- every declared evidence span retained for every choice;
- continuation token IDs unchanged versus the original requests (changed choices counted as `changed_answers`);
- oracle match on repaired traces.

## Synthetic evidence-sensitive scorer (mechanism demonstration only)

Model inference inside `HFLM._model_call` is replaced by `SyntheticEvidenceScorer`:

- Marker token sequence: encoding of `witness amber` for the active tokenizer (both marker tokens must appear contiguously in the prepared input row).
- If the marker is present: logits at all positions boost the token IDs of choice A's continuation with `evidence_boost = 6.0`.
- If the marker is absent: logits boost the token IDs of choice D's continuation with `default_boost = 14.0`.
- All other logits are 0 and all positions in a row use the same vector; logits are float32 deterministic.

Under original unequal requests, short choices retain the marker and favor A, while the longest choice loses the marker and receives the stronger default boost favoring D, so D can win. Under verified repairs all choices retain the marker, so A wins while D receives no boost. Winner is argmax synthetic loglikelihood. A choice-winner reversal is counted when the original winner differs from the repaired winner.

**These reversals demonstrate the truncation/evidence mechanism only and are excluded from empirical model-performance claims.** They are labelled as mechanism demonstrations in `reports/synthetic_reversals.json`, `reports/gate.json`, `reports/findings.md`, and the README.

## Gate automation and reproducibility

`experiments/check_gate.py` recomputes every criterion and kill criterion from checked-in evidence:

- counts original/repaired traces in `reports/traces.jsonl`;
- recomputes oracle mismatches by comparing stored recorded IDs with oracle IDs;
- recomputes detection tp/fp/fn/tn from retained-context token IDs grouped by question and compares with `fixture_category`;
- recomputes repair verification from original/repaired traces and `reports/repair.json` plans (including refusal correctness);
- recomputes synthetic winner reversals from stored per-choice loglikelihoods in traces and checks mechanism-demo labelling;
- writes `reports/gate.json` with per-criterion `{id, description, threshold, observed, passed}`, kill criteria `{id, description, observed, triggered}`, `all_success_passed`, `kill_triggered`, and `gate_passed`.

All report files are deterministic (sorted keys, no timestamps, loglikelihoods rounded to 3 decimals for cross-CPU reproducibility, environment metadata limited to pinned versions/architecture). CI collects both offline and live jobs, runs live regeneration, asserts the gate passes, and verifies checked-in reports and gate freshness with `git diff --exit-code reports/`.

## Scope and limitations

Covered: real pinned lm-eval v0.4.9.1 causal Hugging Face request preparation; two local tokenizer families; context limits 32/40/48; grouped JSONL with declared evidence spans; detection, repair, explicit refusal, and synthetic mechanism reversal.

Not covered: pretrained model inference or accuracy; benchmark sampling; non-causal/seq2seq backends; other harness versions; semantic validation beyond declared evidence spans; maintainer-confirmed upstream reports (none filed or claimed).
