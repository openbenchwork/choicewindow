# Findings — choicewindow v0.1.0

_Generated deterministically by `experiments/run_experiment.py` from real pinned lm-eval v0.4.9.1 request traces; no hand-edited numbers._

## What was run

- **120 four-choice questions** across **2 locally constructed tokenizer families** (`wordlevel`, `byte_bpe`) and **3 context limits** (32, 40, 48 tokens), producing **480 real HFLM requests** through the pinned `lm_eval==0.4.9.1`, `transformers==4.55.4`, `torch==2.8.0+cpu` likelihood preparation path.
- Model inference was replaced inside `HFLM._model_call` by a deterministic evidence-sensitive **synthetic scorer** (recording the real prepared input token IDs). **This is a mechanism demonstration only and is excluded from empirical model-performance claims.**

## Headline results

| Metric | Observed |
|---|---:|
| Real harness requests (original) | 480 |
| Independent oracle mismatches | 0 |
| Constructed unequal questions detected (TP / FP / FN) | 60 / 0 / 0 |
| Real-backend asymmetric questions | 60 |
| Feasible repairs verified (identical retained context, unchanged continuation IDs) | 40 / 40 |
| Correct refusals for infeasible evidence retention | 20 / 20 |
| Repaired questions whose continuation IDs changed | 0 |
| Synthetic choice-winner reversals (mechanism demonstration only) | 40 / 40 feasible repairs |

## Mechanism

For causal LMs, the harness truncates each combined context and continuation from the left to `max_length + 1` tokens and drops the final token before the forward pass. Because logits predict the next token, a continuation of `m` tokens leaves at most `max_length - m + 1` context tokens (causal shift). Longer choices therefore see a shorter suffix of the shared context.

The fixtures place a declared evidence span at the start of a longer shared context. Under original evaluation requests, the shortest choice retains the evidence while the longest choice loses it, producing unequal retained-context token IDs across choices. Here, every constructed unequal question (60) showed unequal retained context on the real harness path, while none of the equal-context controls (60) were flagged.

## Repair and refusal

The common-context repair keeps the declared evidence span texts in order as a minimal shared context (preserving trailing whitespace so continuation tokenization is unchanged). It fits when the minimal context length is at most `max_length - longest_continuation_tokens + 1`. All 40 feasible unequal questions were repaired and verified from fresh harness traces: retained context token IDs were identical across all four choices, evidence was retained, and continuation token IDs were unchanged (0 changed answers). All 20 infeasible cases were explicitly refused with `evidence_cannot_fit` because the minimal declared-evidence context exceeded the longest continuation's remaining budget.

## Synthetic reversal demonstration (not model performance)

The declared synthetic scorer boosts evidence-answer tokens when the evidence marker sequence is present in the retained input row, and otherwise boosts default-answer tokens with a stronger boost. On original unequal requests the long default choice can win after losing the evidence; on repaired common-context requests all choices retain the evidence and the evidence-answer choice wins. This produced **40 winner reversals** across the 40 feasible repairs. These numbers demonstrate the causal mechanism only; they are not claims about any real model or benchmark.

## Honest scope and limitations

- Fixtures are constructed locally for controlled mechanism testing, not sampled from a benchmark.
- Inference is synthetic and deterministic; no model weights are loaded and no real model accuracy is measured.
- The experiment covers the pinned lm-eval v0.4.9.1 causal Hugging Face likelihood preparation path with two local tokenizer families (WordLevel and byte-level BPE) and context limits 32, 40, 48.
- The common-context repair strips non-evidence context; consumers should inspect the emitted repaired context to confirm it preserves task semantics beyond the declared evidence spans.

## Prior art

- EleutherAI `lm-evaluation-harness` v0.4.9.1 Hugging Face backend (`lm_eval/models/huggingface.py`): per-request left truncation of `context_enc + continuation_enc`.
- Harness issue #3421 requests skipping overlength examples, which does not establish within-question evidence equality.
- Aleph Alpha's multiple-choice tokenization analysis covers answer formatting/tokenization effects; this project focuses on within-question retained-evidence equality and verified common-context repair.
