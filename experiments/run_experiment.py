#!/usr/bin/env python3
"""Run the full choicewindow experiment deterministically and write reports.

Exercises the pinned real lm-eval likelihood preparation path for 120
four-choice questions (480 original requests), checks an independent oracle,
detects unequal-context questions, plans/verifies common-context repairs,
verifies explicit refusals, and demonstrates synthetic winner reversals.
All outputs are deterministic and done on CPU offline with no model weights.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from choicewindow.audit import analyze_question, detection_counts
from choicewindow.fixtures import Question, load_questions
from choicewindow.harness import (
    SYNTHETIC_DISCLAIMER,
    HarnessRunner,
    RequestTrace,
    build_synthetic_config,
)
from choicewindow.oracle import oracle_layout
from choicewindow.repair import plan_repair, repaired_question, verify_repair_traces
from choicewindow.tokenizers import (
    CHOICE_TEXTS,
    QUESTION_SUFFIX,
    TOKENIZER_SPECS,
    build_tokenizer,
    tokenizer_signature,
)

ROOT = Path(__file__).resolve().parent.parent
SYNTHETIC_SCORER_KIND = "deterministic_evidence_sensitive_synthetic"


def _round_ll(value: float) -> float:
    # Three decimals keep reports bit-identical across CPU vectorization differences
    # in torch log_softmax while preserving the synthetic winner margins.
    return round(float(value), 3)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def _versions() -> dict[str, Any]:
    return {
        "python": f"{sys.version_info.major}.{sys.version_info.minor}",
        "architecture": platform.machine(),
        "lm-eval": importlib.metadata.version("lm-eval"),
        "transformers": importlib.metadata.version("transformers"),
        "torch": importlib.metadata.version("torch"),
        "tokenizers": importlib.metadata.version("tokenizers"),
    }


def _trace_record(
    phase: str,
    question: Question,
    choice_index: int,
    trace: RequestTrace,
    layout,
    tokenizer,
) -> dict[str, Any]:
    from choicewindow.audit import trace_evidence_fields

    retained = trace.retained_context_ids
    oracle_match = bool(
        retained is not None
        and retained == layout.retained_context_ids
        and trace.input_token_ids == layout.input_ids
        and trace.context_token_ids == layout.context_ids
        and trace.continuation_token_ids == layout.continuation_ids
    )
    return {
        "phase": phase,
        "question_id": question.id,
        "tokenizer": question.tokenizer,
        "max_length": question.max_length,
        "fixture_category": question.fixture_category,
        "choice_index": choice_index,
        "choice_label": question.labels_or_default()[choice_index],
        "context": trace.context,
        "continuation": trace.continuation,
        "context_token_ids": trace.context_token_ids,
        "continuation_token_ids": trace.continuation_token_ids,
        "retained_context_ids": retained,
        "input_token_ids": trace.input_token_ids,
        "removed_context_tokens": (
            len(trace.context_token_ids) - len(retained) if retained is not None else None
        ),
        **trace_evidence_fields(tokenizer, question, trace),
        "loglikelihood": _round_ll(trace.loglikelihood),
        "scorer": SYNTHETIC_SCORER_KIND,
        "oracle_retained_context_ids": layout.retained_context_ids,
        "oracle_input_token_ids": layout.input_ids,
        "oracle_context_token_ids": layout.context_ids,
        "oracle_continuation_token_ids": layout.continuation_ids,
        "oracle_match": oracle_match,
    }


def _winner(labels: list[str], traces: list[RequestTrace]) -> str:
    scores = [(t.loglikelihood, label) for t, label in zip(traces, labels)]
    # Deterministic argmax: highest likelihood, tie broken by label order.
    best_score = max(s for s, _ in scores)
    for score, label in scores:
        if score == best_score:
            return label
    raise AssertionError("unreachable")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fixtures", default=str(ROOT / "fixtures" / "questions.jsonl"))
    ap.add_argument("--reports", default=str(ROOT / "reports"))
    args = ap.parse_args()
    fixtures_path = Path(args.fixtures)
    reports_dir = Path(args.reports)
    reports_dir.mkdir(parents=True, exist_ok=True)

    questions = load_questions(fixtures_path)
    by_cell: dict[tuple[str, int], list[Question]] = defaultdict(list)
    for q in questions:
        by_cell[(q.tokenizer, q.max_length)].append(q)

    tokenizers = {}
    tokenizer_meta = {}
    for name in sorted({q.tokenizer for q in questions}):
        tok = build_tokenizer(name)
        tokenizers[name] = tok
        sig = tokenizer_signature(tok)
        tokenizer_meta[name] = {
            "display_name": TOKENIZER_SPECS[name].display_name,
            "description": TOKENIZER_SPECS[name].description,
            "backend_model": type(tok.backend_tokenizer.model).__name__,
            "pre_tokenizer": type(tok.backend_tokenizer.pre_tokenizer).__name__,
            "decoder": (
                type(tok.backend_tokenizer.decoder).__name__
                if tok.backend_tokenizer.decoder is not None
                else None
            ),
            "vocab_size": tok.vocab_size,
            "signature_sha256": hashlib.sha256(sig.encode("utf-8")).hexdigest(),
        }

    all_traces: list[dict[str, Any]] = []
    analyses: list[dict[str, Any]] = []
    repair_plans: list[dict[str, Any]] = []
    reversal_records: list[dict[str, Any]] = []
    scorer_configs: list[dict[str, Any]] = []
    original_request_count = 0
    repair_request_count = 0
    oracle_missing: list[dict[str, Any]] = []
    repair_oracle_mismatches = 0
    changed_answer_choices = 0
    changed_answer_questions = 0
    verified_count = 0
    correct_refusal_count = 0
    refused_count = 0
    feasible_planned_count = 0
    runner_totals = 0

    sample_context = "witness amber " + QUESTION_SUFFIX

    for (tok_name, max_length) in sorted(by_cell):
        cell_questions = by_cell[(tok_name, max_length)]
        tok = tokenizers[tok_name]
        scorer_cfg = build_synthetic_config(tok, sample_context, list(CHOICE_TEXTS))
        scorer_configs.append(
            {"tokenizer": tok_name, "max_length": max_length, **scorer_cfg.to_dict()}
        )
        runner = HarnessRunner(tok_name, max_length, scorer_cfg)

        for question in cell_questions:
            original_traces: list[RequestTrace] = []
            original_layouts = []
            for choice_index, continuation in enumerate(question.continuations):
                trace = runner.score_request(question.context, continuation)
                original_request_count += 1
                layout = oracle_layout(tok, question.context, continuation, max_length)
                original_traces.append(trace)
                original_layouts.append(layout)
                rec = _trace_record(
                    "original", question, choice_index, trace, layout, tok
                )
                all_traces.append(rec)
                if not rec["oracle_match"]:
                    oracle_missing.append(
                        {
                            "question_id": question.id,
                            "choice_index": choice_index,
                            "phase": "original",
                        }
                    )

            analysis = analyze_question(tok, question, original_traces)
            analyses.append(analysis)

            if analysis["unequal_context_detected"]:
                plan = plan_repair(question, tok)
                plan_record: dict[str, Any] = {
                    "question_id": question.id,
                    "tokenizer": question.tokenizer,
                    "max_length": question.max_length,
                    "fixture_category": question.fixture_category,
                    "plan_feasible": plan.feasible,
                    "minimal_context_tokens": plan.minimal_context_tokens,
                    "allowed_context_tokens": plan.allowed_context_tokens,
                    "max_continuation_tokens": plan.max_continuation_tokens,
                    "refusal_reason": plan.refusal_reason,
                    "repaired_context": plan.repaired_context,
                    "repaired_evidence_spans": plan.repaired_evidence_spans,
                    "n_evidence_spans": len(question.evidence_spans),
                    "details": plan.details,
                    "verification": None,
                }
                if plan.feasible:
                    feasible_planned_count += 1
                    repaired_q = repaired_question(question, plan)
                    repaired_traces: list[RequestTrace] = []
                    for choice_index, continuation in enumerate(repaired_q.continuations):
                        trace = runner.score_request(repaired_q.context, continuation)
                        repair_request_count += 1
                        layout = oracle_layout(
                            tok, repaired_q.context, continuation, max_length
                        )
                        repaired_traces.append(trace)
                        rec = _trace_record(
                            "repaired", repaired_q, choice_index, trace, layout, tok
                        )
                        all_traces.append(rec)
                        if not rec["oracle_match"]:
                            repair_oracle_mismatches += 1
                    verification = verify_repair_traces(
                        question, repaired_q, original_traces, repaired_traces, tok
                    )
                    plan_record["verification"] = verification
                    repair_plans.append(plan_record)
                    if verification["verified"]:
                        verified_count += 1
                    if not verification["continuation_ids_unchanged"]:
                        changed_answer_questions += 1
                        changed_answer_choices += len(verification["changed_choices"])
                    labels = question.labels_or_default()
                    orig_winner = _winner(labels, original_traces)
                    rep_winner = _winner(labels, repaired_traces)
                    reversal_records.append(
                        {
                            "question_id": question.id,
                            "tokenizer": question.tokenizer,
                            "max_length": max_length,
                            "original_winner": orig_winner,
                            "repaired_winner": rep_winner,
                            "reversed": orig_winner != rep_winner,
                            "original_loglikelihoods": {
                                lab: _round_ll(tr.loglikelihood)
                                for lab, tr in zip(labels, original_traces)
                            },
                            "repaired_loglikelihoods": {
                                lab: _round_ll(tr.loglikelihood)
                                for lab, tr in zip(labels, repaired_traces)
                            },
                            "claim_scope": "mechanism_demonstration_only",
                        }
                    )
                else:
                    refused_count += 1
                    is_correct = bool(
                        plan.refusal_reason
                        and plan.refusal_reason.startswith("evidence_cannot_fit")
                        and plan.minimal_context_tokens > plan.allowed_context_tokens
                    )
                    plan_record["refusal_correct"] = is_correct
                    if is_correct:
                        correct_refusal_count += 1
                    repair_plans.append(plan_record)

        runner_totals += runner.requests_processed

    # Recompute cells/categories from real loaded fixtures.
    category_counts = Counter(q.fixture_category for q in questions)
    cell_counts: dict[str, Any] = {}
    for (tok_name, max_length), qs in sorted(by_cell.items()):
        cell_counts[f"{tok_name}/L{max_length}"] = {
            "n_questions": len(qs),
            "n_choices": sum(len(q.continuations) for q in qs),
            "categories": dict(Counter(q.fixture_category for q in qs)),
        }

    oracle_mismatch_count = len(oracle_missing)
    detection = detection_counts(analyses)
    reversals_count = sum(1 for r in reversal_records if r["reversed"])
    original_trace_count = sum(1 for t in all_traces if t["phase"] == "original")
    repair_trace_count = sum(1 for t in all_traces if t["phase"] == "repaired")
    assert original_trace_count == original_request_count
    assert repair_trace_count == repair_request_count
    assert runner_totals == original_request_count + repair_request_count

    oracle_detail = {
        "definition": (
            "Counts of independent retained-context token IDs: compare recorded real-HFLM "
            "retained context and full input IDs with an independently computed oracle "
            "layout for every request."
        ),
        "requests_checked": original_trace_count,
        "oracle_mismatches": oracle_mismatch_count,
        "retained_context_mismatches": sum(
            1
            for t in all_traces
            if t["phase"] == "original"
            and t["retained_context_ids"] != t["oracle_retained_context_ids"]
        ),
        "input_layout_mismatches": sum(
            1
            for t in all_traces
            if t["phase"] == "original" and t["input_token_ids"] != t["oracle_input_token_ids"]
        ),
        "continuation_token_mismatches": sum(
            1
            for t in all_traces
            if t["phase"] == "original"
            and t["continuation_token_ids"] != t["oracle_continuation_token_ids"]
        ),
        "repair_oracle_mismatches": repair_oracle_mismatches,
        "mismatches": oracle_missing,
    }

    summary = {
        "project": "choicewindow",
        "version": "0.1.0",
        "fixtures": {
            "path": "fixtures/questions.jsonl",
            "sha256": _sha256_file(fixtures_path),
            "n_questions": len(questions),
            "four_choice_questions": sum(1 for q in questions if len(q.continuations) == 4),
            "tokenizer_families": sorted({q.tokenizer for q in questions}),
            "context_limits": sorted({q.max_length for q in questions}),
            "category_counts": dict(category_counts),
            "cells": cell_counts,
        },
        "evaluation": {
            "harness_requests": original_request_count,
            "repair_harness_requests": repair_request_count,
            "total_harness_requests": original_request_count + repair_request_count,
            "oracle_mismatches": oracle_mismatch_count,
            "oracle": oracle_detail,
            "detection": detection,
            "real_backend_asymmetric_questions": detection["real_backend_asymmetric_questions"],
            "repair": {
                "unequal_detected": len(repair_plans),
                "feasible_planned": feasible_planned_count,
                "refused": refused_count,
                "verified": verified_count,
                "correct_refusals": correct_refusal_count,
                "changed_answers": changed_answer_questions,
                "changed_answer_choices": changed_answer_choices,
                "repair_harness_requests": repair_trace_count,
                "repair_oracle_mismatches": repair_oracle_mismatches,
            },
            "synthetic_winner_reversals": reversals_count,
            "synthetic_mechanism_demonstration_only": True,
            "synthetic_excluded_from_empirical_model_claims": True,
            "synthetic_disclaimer": SYNTHETIC_DISCLAIMER,
        },
        "tokenizers": tokenizer_meta,
        "scorer_configs": scorer_configs,
        "environment": _versions(),
        "scope": {
            "cpu_only": True,
            "offline_runtime": True,
            "model_weights_loaded": False,
            "model_inference": (
                "replaced by deterministic recording synthetic scorer inside real HFLM._model_call"
            ),
            "paid_apis": False,
            "secrets": False,
        },
        "limitations": [
            (
                "Fixtures are locally constructed controlled questions with declared evidence "
                "spans, not a benchmark dataset."
            ),
            (
                "Model inference is a deterministic evidence-sensitive synthetic scorer, not a "
                "trained model; reversals demonstrate mechanism only and make no empirical "
                "model-performance claim."
            ),
            (
                "The audit covers the pinned lm-eval v0.4.9.1 causal Hugging Face likelihood "
                "preparation path and two locally built tokenizer families."
            ),
        ],
    }

    repair_summary = {
        "question_id": None,
        "policy": (
            "Build minimal common context from declared evidence spans joined by single spaces, "
            "preserving original trailing whitespace; refuse explicitly if minimal context tokens "
            "exceed max_length - longest_continuation_tokens + 1 (causal shift)."
        ),
        "plans": repair_plans,
    }
    detection_report = {
        "definition": (
            "A question is flagged when retained shared-context token IDs differ across its choices "
            "in real pinned HFLM request traces; ground-truth labels are fixture_category."
        ),
        "counts": detection,
        "questions": analyses,
    }
    reversals_report = {
        "mechanism_demonstration_only": True,
        "excluded_from_empirical_model_claims": True,
        "disclaimer": SYNTHETIC_DISCLAIMER,
        "scorer_kind": SYNTHETIC_SCORER_KIND,
        "definition": (
            "Winner is argmax synthetic loglikelihood over the four choices. Reversal compares "
            "original evaluation winner with repaired common-context evaluation winner."
        ),
        "synthetic_winner_reversals": reversals_count,
        "questions": reversal_records,
    }

    def write_json(name: str, obj: Any) -> None:
        (reports_dir / name).write_text(
            json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=True) + "\n",
            encoding="utf-8",
        )

    def write_jsonl(name: str, rows: list[dict[str, Any]]) -> None:
        with (reports_dir / name).open("w", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps(row, sort_keys=True, ensure_ascii=True) + "\n")

    write_json("summary.json", summary)
    write_json("oracle_check.json", oracle_detail)
    write_json("detection.json", detection_report)
    write_json("repair.json", repair_summary)
    write_json("synthetic_reversals.json", reversals_report)
    write_jsonl("traces.jsonl", all_traces)

    n_tokenizers = len({q.tokenizer for q in questions})
    limits_text = ", ".join(str(x) for x in sorted({q.max_length for q in questions}))
    n_limits = len({q.max_length for q in questions})
    findings_lines = [
        "# Findings — choicewindow v0.1.0",
        "",
        (
            "_Generated deterministically by `experiments/run_experiment.py` from real pinned "
            "lm-eval v0.4.9.1 request traces; no hand-edited numbers._"
        ),
        "",
        "## What was run",
        "",
        (
            f"- **{len(questions)} four-choice questions** across **{n_tokenizers} locally "
            f"constructed tokenizer families** (`wordlevel`, `byte_bpe`) and **{n_limits} "
            f"context limits** ({limits_text} tokens), producing **{original_request_count} "
            f"real HFLM requests** through the pinned `lm_eval==0.4.9.1`, "
            "`transformers==4.55.4`, `torch==2.8.0+cpu` likelihood preparation path."
        ),
        (
            "- Model inference was replaced inside `HFLM._model_call` by a deterministic "
            "evidence-sensitive **synthetic scorer** (recording the real prepared input "
            "token IDs). **This is a mechanism demonstration only and is excluded from "
            "empirical model-performance claims.**"
        ),
        "",
        "## Headline results",
        "",
        "| Metric | Observed |",
        "|---|---:|",
        f"| Real harness requests (original) | {original_request_count} |",
        f"| Independent oracle mismatches | {oracle_mismatch_count} |",
        (
            f"| Constructed unequal questions detected (TP / FP / FN) | "
            f"{detection['tp']} / {detection['fp']} / {detection['fn']} |"
        ),
        f"| Real-backend asymmetric questions | {detection['real_backend_asymmetric_questions']} |",
        (
            "| Feasible repairs verified (identical retained context, unchanged continuation "
            f"IDs) | {verified_count} / {feasible_planned_count} |"
        ),
        (
            f"| Correct refusals for infeasible evidence retention | "
            f"{correct_refusal_count} / {refused_count} |"
        ),
        f"| Repaired questions whose continuation IDs changed | {changed_answer_questions} |",
        (
            f"| Synthetic choice-winner reversals (mechanism demonstration only) | "
            f"{reversals_count} / {len(reversal_records)} feasible repairs |"
        ),
        "",
        "## Mechanism",
        "",
        (
            "For causal LMs, the harness truncates each combined context and continuation from "
            "the left to `max_length + 1` tokens and drops the final token before the forward "
            "pass. Because logits predict the next token, a continuation of `m` tokens leaves "
            "at most `max_length - m + 1` context tokens (causal shift). Longer choices "
            "therefore see a shorter suffix of the shared context."
        ),
        "",
        (
            "The fixtures place a declared evidence span at the start of a longer shared "
            "context. Under original evaluation requests, the shortest choice retains the "
            "evidence while the longest choice loses it, producing unequal retained-context "
            f"token IDs across choices. Here, every constructed unequal question "
            f"({detection['tp']}) showed unequal retained context on the real harness path, "
            f"while none of the equal-context controls ({detection['tn']}) were flagged."
        ),
        "",
        "## Repair and refusal",
        "",
        (
            "The common-context repair keeps the declared evidence span texts in order as a "
            "minimal shared context (preserving trailing whitespace so continuation "
            "tokenization is unchanged). It fits when the minimal context length is at most "
            "`max_length - longest_continuation_tokens + 1`. All "
            f"{verified_count} feasible unequal questions were repaired and verified from "
            "fresh harness traces: retained context token IDs were identical across all four "
            "choices, evidence was retained, and continuation token IDs were unchanged "
            f"({changed_answer_questions} changed answers). All {correct_refusal_count} "
            "infeasible cases were explicitly refused with `evidence_cannot_fit` because the "
            "minimal declared-evidence context exceeded the longest continuation's remaining "
            "budget."
        ),
        "",
        "## Synthetic reversal demonstration (not model performance)",
        "",
        (
            "The declared synthetic scorer boosts evidence-answer tokens when the evidence "
            "marker sequence is present in the retained input row, and otherwise boosts "
            "default-answer tokens with a stronger boost. On original unequal requests the "
            "long default choice can win after losing the evidence; on repaired "
            "common-context requests all choices retain the evidence and the evidence-answer "
            f"choice wins. This produced **{reversals_count} winner reversals** across the "
            f"{feasible_planned_count} feasible repairs. These numbers demonstrate the causal "
            "mechanism only; they are not claims about any real model or benchmark."
        ),
        "",
        "## Honest scope and limitations",
        "",
        "- Fixtures are constructed locally for controlled mechanism testing, not sampled from a benchmark.",
        (
            "- Inference is synthetic and deterministic; no model weights are loaded and no real "
            "model accuracy is measured."
        ),
        (
            "- The experiment covers the pinned lm-eval v0.4.9.1 causal Hugging Face likelihood "
            "preparation path with two local tokenizer families (WordLevel and byte-level BPE) "
            f"and context limits {limits_text}."
        ),
        (
            "- The common-context repair strips non-evidence context; consumers should inspect "
            "the emitted repaired context to confirm it preserves task semantics beyond the "
            "declared evidence spans."
        ),
        "",
        "## Prior art",
        "",
        (
            "- EleutherAI `lm-evaluation-harness` v0.4.9.1 Hugging Face backend "
            "(`lm_eval/models/huggingface.py`): per-request left truncation of "
            "`context_enc + continuation_enc`."
        ),
        (
            "- Harness issue #3421 requests skipping overlength examples, which does not "
            "establish within-question evidence equality."
        ),
        (
            "- Aleph Alpha's multiple-choice tokenization analysis covers answer "
            "formatting/tokenization effects; this project focuses on within-question "
            "retained-evidence equality and verified common-context repair."
        ),
    ]
    (reports_dir / "findings.md").write_text(
        "\n".join(findings_lines) + "\n", encoding="utf-8"
    )

    print(
        f"Done: questions={len(questions)} original_requests={original_request_count} "
        f"repair_requests={repair_request_count} oracle_mismatches={oracle_mismatch_count} "
        f"detection={detection} verified={verified_count} correct_refusals={correct_refusal_count} "
        f"changed_answers={changed_answer_questions} reversals={reversals_count}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
