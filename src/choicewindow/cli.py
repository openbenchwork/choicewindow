"""Command-line interface for choicewindow."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from choicewindow.audit import analyze_question, detection_counts, trace_evidence_fields
from choicewindow.fixtures import Question, load_questions
from choicewindow.harness import (
    SYNTHETIC_DISCLAIMER,
    HarnessRunner,
    build_synthetic_config,
)
from choicewindow.oracle import oracle_layout
from choicewindow.repair import plan_repair, repaired_question, verify_repair_traces
from choicewindow.tokenizers import build_tokenizer


def _trace_to_dict(
    phase: str,
    question: Question,
    choice_index: int,
    trace,
    layout,
    tokenizer,
) -> dict[str, Any]:
    oracle_ok = bool(
        trace.retained_context_ids is not None
        and trace.retained_context_ids == layout.retained_context_ids
        and trace.input_token_ids == layout.input_ids
        and trace.context_token_ids == layout.context_ids
        and trace.continuation_token_ids == layout.continuation_ids
    )
    return {
        "phase": phase,
        "question_id": question.id,
        "choice_index": choice_index,
        "choice_label": question.labels_or_default()[choice_index],
        "context": trace.context,
        "continuation": trace.continuation,
        "continuation_token_ids": trace.continuation_token_ids,
        "retained_context_ids": trace.retained_context_ids,
        "input_token_ids": trace.input_token_ids,
        "oracle_retained_context_ids": layout.retained_context_ids,
        "oracle_input_token_ids": layout.input_ids,
        "oracle_match": oracle_ok,
        "loglikelihood": round(float(trace.loglikelihood), 6),
        **trace_evidence_fields(tokenizer, question, trace),
    }


def audit_questions(questions: list[Question]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Audit grouped questions, returning (report, traces)."""
    by_cell: dict[tuple[str, int], list[Question]] = defaultdict(list)
    for q in questions:
        by_cell[(q.tokenizer, q.max_length)].append(q)
    traces_out: list[dict[str, Any]] = []
    analyses: list[dict[str, Any]] = []
    report_questions: list[dict[str, Any]] = []
    request_count = 0
    repair_request_count = 0
    for (tok_name, max_length) in sorted(by_cell):
        tok = build_tokenizer(tok_name)
        cell_qs = by_cell[(tok_name, max_length)]
        first = cell_qs[0]
        scorer_cfg = build_synthetic_config(tok, first.context, first.continuations)
        runner = HarnessRunner(tok_name, max_length, scorer_cfg)
        for question in cell_qs:
            original_traces = []
            for idx, continuation in enumerate(question.continuations):
                tr = runner.score_request(question.context, continuation)
                request_count += 1
                layout = oracle_layout(tok, question.context, continuation, max_length)
                original_traces.append(tr)
                traces_out.append(
                    _trace_to_dict("original", question, idx, tr, layout, tok)
                )
            analysis = analyze_question(tok, question, original_traces)
            analyses.append(analysis)
            entry: dict[str, Any] = {
                "question_id": question.id,
                "tokenizer": tok_name,
                "max_length": max_length,
                "unequal_context_detected": analysis["unequal_context_detected"],
                "retained_context_lengths": analysis["retained_context_lengths"],
                "choices": analysis["choices"],
                "repair": None,
            }
            if analysis["unequal_context_detected"]:
                plan = plan_repair(question, tok)
                repair_entry: dict[str, Any] = {
                    "feasible": plan.feasible,
                    "refusal_reason": plan.refusal_reason,
                    "minimal_context_tokens": plan.minimal_context_tokens,
                    "allowed_context_tokens": plan.allowed_context_tokens,
                    "repaired_context": plan.repaired_context,
                    "repaired_evidence_spans": plan.repaired_evidence_spans,
                }
                if plan.feasible:
                    repaired = repaired_question(question, plan)
                    repaired_traces = []
                    for idx, continuation in enumerate(repaired.continuations):
                        tr = runner.score_request(repaired.context, continuation)
                        repair_request_count += 1
                        layout = oracle_layout(
                            tok, repaired.context, continuation, max_length
                        )
                        repaired_traces.append(tr)
                        traces_out.append(
                            _trace_to_dict("repaired", repaired, idx, tr, layout, tok)
                        )
                    repair_entry["verification"] = verify_repair_traces(
                        question, repaired, original_traces, repaired_traces, tok
                    )
                    repair_entry["verified"] = repair_entry["verification"]["verified"]
                else:
                    repair_entry["verified"] = False
                entry["repair"] = repair_entry
            report_questions.append(entry)
    report = {
        "tool": "choicewindow",
        "version": "0.1.0",
        "n_questions": len(questions),
        "original_requests": request_count,
        "repair_requests": repair_request_count,
        "detection_counts": detection_counts(analyses),
        "synthetic_note": SYNTHETIC_DISCLAIMER,
        "synthetic_disclaimer": SYNTHETIC_DISCLAIMER,
        "questions": report_questions,
    }
    return report, traces_out


def _cmd_audit(args: argparse.Namespace) -> int:
    questions = load_questions(args.input)
    report, traces = audit_questions(questions)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    with (out_dir / "traces.jsonl").open("w", encoding="utf-8") as fh:
        for row in traces:
            fh.write(json.dumps(row, sort_keys=True, ensure_ascii=True) + "\n")
    counts = report["detection_counts"]
    print(
        f"audited {report['n_questions']} questions: "
        f"unequal={counts['tp'] + counts['fp']} equal={counts['tn']} "
        f"original_requests={report['original_requests']} "
        f"repair_requests={report['repair_requests']} out={out_dir}"
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="choicewindow",
        description=(
            "Audit grouped multiple-choice context/continuation JSONL for "
            "within-question evidence truncation and verify common-context repairs."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)
    audit_p = sub.add_parser("audit", help="audit a grouped context/continuation JSONL file")
    audit_p.add_argument("--input", required=True, help="grouped JSONL fixture path")
    audit_p.add_argument(
        "--output-dir",
        default=".runtime/audit",
        help="directory for report.json and traces.jsonl (default: .runtime/audit)",
    )
    audit_p.set_defaults(func=_cmd_audit)
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
