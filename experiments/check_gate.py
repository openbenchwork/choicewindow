#!/usr/bin/env python3
"""Evaluate the pre-registered choicewindow gate from checked-in evidence.

Reads reports/traces.jsonl, reports/repair.json, reports/synthetic_reversals.json
and writes reports/gate.json. All observed values are recomputed from real-run
evidence; no expected outcome is hardcoded as an observed value.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _load_traces(path: Path) -> list[dict[str, Any]]:
    traces: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: invalid JSON: {exc}") from exc
            traces.append(rec)
    return traces


def trace_oracle_match(trace: dict[str, Any]) -> bool:
    retained = trace.get("retained_context_ids")
    return bool(
        retained is not None
        and retained == trace.get("oracle_retained_context_ids")
        and trace.get("input_token_ids") == trace.get("oracle_input_token_ids")
        and trace.get("context_token_ids") == trace.get("oracle_context_token_ids")
        and trace.get("continuation_token_ids") == trace.get("oracle_continuation_token_ids")
    )


def compute_metrics(reports_dir: Path) -> dict[str, Any]:
    traces_path = reports_dir / "traces.jsonl"
    repair_path = reports_dir / "repair.json"
    reversals_path = reports_dir / "synthetic_reversals.json"
    traces = _load_traces(traces_path)
    repair_report = _load_json(repair_path)
    reversals_report = _load_json(reversals_path)

    original = [t for t in traces if t.get("phase") == "original"]
    repaired = [t for t in traces if t.get("phase") == "repaired"]

    original_requests = len(original)
    repair_requests = len(repaired)
    oracle_mismatches = sum(1 for t in original if not trace_oracle_match(t))
    repair_oracle_mismatches = sum(1 for t in repaired if not trace_oracle_match(t))

    orig_by_q: dict[str, list[dict[str, Any]]] = defaultdict(list)
    rep_by_q: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for t in original:
        orig_by_q[t["question_id"]].append(t)
    for t in repaired:
        rep_by_q[t["question_id"]].append(t)

    # Recompute detection directly from retained-context token IDs in traces.
    tp = fp = fn = tn = 0
    asymmetric_questions = 0
    for qid, rows in orig_by_q.items():
        rows_sorted = sorted(rows, key=lambda r: r.get("choice_index", 0))
        retained_lists = [r.get("retained_context_ids") for r in rows_sorted]
        detected = bool(
            retained_lists
            and any(x is None for x in retained_lists)
            or (
                retained_lists
                and any(x != retained_lists[0] for x in retained_lists[1:])
            )
        )
        if detected:
            asymmetric_questions += 1
        category = rows_sorted[0].get("fixture_category")
        if category == "equal_control":
            if detected:
                fp += 1
            else:
                tn += 1
        elif category in ("unequal_feasible", "unequal_infeasible"):
            if detected:
                tp += 1
            else:
                fn += 1
        else:
            raise ValueError(f"unknown fixture_category {category!r} for question {qid}")

    # Recompute repair verification from original/repaired traces + plans.
    plans = repair_report.get("plans", [])
    feasible_planned = 0
    refused = 0
    verified = 0
    correct_refusals = 0
    changed_answer_questions = 0
    changed_answer_choices = 0
    repair_verification = {
        "missing_repaired_traces": 0,
        "nonidentical_retained_context": 0,
        "not_full_repaired_context": 0,
        "evidence_not_retained": 0,
        "continuation_changed": 0,
        "repair_oracle_mismatch": 0,
    }
    for plan in plans:
        qid = plan["question_id"]
        if plan.get("plan_feasible"):
            feasible_planned += 1
            org_rows = orig_by_q.get(qid, [])
            rep_rows = rep_by_q.get(qid, [])
            if not rep_rows or len(rep_rows) != len(org_rows):
                repair_verification["missing_repaired_traces"] += 1
                continue
            rep_sorted = sorted(rep_rows, key=lambda r: r.get("choice_index", 0))
            org_sorted = sorted(org_rows, key=lambda r: r.get("choice_index", 0))
            retained_lists = [r.get("retained_context_ids") for r in rep_sorted]
            identical = bool(
                retained_lists
                and all(x is not None for x in retained_lists)
                and all(x == retained_lists[0] for x in retained_lists[1:])
            )
            if not identical:
                repair_verification["nonidentical_retained_context"] += 1
            full_context = all(
                r.get("retained_context_ids") is not None
                and r.get("retained_context_ids") == r.get("context_token_ids")
                for r in rep_sorted
            )
            if not full_context:
                repair_verification["not_full_repaired_context"] += 1
            n_spans = int(plan.get("n_evidence_spans", 0))
            evidence_ok = bool(n_spans > 0) and all(
                not r.get("evidence_lost_spans")
                and len(r.get("evidence_retained_spans", [])) == n_spans
                for r in rep_sorted
            )
            if not evidence_ok:
                repair_verification["evidence_not_retained"] += 1
            org_by_idx = {r.get("choice_index"): r for r in org_sorted}
            changed_choices = []
            for r in rep_sorted:
                idx = r.get("choice_index")
                orig_r = org_by_idx.get(idx)
                if orig_r is None or orig_r.get("continuation_token_ids") != r.get(
                    "continuation_token_ids"
                ):
                    changed_choices.append(idx)
            if changed_choices:
                repair_verification["continuation_changed"] += 1
                changed_answer_questions += 1
                changed_answer_choices += len(changed_choices)
            oracle_ok = all(trace_oracle_match(r) for r in rep_sorted)
            if not oracle_ok:
                repair_verification["repair_oracle_mismatch"] += 1
            if (
                identical
                and full_context
                and evidence_ok
                and not changed_choices
                and oracle_ok
            ):
                verified += 1
        else:
            refused += 1
            reason = plan.get("refusal_reason") or ""
            minimal = int(plan.get("minimal_context_tokens", 0))
            allowed = int(plan.get("allowed_context_tokens", 0))
            if reason.startswith("evidence_cannot_fit") and minimal > allowed:
                correct_refusals += 1

    # Recompute synthetic winner reversals from stored per-choice loglikelihoods.
    synthetic_reversals = 0
    reversed_questions: list[str] = []
    for qid in sorted(rep_by_q):
        org_rows = sorted(orig_by_q.get(qid, []), key=lambda r: r.get("choice_index", 0))
        rep_rows = sorted(rep_by_q[qid], key=lambda r: r.get("choice_index", 0))
        if not org_rows or len(org_rows) != len(rep_rows):
            continue

        def winner(rows: list[dict[str, Any]]) -> str:
            best = max(float(r["loglikelihood"]) for r in rows)
            for r in rows:
                if float(r["loglikelihood"]) == best:
                    return str(r["choice_label"])
            raise AssertionError("unreachable")

        if winner(org_rows) != winner(rep_rows):
            synthetic_reversals += 1
            reversed_questions.append(qid)

    labelled = bool(
        reversals_report.get("mechanism_demonstration_only") is True
        and reversals_report.get("excluded_from_empirical_model_claims") is True
        and "mechanism demonstration" in str(reversals_report.get("disclaimer", "")).lower()
        and all(
            q.get("claim_scope") == "mechanism_demonstration_only"
            for q in reversals_report.get("questions", [])
        )
    )

    return {
        "harness_requests": original_requests,
        "repair_harness_requests": repair_requests,
        "oracle_mismatches": oracle_mismatches,
        "repair_oracle_mismatches": repair_oracle_mismatches,
        "n_questions": len(orig_by_q),
        "detection": {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
            "real_backend_asymmetric_questions": asymmetric_questions,
        },
        "real_backend_asymmetric_questions": asymmetric_questions,
        "repair": {
            "feasible_planned": feasible_planned,
            "refused": refused,
            "verified": verified,
            "correct_refusals": correct_refusals,
            "changed_answers": changed_answer_questions,
            "changed_answer_choices": changed_answer_choices,
            "verification_failures": repair_verification,
        },
        "synthetic_winner_reversals": synthetic_reversals,
        "synthetic_reversed_question_ids": reversed_questions,
        "synthetic_mechanism_demonstration_labelled": labelled,
        "synthetic_disclaimer": str(reversals_report.get("disclaimer", "")),
        "tokenizer_families": sorted({t.get("tokenizer") for t in original}),
        "context_limits": sorted({int(t.get("max_length")) for t in original}),
    }


def build_gate(m: dict[str, Any]) -> dict[str, Any]:
    harness_requests = int(m["harness_requests"])
    oracle_mismatches = int(m["oracle_mismatches"])
    detection = m["detection"]
    repair = m["repair"]
    reversals = int(m["synthetic_winner_reversals"])
    asymmetric = int(m["real_backend_asymmetric_questions"])
    labelled = bool(m["synthetic_mechanism_demonstration_labelled"])

    s1_pass = harness_requests == 480
    s2_pass = oracle_mismatches == 0
    s3_pass = (
        int(detection["tp"]) == 60
        and int(detection["fp"]) == 0
        and int(detection["fn"]) == 0
    )
    s4_pass = (
        int(repair["verified"]) == 40
        and int(repair["correct_refusals"]) == 20
        and int(repair["changed_answers"]) == 0
    )
    s5_pass = reversals >= 12 and labelled

    criteria = [
        {
            "id": "S1",
            "description": (
                "Exercise 120 four-choice questions across two tokenizer families and three "
                "context limits, giving 480 real harness requests."
            ),
            "threshold": {"harness_requests": 480},
            "observed": {
                "harness_requests": harness_requests,
                "n_questions": int(m["n_questions"]),
                "tokenizer_families": m["tokenizer_families"],
                "context_limits": m["context_limits"],
            },
            "passed": s1_pass,
        },
        {
            "id": "S2",
            "description": "Match independently computed retained-context token IDs for all 480 requests.",
            "threshold": {"oracle_mismatches": 0},
            "observed": {
                "oracle_mismatches": oracle_mismatches,
                "repair_oracle_mismatches": int(m["repair_oracle_mismatches"]),
            },
            "passed": s2_pass,
        },
        {
            "id": "S3",
            "description": (
                "Detect all 60 constructed unequal-context questions and flag none of the 60 "
                "equal-context controls."
            ),
            "threshold": {"tp": 60, "fp": 0, "fn": 0},
            "observed": {
                "tp": int(detection["tp"]),
                "fp": int(detection["fp"]),
                "fn": int(detection["fn"]),
                "tn": int(detection["tn"]),
                "real_backend_asymmetric_questions": asymmetric,
            },
            "passed": s3_pass,
        },
        {
            "id": "S4",
            "description": (
                "Repair 40 feasible unequal-context questions with identical retained context "
                "across choices and unchanged continuation IDs. Refuse all 20 infeasible "
                "evidence-retention cases."
            ),
            "threshold": {
                "repair.verified": 40,
                "repair.correct_refusals": 20,
                "repair.changed_answers": 0,
            },
            "observed": {
                "repair.verified": int(repair["verified"]),
                "repair.correct_refusals": int(repair["correct_refusals"]),
                "repair.changed_answers": int(repair["changed_answers"]),
                "repair.feasible_planned": int(repair["feasible_planned"]),
                "repair.refused": int(repair["refused"]),
                "repair.changed_answer_choices": int(repair["changed_answer_choices"]),
                "repair.verification_failures": repair["verification_failures"],
            },
            "passed": s4_pass,
        },
        {
            "id": "S5",
            "description": (
                "Demonstrate at least 12 choice-winner reversals using a declared deterministic "
                "evidence-sensitive synthetic scorer (mechanism demonstration only; excluded "
                "from empirical model-performance claims)."
            ),
            "threshold": {
                "synthetic_winner_reversals_min": 12,
                "labelled_mechanism_demonstration": True,
            },
            "observed": {
                "synthetic_winner_reversals": reversals,
                "labelled_mechanism_demonstration": labelled,
                "synthetic_disclaimer": m["synthetic_disclaimer"],
            },
            "passed": s5_pass,
        },
    ]

    all_success_passed = all(c["passed"] for c in criteria)
    kill_criteria = [
        {
            "id": "K1",
            "description": "real_backend_asymmetric_questions == 0",
            "observed": {"real_backend_asymmetric_questions": asymmetric},
            "triggered": asymmetric == 0,
        },
        {
            "id": "K2",
            "description": "any oracle_mismatches > 0",
            "observed": {"oracle_mismatches": oracle_mismatches},
            "triggered": oracle_mismatches > 0,
        },
        {
            "id": "K3",
            "description": "any repair.changed_answers > 0",
            "observed": {"repair.changed_answers": int(repair["changed_answers"])},
            "triggered": int(repair["changed_answers"]) > 0,
        },
        {
            "id": "K4",
            "description": "failure to meet any success threshold (S1-S5)",
            "observed": {
                "failed_criteria": [c["id"] for c in criteria if not c["passed"]]
            },
            "triggered": not all_success_passed,
        },
    ]
    kill_triggered = any(k["triggered"] for k in kill_criteria)
    gate_passed = all_success_passed and not kill_triggered
    return {
        "project": "choicewindow",
        "gate_version": 1,
        "criteria": criteria,
        "kill_criteria": kill_criteria,
        "all_success_passed": all_success_passed,
        "kill_triggered": kill_triggered,
        "gate_passed": gate_passed,
        "harness_requests": harness_requests,
        "oracle_mismatches": oracle_mismatches,
        "detection": {
            "tp": int(detection["tp"]),
            "fp": int(detection["fp"]),
            "fn": int(detection["fn"]),
            "tn": int(detection["tn"]),
            "real_backend_asymmetric_questions": asymmetric,
        },
        "repair": {
            "verified": int(repair["verified"]),
            "correct_refusals": int(repair["correct_refusals"]),
            "changed_answers": int(repair["changed_answers"]),
            "feasible_planned": int(repair["feasible_planned"]),
            "refused": int(repair["refused"]),
        },
        "real_backend_asymmetric_questions": asymmetric,
        "synthetic_winner_reversals": reversals,
        "synthetic_note": (
            "Synthetic winner reversals are mechanism demonstrations only and are excluded "
            "from empirical model-performance claims."
        ),
        "evidence_sources": {
            "traces": "reports/traces.jsonl",
            "repair_plans": "reports/repair.json",
            "synthetic_reversals": "reports/synthetic_reversals.json",
            "summary": "reports/summary.json",
            "detection": "reports/detection.json",
            "oracle_check": "reports/oracle_check.json",
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reports", default=str(ROOT / "reports"))
    ap.add_argument("--out", default=str(ROOT / "reports" / "gate.json"))
    args = ap.parse_args()
    reports_dir = Path(args.reports)
    metrics = compute_metrics(reports_dir)
    gate = build_gate(metrics)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(gate, indent=2, sort_keys=True, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    print(
        f"gate_passed={gate['gate_passed']} all_success_passed={gate['all_success_passed']} "
        f"kill_triggered={gate['kill_triggered']} harness_requests={gate['harness_requests']} "
        f"oracle_mismatches={gate['oracle_mismatches']} "
        f"detection_tp={gate['detection']['tp']} detection_fp={gate['detection']['fp']} "
        f"oracle_repair_verified={gate['repair']['verified']} "
        f"correct_refusals={gate['repair']['correct_refusals']} "
        f"changed_answers={gate['repair']['changed_answers']} "
        f"reversals={gate['synthetic_winner_reversals']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
