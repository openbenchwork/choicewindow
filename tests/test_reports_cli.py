from __future__ import annotations

import json
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pytest


def test_checked_in_reports_are_internally_consistent(reports_dir: Path) -> None:
    summary = json.loads((reports_dir / "summary.json").read_text(encoding="utf-8"))
    detection = json.loads((reports_dir / "detection.json").read_text(encoding="utf-8"))
    repair = json.loads((reports_dir / "repair.json").read_text(encoding="utf-8"))
    reversals = json.loads((reports_dir / "synthetic_reversals.json").read_text(encoding="utf-8"))
    trace_rows = [
        json.loads(line)
        for line in (reports_dir / "traces.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(trace_rows) > 0
    phases = Counter(t["phase"] for t in trace_rows)
    assert phases == {"original": 480, "repaired": 160}
    orig_by_q = defaultdict(list)
    for row in trace_rows:
        if row["phase"] == "original":
            orig_by_q[row["question_id"]].append(row)
    assert len(orig_by_q) == 120
    assert all(len(rows) == 4 for rows in orig_by_q.values())
    assert all(row["oracle_match"] for row in trace_rows)
    assert summary["evaluation"]["harness_requests"] == 480
    assert summary["evaluation"]["oracle_mismatches"] == 0
    assert summary["evaluation"]["synthetic_mechanism_demonstration_only"] is True
    assert detection["counts"]["tp"] == 60
    assert detection["counts"]["fp"] == 0
    assert detection["counts"]["fn"] == 0
    assert len(repair["plans"]) == 60
    assert sum(1 for p in repair["plans"] if p["plan_feasible"]) == 40
    assert sum(1 for p in repair["plans"] if not p["plan_feasible"]) == 20
    assert reversals["mechanism_demonstration_only"] is True
    assert reversals["excluded_from_empirical_model_claims"] is True
    assert "mechanism demonstration" in reversals["disclaimer"].lower()
    assert all(q["claim_scope"] == "mechanism_demonstration_only" for q in reversals["questions"])
    assert reversals["synthetic_winner_reversals"] >= 12
    findings = (reports_dir / "findings.md").read_text(encoding="utf-8")
    assert "mechanism demonstration" in findings.lower()
    assert "Prior art" in findings


def test_checked_in_reports_environment_versions(reports_dir: Path) -> None:
    summary = json.loads((reports_dir / "summary.json").read_text(encoding="utf-8"))
    env = summary["environment"]
    assert env["lm-eval"] == "0.4.9.1"
    assert env["transformers"] == "4.55.4"
    assert env["torch"] == "2.8.0+cpu"
    assert summary["scope"]["cpu_only"] is True
    assert summary["scope"]["offline_runtime"] is True
    assert summary["scope"]["model_weights_loaded"] is False


@pytest.mark.live
def test_cli_audit_smoke(root: Path, tmp_path: Path) -> None:
    out_dir = tmp_path / "audit"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "choicewindow.cli",
            "audit",
            "--input",
            str(root / "examples" / "sample_questions.jsonl"),
            "--output-dir",
            str(out_dir),
        ],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    report = json.loads((out_dir / "report.json").read_text(encoding="utf-8"))
    assert report["n_questions"] == 2
    assert report["original_requests"] == 8
    assert report["repair_requests"] == 4
    assert report["detection_counts"]["tp"] == 1
    assert report["detection_counts"]["fp"] == 0
    traces = [
        json.loads(line)
        for line in (out_dir / "traces.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert len(traces) == 12
    assert sum(1 for t in traces if t["phase"] == "repaired") == 4


@pytest.mark.live
def test_live_audit_is_deterministic(root: Path) -> None:
    from choicewindow.cli import audit_questions
    from choicewindow.fixtures import load_questions

    questions = load_questions(root / "examples" / "sample_questions.jsonl")
    report1, traces1 = audit_questions(questions)
    report2, traces2 = audit_questions(questions)
    assert report1 == report2
    assert traces1 == traces2
