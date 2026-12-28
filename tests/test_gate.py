from __future__ import annotations

import copy
import importlib.util
import json
import shutil
from pathlib import Path


def _load_check_gate(root: Path):
    path = root / "experiments" / "check_gate.py"
    spec = importlib.util.spec_from_file_location("check_gate_module", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_checked_in_gate_has_required_schema_and_passes(reports_dir: Path) -> None:
    gate = json.loads((reports_dir / "gate.json").read_text(encoding="utf-8"))
    assert gate["gate_passed"] is True
    assert gate["all_success_passed"] is True
    assert gate["kill_triggered"] is False
    assert [c["id"] for c in gate["criteria"]] == ["S1", "S2", "S3", "S4", "S5"]
    for c in gate["criteria"]:
        assert {"id", "description", "threshold", "observed", "passed"} <= set(c)
        assert c["passed"] is True
        assert isinstance(c["description"], str) and c["description"]
    assert [k["id"] for k in gate["kill_criteria"]] == ["K1", "K2", "K3", "K4"]
    for k in gate["kill_criteria"]:
        assert {"id", "description", "observed", "triggered"} <= set(k)
        assert k["triggered"] is False
    # Flat evidence keys match the proposal's gate.json field names.
    assert gate["harness_requests"] == 480
    assert gate["oracle_mismatches"] == 0
    assert gate["detection"]["tp"] == 60
    assert gate["detection"]["fp"] == 0
    assert gate["detection"]["fn"] == 0
    assert gate["repair"]["verified"] == 40
    assert gate["repair"]["correct_refusals"] == 20
    assert gate["repair"]["changed_answers"] == 0
    assert gate["synthetic_winner_reversals"] >= 12
    assert "mechanism demonstration" in gate["synthetic_note"].lower()


def test_gate_freshness_matches_recomputation(root: Path, reports_dir: Path) -> None:
    module = _load_check_gate(root)
    metrics = module.compute_metrics(reports_dir)
    gate = module.build_gate(metrics)
    checked_in = json.loads((reports_dir / "gate.json").read_text(encoding="utf-8"))
    assert gate == checked_in


def test_gate_recomputes_from_traces_not_summary(root: Path, reports_dir: Path, tmp_path: Path) -> None:
    module = _load_check_gate(root)
    baseline = module.compute_metrics(reports_dir)
    # Missing oracle mismatch in a trace must flip oracle_mismatches and trigger K2.
    altered = tmp_path / "reports_oracle"
    altered.mkdir()
    for name in ("traces.jsonl", "repair.json", "synthetic_reversals.json"):
        shutil.copy(reports_dir / name, altered / name)
    lines = (altered / "traces.jsonl").read_text(encoding="utf-8").splitlines()
    records = [json.loads(line) for line in lines]
    for rec in records:
        if rec["phase"] == "original":
            rec["oracle_retained_context_ids"] = [999999]
            break
    with (altered / "traces.jsonl").open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, sort_keys=True) + "\n")
    metrics = module.compute_metrics(altered)
    assert metrics["oracle_mismatches"] == baseline["oracle_mismatches"] + 1
    gate = module.build_gate(metrics)
    assert gate["criteria"][1]["passed"] is False
    assert {k["id"]: k["triggered"] for k in gate["kill_criteria"]}["K2"] is True
    assert gate["gate_passed"] is False


def test_gate_honours_all_kill_criteria(root: Path, reports_dir: Path) -> None:
    module = _load_check_gate(root)
    metrics = module.compute_metrics(reports_dir)
    gate = module.build_gate(metrics)
    # Sanity: baseline passes.
    assert gate["gate_passed"] is True

    # K1: no asymmetric questions.
    m = copy.deepcopy(metrics)
    m["real_backend_asymmetric_questions"] = 0
    g = module.build_gate(m)
    assert {k["id"]: k["triggered"] for k in g["kill_criteria"]}["K1"] is True
    assert g["gate_passed"] is False

    # K2: any oracle mismatch.
    m = copy.deepcopy(metrics)
    m["oracle_mismatches"] = 1
    g = module.build_gate(m)
    assert {k["id"]: k["triggered"] for k in g["kill_criteria"]}["K2"] is True
    assert g["gate_passed"] is False

    # K3: changed answer on repair.
    m = copy.deepcopy(metrics)
    m["repair"]["changed_answers"] = 1
    g = module.build_gate(m)
    assert {k["id"]: k["triggered"] for k in g["kill_criteria"]}["K3"] is True
    assert g["gate_passed"] is False

    # K4: failure of any success threshold.
    m = copy.deepcopy(metrics)
    m["synthetic_winner_reversals"] = 11
    g = module.build_gate(m)
    kills = {k["id"]: k["triggered"] for k in g["kill_criteria"]}
    assert kills["K4"] is True
    assert g["gate_passed"] is False
    assert g["criteria"][4]["passed"] is False

    # S1 exact equality threshold.
    m = copy.deepcopy(metrics)
    m["harness_requests"] = 479
    g = module.build_gate(m)
    assert g["criteria"][0]["passed"] is False
    assert g["kill_triggered"] is True
    assert g["gate_passed"] is False
