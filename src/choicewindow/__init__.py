"""choicewindow: within-question evidence-equality auditing for likelihood-based MC evaluation."""
from __future__ import annotations

from choicewindow.audit import analyze_question, detection_counts, evidence_coverage
from choicewindow.fixtures import FixtureError, Question, load_questions
from choicewindow.harness import (
    SYNTHETIC_DISCLAIMER,
    HarnessRunner,
    RecordingHFLM,
    RequestTrace,
    SyntheticEvidenceScorer,
    build_synthetic_config,
)
from choicewindow.oracle import (
    OracleLayout,
    allowed_context_tokens,
    oracle_encode_pair,
    oracle_layout,
    retained_context_ids,
)
from choicewindow.repair import RepairPlan, plan_repair, repaired_question, verify_repair_traces
from choicewindow.tokenizers import build_tokenizer

__version__ = "0.1.0"

__all__ = [
    "FixtureError",
    "HarnessRunner",
    "OracleLayout",
    "Question",
    "RecordingHFLM",
    "RepairPlan",
    "RequestTrace",
    "SYNTHETIC_DISCLAIMER",
    "SyntheticEvidenceScorer",
    "__version__",
    "allowed_context_tokens",
    "analyze_question",
    "build_synthetic_config",
    "build_tokenizer",
    "detection_counts",
    "evidence_coverage",
    "load_questions",
    "oracle_encode_pair",
    "oracle_layout",
    "plan_repair",
    "repaired_question",
    "retained_context_ids",
    "verify_repair_traces",
]
