"""Unequal-context detection and declared-evidence diagnostics."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from transformers import PreTrainedTokenizerBase

from choicewindow.fixtures import Question
from choicewindow.harness import RequestTrace
from choicewindow.oracle import context_token_offsets


@dataclass(frozen=True)
class EvidenceCoverage:
    span_index: int
    start: int
    end: int
    text: str
    token_indices: list[int]
    retained: bool


def evidence_token_indices(
    tokenizer: PreTrainedTokenizerBase,
    context: str,
    spans: list[tuple[int, int]],
) -> list[list[int]]:
    """Map each evidence char span to context-token indices via offset mapping."""
    _, offsets = context_token_offsets(tokenizer, context)
    result: list[list[int]] = []
    for start, end in spans:
        indices = [
            i
            for i, (tok_start, tok_end) in enumerate(offsets)
            if tok_end > start and tok_start < end
        ]
        result.append(indices)
    return result


def evidence_coverage(
    tokenizer: PreTrainedTokenizerBase,
    question: Question,
    traces: list[RequestTrace],
) -> list[EvidenceCoverage]:
    """Compute retained/lost evidence spans for one choice trace.

    Returns one entry per span; for convenience callers may call this per trace
    and read ``retained``. ``traces`` is expected to contain one trace.
    """
    if len(traces) != 1:
        raise ValueError("evidence_coverage expects exactly one trace")
    trace = traces[0]
    spans = [(s.start, s.end) for s in question.evidence_spans]
    span_tokens = evidence_token_indices(tokenizer, question.context, spans)
    retained = trace.retained_context_ids
    if retained is None:
        retained_start = len(trace.context_token_ids)
    else:
        retained_start = len(trace.context_token_ids) - len(retained)
    coverages: list[EvidenceCoverage] = []
    for idx, span in enumerate(question.evidence_spans):
        tokens = span_tokens[idx]
        is_retained = bool(tokens) and all(t >= retained_start for t in tokens)
        coverages.append(
            EvidenceCoverage(
                span_index=idx,
                start=span.start,
                end=span.end,
                text=question.context[span.start : span.end],
                token_indices=tokens,
                retained=is_retained,
            )
        )
    return coverages


def trace_evidence_fields(
    tokenizer: PreTrainedTokenizerBase,
    question: Question,
    trace: RequestTrace,
) -> dict[str, Any]:
    cov = evidence_coverage(tokenizer, question, [trace])
    return {
        "evidence_lost_spans": [c.span_index for c in cov if not c.retained],
        "evidence_retained_spans": [c.span_index for c in cov if c.retained],
        "evidence_token_indices": [c.token_indices for c in cov],
    }


def retained_contexts_equal(traces: list[RequestTrace]) -> bool:
    if not traces or any(t.retained_context_ids is None for t in traces):
        return False
    first = traces[0].retained_context_ids
    return all(t.retained_context_ids == first for t in traces[1:])


def analyze_question(
    tokenizer: PreTrainedTokenizerBase,
    question: Question,
    traces: list[RequestTrace],
) -> dict[str, Any]:
    """Detect within-question retained-context inequality and evidence loss."""
    per_choice = []
    for label, trace in zip(question.labels_or_default(), traces):
        per_choice.append(
            {
                "label": label,
                "continuation": trace.continuation,
                "retained_context_length": (
                    len(trace.retained_context_ids)
                    if trace.retained_context_ids is not None
                    else None
                ),
                "continuation_tokens": len(trace.continuation_token_ids),
                "loglikelihood": round(float(trace.loglikelihood), 3),
                **trace_evidence_fields(tokenizer, question, trace),
            }
        )
    equal = retained_contexts_equal(traces)
    detected = not equal
    return {
        "question_id": question.id,
        "tokenizer": question.tokenizer,
        "max_length": question.max_length,
        "fixture_category": question.fixture_category,
        "unequal_context_detected": detected,
        "retained_context_equal": equal,
        "retained_context_lengths": [
            len(t.retained_context_ids) if t.retained_context_ids is not None else None
            for t in traces
        ],
        "choices": per_choice,
    }


def detection_counts(analyses: list[dict[str, Any]]) -> dict[str, int]:
    """Compare detection flags with constructed fixture categories."""
    tp = fp = fn = tn = 0
    for item in analyses:
        category = item.get("fixture_category")
        if category == "equal_control":
            if item["unequal_context_detected"]:
                fp += 1
            else:
                tn += 1
        elif category in ("unequal_feasible", "unequal_infeasible"):
            if item["unequal_context_detected"]:
                tp += 1
            else:
                fn += 1
        else:
            raise ValueError(f"unknown fixture_category {category!r} for {item.get('question_id')}")
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "real_backend_asymmetric_questions": sum(
            1 for item in analyses if item["unequal_context_detected"]
        ),
    }
