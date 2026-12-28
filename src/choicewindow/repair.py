"""Common-context repair planning with explicit evidence-fit refusal."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from transformers import PreTrainedTokenizerBase

from choicewindow.audit import evidence_coverage, retained_contexts_equal
from choicewindow.fixtures import Question
from choicewindow.harness import RequestTrace
from choicewindow.oracle import allowed_context_tokens, oracle_encode_pair, oracle_layout


@dataclass(frozen=True)
class RepairPlan:
    question_id: str
    feasible: bool
    original_context: str
    repaired_context: str | None
    repaired_evidence_spans: list[dict[str, Any]]
    minimal_context_tokens: int
    allowed_context_tokens: int
    max_continuation_tokens: int
    refusal_reason: str | None
    details: dict[str, Any]


def plan_repair(question: Question, tokenizer: PreTrainedTokenizerBase) -> RepairPlan:
    """Plan a minimal common-context repair retaining all declared evidence spans.

    The candidate common context is the declared evidence span texts joined by
    single spaces, preserving the original trailing whitespace so the harness's
    trailing-whitespace shift leaves continuation tokenization unchanged. If the
    candidate does not fit the token budget left by the longest continuation
    (respecting the causal shift), the repair is refused explicitly.
    """
    span_texts = [question.context[s.start : s.end] for s in question.evidence_spans]
    trailing = question.context[len(question.context.rstrip()) :]
    candidate = " ".join(span_texts) + trailing
    repaired_spans: list[dict[str, Any]] = []
    cursor = 0
    for text in span_texts:
        start = candidate.find(text, cursor)
        if start < 0:
            raise AssertionError("evidence text lost while building repaired context")
        end = start + len(text)
        repaired_spans.append({"start": start, "end": end, "text": text})
        cursor = end

    candidate_context_ids, _ = oracle_encode_pair(tokenizer, candidate, question.continuations[0])
    minimal_tokens = len(candidate_context_ids)
    continuation_lengths = []
    for continuation in question.continuations:
        _, cont_ids = oracle_encode_pair(tokenizer, candidate, continuation)
        continuation_lengths.append(len(cont_ids))
    max_cont = max(continuation_lengths)
    if max_cont > question.max_length:
        return RepairPlan(
            question_id=question.id,
            feasible=False,
            original_context=question.context,
            repaired_context=None,
            repaired_evidence_spans=[],
            minimal_context_tokens=minimal_tokens,
            allowed_context_tokens=0,
            max_continuation_tokens=max_cont,
            refusal_reason=(
                f"continuation_exceeds_limit: longest continuation has {max_cont} tokens "
                f"> max_length={question.max_length}"
            ),
            details={"continuation_token_lengths": continuation_lengths},
        )
    allowed = allowed_context_tokens(question.max_length, max_cont)
    if minimal_tokens > allowed:
        reason = (
            f"evidence_cannot_fit: minimal common context with declared evidence needs "
            f"{minimal_tokens} tokens, but longest continuation ({max_cont} tokens) leaves "
            f"{allowed} context tokens at max_length={question.max_length}"
        )
        return RepairPlan(
            question_id=question.id,
            feasible=False,
            original_context=question.context,
            repaired_context=None,
            repaired_evidence_spans=[],
            minimal_context_tokens=minimal_tokens,
            allowed_context_tokens=allowed,
            max_continuation_tokens=max_cont,
            refusal_reason=reason,
            details={
                "continuation_token_lengths": continuation_lengths,
                "evidence_span_texts": span_texts,
            },
        )
    return RepairPlan(
        question_id=question.id,
        feasible=True,
        original_context=question.context,
        repaired_context=candidate,
        repaired_evidence_spans=repaired_spans,
        minimal_context_tokens=minimal_tokens,
        allowed_context_tokens=allowed,
        max_continuation_tokens=max_cont,
        refusal_reason=None,
        details={"continuation_token_lengths": continuation_lengths},
    )


def repaired_question(question: Question, plan: RepairPlan) -> Question:
    if not plan.feasible or plan.repaired_context is None:
        raise ValueError("cannot construct repaired question from refused plan")
    from choicewindow.fixtures import EvidenceSpan

    spans = [
        EvidenceSpan(start=s["start"], end=s["end"], text=s["text"])
        for s in plan.repaired_evidence_spans
    ]
    return Question(
        id=question.id,
        tokenizer=question.tokenizer,
        max_length=question.max_length,
        context=plan.repaired_context,
        continuations=list(question.continuations),
        evidence_spans=spans,
        fixture_category=question.fixture_category,
        labels=question.labels,
    )


def verify_repair_traces(
    question: Question,
    repaired: Question,
    original_traces: list[RequestTrace],
    repaired_traces: list[RequestTrace],
    tokenizer: PreTrainedTokenizerBase,
) -> dict[str, Any]:
    """Verify a repaired question from real harness traces."""
    identical_retained = retained_contexts_equal(repaired_traces)
    retained_lengths = [
        len(t.retained_context_ids) if t.retained_context_ids is not None else None
        for t in repaired_traces
    ]
    all_context_seen = all(
        t.retained_context_ids is not None
        and t.retained_context_ids == t.context_token_ids
        for t in repaired_traces
    )
    evidence_ok = True
    for trace in repaired_traces:
        cov = evidence_coverage(tokenizer, repaired, [trace])
        if not cov or not all(c.retained for c in cov):
            evidence_ok = False
    changed_choices: list[str] = []
    for label, orig, rep in zip(
        question.labels_or_default(), original_traces, repaired_traces
    ):
        if orig.continuation_token_ids != rep.continuation_token_ids:
            changed_choices.append(label)
    oracle_ok = True
    for trace in repaired_traces:
        layout = oracle_layout(
            tokenizer, repaired.context, trace.continuation, repaired.max_length
        )
        if (
            trace.input_token_ids != layout.input_ids
            or trace.retained_context_ids != layout.retained_context_ids
        ):
            oracle_ok = False
    verified = (
        identical_retained
        and all_context_seen
        and evidence_ok
        and not changed_choices
        and oracle_ok
    )
    return {
        "question_id": question.id,
        "verified": verified,
        "identical_retained_context": identical_retained,
        "retained_context_lengths": retained_lengths,
        "full_repaired_context_retained": all_context_seen,
        "evidence_retained": evidence_ok,
        "continuation_ids_unchanged": not changed_choices,
        "changed_choices": changed_choices,
        "oracle_match_repaired": oracle_ok,
        "original_retained_lengths": [
            len(t.retained_context_ids) if t.retained_context_ids is not None else None
            for t in original_traces
        ],
    }
