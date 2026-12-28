from __future__ import annotations

from pathlib import Path

import pytest

from choicewindow.audit import analyze_question, detection_counts, evidence_coverage
from choicewindow.fixtures import load_questions
from choicewindow.harness import RequestTrace
from choicewindow.oracle import oracle_layout
from choicewindow.repair import plan_repair, repaired_question, verify_repair_traces
from choicewindow.tokenizers import build_tokenizer


def _trace_for(tok, context: str, continuation: str, max_length: int, ll: float = -1.0):
    layout = oracle_layout(tok, context, continuation, max_length)
    return RequestTrace(
        context=context,
        continuation=continuation,
        context_token_ids=layout.context_ids,
        continuation_token_ids=layout.continuation_ids,
        input_token_ids=layout.input_ids,
        retained_context_ids=layout.retained_context_ids,
        loglikelihood=ll,
        greedy=False,
    )


@pytest.mark.parametrize("tokenizer_name", ["wordlevel", "byte_bpe"])
def test_plan_repair_feasible_preserves_evidence_and_fits(tokenizer_name: str, questions) -> None:
    question = next(
        q
        for q in questions
        if q.tokenizer == tokenizer_name and q.fixture_category == "unequal_feasible"
    )
    tok = build_tokenizer(tokenizer_name)
    plan = plan_repair(question, tok)
    assert plan.feasible is True
    assert plan.repaired_context is not None
    assert plan.minimal_context_tokens <= plan.allowed_context_tokens
    assert plan.minimal_context_tokens < len(question.context)
    original_evidence = [question.context[s.start : s.end] for s in question.evidence_spans]
    for text in original_evidence:
        assert text in plan.repaired_context
    repaired_q = repaired_question(question, plan)
    assert len(repaired_q.evidence_spans) == len(question.evidence_spans)
    for span in repaired_q.evidence_spans:
        assert repaired_q.context[span.start : span.end] == span.text
    assert repaired_q.context.endswith(" ")


@pytest.mark.parametrize("tokenizer_name", ["wordlevel", "byte_bpe"])
def test_plan_repair_infeasible_refuses_explicitly(tokenizer_name: str, questions) -> None:
    question = next(
        q
        for q in questions
        if q.tokenizer == tokenizer_name and q.fixture_category == "unequal_infeasible"
    )
    tok = build_tokenizer(tokenizer_name)
    plan = plan_repair(question, tok)
    assert plan.feasible is False
    assert plan.repaired_context is None
    assert plan.refusal_reason is not None
    assert plan.refusal_reason.startswith("evidence_cannot_fit")
    assert plan.minimal_context_tokens > plan.allowed_context_tokens


def test_verify_repair_detects_changed_continuation_ids(questions) -> None:
    question = next(
        q
        for q in questions
        if q.tokenizer == "wordlevel" and q.fixture_category == "unequal_feasible"
    )
    tok = build_tokenizer("wordlevel")
    plan = plan_repair(question, tok)
    repaired_q = repaired_question(question, plan)
    orig_traces = [
        _trace_for(tok, question.context, c, question.max_length)
        for c in question.continuations
    ]
    rep_traces = [
        _trace_for(tok, repaired_q.context, c, repaired_q.max_length)
        for c in repaired_q.continuations
    ]
    ok = verify_repair_traces(question, repaired_q, orig_traces, rep_traces, tok)
    assert ok["verified"] is True
    assert ok["continuation_ids_unchanged"] is True
    # Mutate one repaired continuation token ID to simulate a changed answer.
    bad = rep_traces[0]
    bad.continuation_token_ids = list(bad.continuation_token_ids) + [999]
    result = verify_repair_traces(question, repaired_q, orig_traces, rep_traces, tok)
    assert result["verified"] is False
    assert result["continuation_ids_unchanged"] is False
    assert result["changed_choices"] == ["A"]


def test_detection_and_evidence_loss_on_fixture_traces(questions) -> None:
    tok = build_tokenizer("wordlevel")
    unequal_q = next(
        q for q in questions if q.id == "wordlevel-L32-uf-01"
    )
    equal_q = next(q for q in questions if q.id == "wordlevel-L32-eq-01")
    unequal_traces = [
        _trace_for(tok, unequal_q.context, c, unequal_q.max_length)
        for c in unequal_q.continuations
    ]
    equal_traces = [
        _trace_for(tok, equal_q.context, c, equal_q.max_length)
        for c in equal_q.continuations
    ]
    analysis_u = analyze_question(tok, unequal_q, unequal_traces)
    analysis_e = analyze_question(tok, equal_q, equal_traces)
    assert analysis_u["unequal_context_detected"] is True
    assert analysis_e["unequal_context_detected"] is False
    # Longest choice loses the declared evidence; shortest retains it.
    assert analysis_u["choices"][0]["evidence_lost_spans"] == []
    assert analysis_u["choices"][-1]["evidence_lost_spans"] == [0]
    cov = evidence_coverage(tok, unequal_q, [unequal_traces[-1]])
    assert cov[0].retained is False
    counts = detection_counts([analysis_u, analysis_e])
    assert counts["tp"] == 1 and counts["fp"] == 0 and counts["fn"] == 0
    assert counts["real_backend_asymmetric_questions"] == 1


def test_repaired_question_traces_equal_context_offline(
    questions, fixtures_path: Path
) -> None:
    question = next(
        q
        for q in questions
        if q.tokenizer == "byte_bpe" and q.fixture_category == "unequal_feasible"
    )
    tok = build_tokenizer("byte_bpe")
    plan = plan_repair(question, tok)
    repaired_q = repaired_question(question, plan)
    traces = [
        _trace_for(tok, repaired_q.context, c, repaired_q.max_length)
        for c in repaired_q.continuations
    ]
    retained_sets = [t.retained_context_ids for t in traces]
    assert all(x == retained_sets[0] for x in retained_sets)
    orig = [
        _trace_for(tok, question.context, c, question.max_length)
        for c in question.continuations
    ]
    assert all(a.continuation_token_ids == b.continuation_token_ids for a, b in zip(orig, traces))
    # Offline sanity: fixture file loader still returns the same question set.
    assert len(load_questions(fixtures_path)) == len(questions)
