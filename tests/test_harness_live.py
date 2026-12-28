from __future__ import annotations

import importlib.metadata

import pytest

from choicewindow.audit import analyze_question
from choicewindow.harness import (
    SYNTHETIC_DISCLAIMER,
    HarnessRunner,
    RecordingHFLM,
    SyntheticEvidenceScorer,
    build_synthetic_config,
)
from choicewindow.oracle import oracle_layout
from choicewindow.repair import plan_repair, repaired_question, verify_repair_traces
from choicewindow.tokenizers import (
    CHOICE_TEXTS,
    QUESTION_SUFFIX,
    build_tokenizer,
)

pytestmark = pytest.mark.live


def test_pinned_versions_installed() -> None:
    assert importlib.metadata.version("lm-eval") == "0.4.9.1"
    assert importlib.metadata.version("transformers") == "4.55.4"
    assert importlib.metadata.version("torch") == "2.8.0+cpu"


def test_recording_hflm_uses_real_lm_eval_classes() -> None:
    from lm_eval.api.model import TemplateLM
    from lm_eval.models.huggingface import HFLM

    assert issubclass(RecordingHFLM, HFLM)
    assert RecordingHFLM.loglikelihood is TemplateLM.loglikelihood
    assert RecordingHFLM._loglikelihood_tokens is HFLM._loglikelihood_tokens
    tok = build_tokenizer("wordlevel")
    cfg = build_synthetic_config(tok, "witness amber " + QUESTION_SUFFIX, list(CHOICE_TEXTS))
    lm = RecordingHFLM(tok, max_length=32, scorer=SyntheticEvidenceScorer(cfg), batch_size=1)
    assert isinstance(lm, HFLM)
    assert lm.backend == "causal"
    assert lm.max_length == 32


@pytest.mark.parametrize("tokenizer_name", ["wordlevel", "byte_bpe"])
def test_live_harness_trace_matches_independent_oracle(tokenizer_name: str, questions) -> None:
    q = next(x for x in questions if x.tokenizer == tokenizer_name and x.id.endswith("-L32-uf-01"))
    tok = build_tokenizer(tokenizer_name)
    cfg = build_synthetic_config(tok, "witness amber " + QUESTION_SUFFIX, list(CHOICE_TEXTS))
    runner = HarnessRunner(tokenizer_name, q.max_length, cfg)
    traces = []
    for continuation in q.continuations:
        tr = runner.score_request(q.context, continuation)
        layout = oracle_layout(tok, q.context, continuation, q.max_length)
        assert tr.retained_context_ids == layout.retained_context_ids
        assert tr.input_token_ids == layout.input_ids
        assert tr.context_token_ids == layout.context_ids
        assert tr.continuation_token_ids == layout.continuation_ids
        traces.append(tr)
    assert runner.requests_processed == 4
    analysis = analyze_question(tok, q, traces)
    assert analysis["unequal_context_detected"] is True
    assert analysis["choices"][0]["evidence_lost_spans"] == []
    assert analysis["choices"][-1]["evidence_lost_spans"] == [0]


def test_live_causal_shift_max_length_continuation(questions) -> None:
    tok = build_tokenizer("wordlevel")
    cfg = build_synthetic_config(tok, "witness amber " + QUESTION_SUFFIX, list(CHOICE_TEXTS))
    runner = HarnessRunner("wordlevel", 32, cfg)
    context = "witness amber "
    continuation = " ".join(["lorem"] * 32)
    tr = runner.score_request(context, continuation)
    layout = oracle_layout(tok, context, continuation, 32)
    assert len(tr.continuation_token_ids) == 32
    assert tr.continuation_token_ids == layout.continuation_ids
    assert len(tr.retained_context_ids) == 1
    assert tr.retained_context_ids == layout.retained_context_ids
    assert len(tr.input_token_ids) == 32
    assert tr.input_token_ids == layout.input_ids


@pytest.mark.parametrize("tokenizer_name", ["wordlevel", "byte_bpe"])
def test_live_repair_verifies_equal_context_and_unchanged_continuations(
    tokenizer_name: str, questions
) -> None:
    q = next(
        x
        for x in questions
        if x.tokenizer == tokenizer_name and x.fixture_category == "unequal_feasible"
    )
    tok = build_tokenizer(tokenizer_name)
    cfg = build_synthetic_config(tok, "witness amber " + QUESTION_SUFFIX, list(CHOICE_TEXTS))
    runner = HarnessRunner(tokenizer_name, q.max_length, cfg)
    original_traces = [runner.score_request(q.context, c) for c in q.continuations]
    plan = plan_repair(q, tok)
    repaired_q = repaired_question(q, plan)
    repaired_traces = [runner.score_request(repaired_q.context, c) for c in q.continuations]
    verification = verify_repair_traces(q, repaired_q, original_traces, repaired_traces, tok)
    assert verification["verified"] is True
    assert verification["identical_retained_context"] is True
    assert verification["continuation_ids_unchanged"] is True
    assert verification["evidence_retained"] is True
    # The repaired synthetic winner is the evidence-answer choice on feasible cases.
    orig_winner = max(
        zip(["A", "B", "C", "D"], original_traces), key=lambda x: x[1].loglikelihood
    )[0]
    rep_winner = max(
        zip(["A", "B", "C", "D"], repaired_traces), key=lambda x: x[1].loglikelihood
    )[0]
    assert orig_winner == "D"
    assert rep_winner == "A"


def test_live_batched_loglikelihood_matches_single_requests(questions) -> None:
    q = next(x for x in questions if x.id == "byte_bpe-L40-uf-01")
    tok = build_tokenizer(q.tokenizer)
    cfg = build_synthetic_config(tok, "witness amber " + QUESTION_SUFFIX, list(CHOICE_TEXTS))
    runner_single = HarnessRunner(q.tokenizer, q.max_length, cfg)
    singles = [runner_single.score_request(q.context, c).loglikelihood for c in q.continuations]
    runner_batch = HarnessRunner(q.tokenizer, q.max_length, cfg)
    batched = runner_batch.score_batch([(q.context, c) for c in q.continuations])
    assert len(batched) == 4
    for s, (b_ll, b_greedy) in zip(singles, batched):
        assert b_ll == pytest.approx(s, rel=0, abs=1e-6)
        assert isinstance(b_greedy, bool)
    assert runner_batch.requests_processed == 4


def test_live_synthetic_scorer_is_deterministic_and_evidence_sensitive() -> None:
    tok = build_tokenizer("wordlevel")
    cfg = build_synthetic_config(tok, "witness amber " + QUESTION_SUFFIX, list(CHOICE_TEXTS))
    scorer = SyntheticEvidenceScorer(cfg)
    import torch

    with_marker = torch.tensor([[cfg.marker_ids[0], cfg.marker_ids[1], 22]], dtype=torch.long)
    without_marker = torch.tensor([[22, 23, 24]], dtype=torch.long)
    logits_with = scorer.logits_for_input(with_marker)
    logits_without = scorer.logits_for_input(without_marker)
    assert torch.equal(logits_with, scorer.logits_for_input(with_marker))
    assert torch.all(logits_with[0, :, cfg.evidence_target_ids] == cfg.evidence_boost)
    assert torch.all(logits_without[0, :, cfg.default_target_ids] == cfg.default_boost)
    assert "mechanism demonstration" in SYNTHETIC_DISCLAIMER.lower()
    assert "not an empirical model" in SYNTHETIC_DISCLAIMER.lower()
