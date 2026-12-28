from __future__ import annotations

import pytest

from choicewindow.oracle import (
    allowed_context_tokens,
    oracle_encode_pair,
    oracle_layout,
    retained_context_ids,
)
from choicewindow.tokenizers import (
    CHOICE_TEXTS,
    EVIDENCE_CORE,
    QUESTION_SUFFIX,
    build_tokenizer,
)


def test_causal_shift_retained_context_formula_boundaries() -> None:
    context = [10, 11, 12, 13, 14]
    # Continuation fills max_length exactly: one context token remains for causal shift.
    assert retained_context_ids(context, continuation_token_count=8, max_length=8) == [14]
    assert allowed_context_tokens(8, 8) == 1
    # Continuation leaves two context tokens.
    assert retained_context_ids(context, 7, 8) == [13, 14]
    assert allowed_context_tokens(8, 7) == 2
    # Short continuation retains full context.
    assert retained_context_ids(context, 2, 8) == context
    assert allowed_context_tokens(8, 2) == 7
    with pytest.raises(ValueError):
        retained_context_ids(context, 9, 8)
    with pytest.raises(ValueError):
        retained_context_ids(context, 0, 8)


@pytest.mark.parametrize("tokenizer_name", ["wordlevel", "byte_bpe"])
def test_oracle_layout_matches_truncation_identity(tokenizer_name: str) -> None:
    tok = build_tokenizer(tokenizer_name)
    context = EVIDENCE_CORE + " " + " ".join(["lorem"] * 20) + " " + QUESTION_SUFFIX
    max_length = 32
    for continuation in CHOICE_TEXTS:
        layout = oracle_layout(tok, context, continuation, max_length)
        assert len(layout.continuation_ids) > 0
        assert len(layout.input_ids) <= max_length
        assert layout.input_ids == layout.retained_context_ids + layout.continuation_ids[:-1]
        start = max(0, len(layout.context_ids) - layout.allowed_context_tokens)
        assert layout.retained_context_ids == layout.context_ids[start:]
        # Longest continuation retains fewer context tokens.
        if continuation == CHOICE_TEXTS[-1]:
            assert len(layout.retained_context_ids) < len(layout.context_ids)


def test_oracle_encode_pair_trailing_whitespace_shift_wordlevel() -> None:
    tok = build_tokenizer("wordlevel")
    context = EVIDENCE_CORE + " " + QUESTION_SUFFIX  # ends with one space
    ctx_ids, cont_ids = oracle_encode_pair(tok, context, "amber")
    assert len(ctx_ids) == 10  # witness, amber + 8 suffix tokens
    assert cont_ids == [tok.convert_tokens_to_ids("amber")]
    # With no trailing space, continuation starts immediately after the colon tokenization.
    context_no_space = context.rstrip()
    ctx_ids2, cont_ids2 = oracle_encode_pair(tok, context_no_space, "amber")
    assert ctx_ids2 == ctx_ids
    assert cont_ids2 == [tok.convert_tokens_to_ids("amber")]


def test_oracle_rejects_overlength_continuation() -> None:
    tok = build_tokenizer("wordlevel")
    with pytest.raises(ValueError):
        oracle_layout(tok, "witness amber ", "lorem " * 5, max_length=4)
