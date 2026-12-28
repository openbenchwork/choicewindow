"""Independent tokenizer/oracle calculations for causal-LM request preparation.

The oracle re-derives, from the tokenizer and the pinned harness semantics
(``TemplateLM._encode_pair`` + causal left truncation in
``HFLM._loglikelihood_tokens``), the retained context token IDs for a
(context, continuation) request. It never calls into lm-eval at runtime and is
checked against the real pinned harness traces by the experiment.
"""
from __future__ import annotations

from dataclasses import dataclass

from transformers import PreTrainedTokenizerBase


@dataclass(frozen=True)
class OracleLayout:
    context_ids: list[int]
    continuation_ids: list[int]
    retained_context_ids: list[int]
    input_ids: list[int]
    allowed_context_tokens: int


def split_trailing_whitespace(context: str) -> tuple[str, str]:
    """Mirror the harness's causal _encode_pair trailing-whitespace shift."""
    n_spaces = len(context) - len(context.rstrip())
    if n_spaces <= 0:
        return context, ""
    return context[:-n_spaces], context[-n_spaces:]


def oracle_encode_pair(
    tokenizer: PreTrainedTokenizerBase,
    context: str,
    continuation: str,
) -> tuple[list[int], list[int]]:
    """Independently compute context and continuation token IDs for causal LM."""
    clean_context, moved_ws = split_trailing_whitespace(context)
    continuation = moved_ws + continuation
    context_ids = tokenizer.encode(clean_context, add_special_tokens=False)
    whole_ids = tokenizer.encode(clean_context + continuation, add_special_tokens=False)
    continuation_ids = list(whole_ids[len(context_ids) :])
    return list(context_ids), continuation_ids


def retained_context_ids(
    context_ids: list[int],
    continuation_token_count: int,
    max_length: int,
) -> list[int]:
    """Longest suffix of context IDs retained by causal left truncation.

    The harness builds the model input as
    ``(context_enc + continuation_enc)[-(max_length + 1):][:-1]``.
    Because the final continuation token is dropped from the input and logits
    predict the next token, a continuation of length ``m`` leaves at most
    ``max_length - m + 1`` context tokens in the input window (causal shift).
    """
    if continuation_token_count <= 0:
        raise ValueError("continuation must contain at least one token")
    if continuation_token_count > max_length:
        raise ValueError(
            f"continuation length {continuation_token_count} exceeds max_length {max_length}"
        )
    window = max_length - continuation_token_count + 1
    if window >= len(context_ids):
        return list(context_ids)
    return list(context_ids[-window:])


def allowed_context_tokens(max_length: int, continuation_token_count: int) -> int:
    """Maximum context tokens retained for a continuation of this length."""
    if continuation_token_count <= 0:
        raise ValueError("continuation must contain at least one token")
    if continuation_token_count > max_length:
        raise ValueError(
            f"continuation length {continuation_token_count} exceeds max_length {max_length}"
        )
    return max_length - continuation_token_count + 1


def oracle_layout(
    tokenizer: PreTrainedTokenizerBase,
    context: str,
    continuation: str,
    max_length: int,
) -> OracleLayout:
    """Compute the full causal request layout independently of lm-eval."""
    context_ids, continuation_ids = oracle_encode_pair(tokenizer, context, continuation)
    retained = retained_context_ids(context_ids, len(continuation_ids), max_length)
    combined = context_ids + continuation_ids
    input_ids = list(combined[-(max_length + 1) :][:-1])
    if input_ids != retained + continuation_ids[:-1]:
        raise AssertionError("oracle causal-shift identity failed")
    allowed = allowed_context_tokens(max_length, len(continuation_ids))
    return OracleLayout(
        context_ids=context_ids,
        continuation_ids=continuation_ids,
        retained_context_ids=retained,
        input_ids=input_ids,
        allowed_context_tokens=allowed,
    )


def context_token_offsets(
    tokenizer: PreTrainedTokenizerBase,
    context: str,
) -> tuple[list[int], list[tuple[int, int]]]:
    """Token IDs and char offsets for the context after trailing-space shift."""
    clean_context, _ = split_trailing_whitespace(context)
    encoded = tokenizer(
        clean_context,
        add_special_tokens=False,
        return_offsets_mapping=True,
    )
    return list(encoded["input_ids"]), [tuple(pair) for pair in encoded["offset_mapping"]]
