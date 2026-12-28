from __future__ import annotations

from choicewindow.tokenizers import (
    CHOICE_TEXTS,
    FILLER_WORDS,
    build_byte_bpe_tokenizer,
    build_tokenizer,
    build_wordlevel_tokenizer,
    tokenizer_signature,
)


def test_wordlevel_tokenizer_is_real_wordlevel() -> None:
    tok = build_wordlevel_tokenizer()
    assert type(tok.backend_tokenizer.model).__name__ == "WordLevel"
    assert type(tok.backend_tokenizer.pre_tokenizer).__name__ == "Whitespace"
    ids = tok.encode("witness amber " + " ".join(FILLER_WORDS[:3]), add_special_tokens=False)
    assert len(ids) == 5
    assert tok.unk_token_id not in ids
    assert tok.pad_token_id == 0
    assert tok.eos_token_id == 1
    # Local deterministic rebuild: identical backend JSON.
    assert tokenizer_signature(tok) == tokenizer_signature(build_wordlevel_tokenizer())


def test_byte_bpe_tokenizer_is_real_byte_level_bpe() -> None:
    tok = build_byte_bpe_tokenizer()
    assert type(tok.backend_tokenizer.model).__name__ == "BPE"
    assert type(tok.backend_tokenizer.pre_tokenizer).__name__ == "ByteLevel"
    assert type(tok.backend_tokenizer.decoder).__name__ == "ByteLevel"
    sample = "".join(CHOICE_TEXTS) + " café λ 漢字"
    ids = tok.encode(sample, add_special_tokens=False)
    assert ids
    assert tok.unk_token_id not in ids
    assert tok.decode(ids) == sample
    assert tokenizer_signature(tok) == tokenizer_signature(build_byte_bpe_tokenizer())


def test_tokenizer_families_are_distinct_and_buildable_by_name() -> None:
    wl = build_tokenizer("wordlevel")
    bpe = build_tokenizer("byte_bpe")
    assert wl.vocab_size != bpe.vocab_size
    ctx = "witness amber question which answer is correct ? answer : "
    assert wl.encode(ctx, add_special_tokens=False)[:2] == [
        wl.convert_tokens_to_ids("witness"),
        wl.convert_tokens_to_ids("amber"),
    ]
    assert bpe.encode(ctx, add_special_tokens=False)[:2] != wl.encode(
        ctx, add_special_tokens=False
    )[:2]
    try:
        build_tokenizer("sentencepiece")
    except ValueError as exc:
        assert "unknown tokenizer" in str(exc)
    else:  # pragma: no cover
        raise AssertionError("unknown tokenizer family should fail")
