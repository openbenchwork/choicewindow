"""Locally constructed tokenizers (WordLevel and byte-level BPE).

No tokenizer files or model weights are downloaded. Both tokenizers are built
deterministically in-process from fixed vocabularies/corpora using the pinned
``tokenizers`` package (a dependency of ``transformers``).
"""
from __future__ import annotations

from dataclasses import dataclass

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from transformers import PreTrainedTokenizerFast

SPECIAL_TOKENS = ["<pad>", "<eos>", "<unk>"]

CHOICE_TEXTS = [
    "amber",
    "cedar bloom",
    "flint river stone",
    "basalt basalt basalt basalt basalt",
]
CHOICE_LABELS = ["A", "B", "C", "D"]

EVIDENCE_CORE = "witness amber"
QUESTION_SUFFIX = "question which answer is correct ? answer : "

FILLER_WORDS = [
    "lorem",
    "ipsum",
    "dolor",
    "sit",
    "amet",
    "north",
    "south",
    "east",
    "west",
    "paper",
    "cloud",
    "meadow",
]

WORDLEVEL_WORDS = (
    SPECIAL_TOKENS
    + EVIDENCE_CORE.split()
    + " ".join(CHOICE_TEXTS).split()
    + QUESTION_SUFFIX.split()
    + FILLER_WORDS
)


@dataclass(frozen=True)
class TokenizerSpec:
    name: str
    display_name: str
    description: str


TOKENIZER_SPECS = {
    "wordlevel": TokenizerSpec(
        name="wordlevel",
        display_name="WordLevel (whitespace)",
        description="Local tokenizers.WordLevel model with Whitespace pre-tokenizer.",
    ),
    "byte_bpe": TokenizerSpec(
        name="byte_bpe",
        display_name="Byte-level BPE",
        description="Local byte-level BPE with ByteLevel pre-tokenizer/decoder, trained on a fixed corpus.",
    ),
}


def _wordlevel_vocab() -> dict[str, int]:
    vocab: dict[str, int] = {}
    for word in WORDLEVEL_WORDS:
        if word not in vocab:
            vocab[word] = len(vocab)
    return vocab


def build_wordlevel_tokenizer() -> PreTrainedTokenizerFast:
    """Build the deterministic local WordLevel tokenizer."""
    backend = Tokenizer(models.WordLevel(vocab=_wordlevel_vocab(), unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    return PreTrainedTokenizerFast(
        tokenizer_object=backend,
        pad_token="<pad>",
        eos_token="<eos>",
        unk_token="<unk>",
    )


def _bpe_corpus() -> list[str]:
    base_sentences = [
        EVIDENCE_CORE + " " + " ".join(FILLER_WORDS[:6]) + " " + QUESTION_SUFFIX + c
        for c in CHOICE_TEXTS
    ]
    extra = [
        " ".join(FILLER_WORDS) + " " + " ".join(CHOICE_TEXTS),
        QUESTION_SUFFIX + " ".join(CHOICE_TEXTS) + " " + EVIDENCE_CORE,
        " ".join(reversed(FILLER_WORDS)) + " witness amber basalt iron wood gate harbor",
    ]
    return base_sentences * 8 + extra * 8


def build_byte_bpe_tokenizer() -> PreTrainedTokenizerFast:
    """Build the deterministic local byte-level BPE tokenizer.

    ByteLevel pre-tokenization maps arbitrary text to the 256 byte alphabet, so
    this tokenizer has no unknown-token path for any UTF-8 input.
    """
    backend = Tokenizer(models.BPE(unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=400,
        min_frequency=1,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    backend.train_from_iterator(_bpe_corpus(), trainer=trainer)
    return PreTrainedTokenizerFast(
        tokenizer_object=backend,
        pad_token="<pad>",
        eos_token="<eos>",
        unk_token="<unk>",
    )


def build_tokenizer(name: str) -> PreTrainedTokenizerFast:
    """Return a fresh local tokenizer for the named family."""
    if name == "wordlevel":
        return build_wordlevel_tokenizer()
    if name == "byte_bpe":
        return build_byte_bpe_tokenizer()
    raise ValueError(f"unknown tokenizer family: {name!r}")


def tokenizer_signature(tok: PreTrainedTokenizerFast) -> str:
    """Small deterministic fingerprint of the tokenizer backend JSON."""
    return tok.backend_tokenizer.to_str()
