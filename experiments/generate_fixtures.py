#!/usr/bin/env python3
"""Deterministically generate the grouped context/continuation fixtures.

120 four-choice question instances = 2 tokenizer families x 3 context limits x
20 questions per cell:
  - 10 equal-context controls per cell (60 total)
  - 10 constructed unequal-context questions per cell (60 total):
      * 7/7/6 feasible evidence-retention pairs per tokenizer (40 total)
      * 3/3/4 infeasible evidence-retention pairs per tokenizer (20 total)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from choicewindow.oracle import oracle_encode_pair
from choicewindow.tokenizers import (
    CHOICE_LABELS,
    CHOICE_TEXTS,
    EVIDENCE_CORE,
    FILLER_WORDS,
    QUESTION_SUFFIX,
    build_tokenizer,
)

ROOT = Path(__file__).resolve().parent.parent
TOKENIZERS = ["wordlevel", "byte_bpe"]
LIMITS = [32, 40, 48]
EQUAL_PER_CELL = 10
FEASIBLE_PER_CELL = {"wordlevel": {32: 7, 40: 7, 48: 6}, "byte_bpe": {32: 7, 40: 7, 48: 6}}
INFEASIBLE_PER_CELL = {"wordlevel": {32: 3, 40: 3, 48: 4}, "byte_bpe": {32: 3, 40: 3, 48: 4}}


def make_filler(n: int, offset: int) -> str:
    if n <= 0:
        return ""
    words = [FILLER_WORDS[(offset + i) % len(FILLER_WORDS)] for i in range(n)]
    return " ".join(words)


def make_context(filler: str, suffix: str = QUESTION_SUFFIX) -> str:
    """Build context starting with the evidence core and ending in trailing space."""
    parts = [EVIDENCE_CORE]
    if filler:
        parts.append(filler)
    parts.append(suffix)
    return " ".join(parts)


def context_token_length(tokenizer, context: str) -> int:
    ctx_ids, _ = oracle_encode_pair(tokenizer, context, CHOICE_TEXTS[0])
    return len(ctx_ids)


def build_records() -> list[dict]:
    records: list[dict] = []
    for tok_name in TOKENIZERS:
        tok = build_tokenizer(tok_name)
        cont_lens = []
        for choice in CHOICE_TEXTS:
            _, cids = oracle_encode_pair(tok, make_context("lorem", suffix=QUESTION_SUFFIX), choice)
            cont_lens.append(len(cids))
        m_a, m_d = cont_lens[0], cont_lens[-1]
        delta = m_d - m_a
        assert delta >= 4, (tok_name, cont_lens)
        for limit in LIMITS:
            r_d = limit - m_d + 1  # allowed context tokens for longest choice
            # --- equal controls: all choices see the full identical context ---
            max_filler = r_d - (len(EVIDENCE_CORE.split()) + len(QUESTION_SUFFIX.split()))
            assert max_filler >= 0
            for i in range(EQUAL_PER_CELL):
                n_filler = (i * max_filler) // (EQUAL_PER_CELL - 1)
                filler = make_filler(n_filler, offset=i)
                context = make_context(filler)
                actual_len = context_token_length(tok, context)
                assert actual_len <= r_d, (tok_name, limit, i, actual_len, r_d)
                span_end = len(EVIDENCE_CORE)
                records.append(
                    {
                        "id": f"{tok_name}-L{limit}-eq-{i + 1:02d}",
                        "tokenizer": tok_name,
                        "max_length": limit,
                        "context": context,
                        "continuations": list(CHOICE_TEXTS),
                        "labels": list(CHOICE_LABELS),
                        "evidence_spans": [
                            {
                                "start": 0,
                                "end": span_end,
                                "text": context[0:span_end],
                            }
                        ],
                        "fixture_category": "equal_control",
                    }
                )
            # --- feasible unequal: context fits choice A, longest choice loses evidence ---
            n_feasible = FEASIBLE_PER_CELL[tok_name][limit]
            for i in range(n_feasible):
                k = 2 + (i % (delta - 1))  # 2..delta, evidence occupies 2 tokens
                target_len = r_d + k
                base = len(EVIDENCE_CORE.split()) + len(QUESTION_SUFFIX.split())
                n_filler = target_len - base
                filler = make_filler(n_filler, offset=3 * i + limit)
                context = make_context(filler)
                actual_len = context_token_length(tok, context)
                # Adjust filler count if tokenization differs from one-token-per-word.
                while actual_len > target_len:
                    n_filler -= 1
                    filler = make_filler(n_filler, offset=3 * i + limit)
                    context = make_context(filler)
                    actual_len = context_token_length(tok, context)
                while actual_len < target_len:
                    n_filler += 1
                    filler = make_filler(n_filler, offset=3 * i + limit)
                    context = make_context(filler)
                    actual_len = context_token_length(tok, context)
                assert actual_len == target_len, (tok_name, limit, i, actual_len, target_len)
                span_end = len(EVIDENCE_CORE)
                records.append(
                    {
                        "id": f"{tok_name}-L{limit}-uf-{i + 1:02d}",
                        "tokenizer": tok_name,
                        "max_length": limit,
                        "context": context,
                        "continuations": list(CHOICE_TEXTS),
                        "labels": list(CHOICE_LABELS),
                        "evidence_spans": [
                            {
                                "start": 0,
                                "end": span_end,
                                "text": context[0:span_end],
                            }
                        ],
                        "fixture_category": "unequal_feasible",
                    }
                )
            # --- infeasible unequal: evidence itself cannot fit with longest choice ---
            n_infeasible = INFEASIBLE_PER_CELL[tok_name][limit]
            target_evidence_len = r_d + 2
            for i in range(n_infeasible):
                n_ev_filler = target_evidence_len - len(EVIDENCE_CORE.split())
                # Ensure evidence tokenization strictly exceeds r_d.
                while True:
                    ev_filler = make_filler(n_ev_filler, offset=5 * i + limit + 7)
                    evidence_text = EVIDENCE_CORE + (" " + ev_filler if ev_filler else "")
                    ev_len = len(tok.encode(evidence_text, add_special_tokens=False))
                    if ev_len > r_d:
                        break
                    n_ev_filler += 1
                context = evidence_text + " " + QUESTION_SUFFIX
                span_end = len(evidence_text)
                records.append(
                    {
                        "id": f"{tok_name}-L{limit}-ui-{i + 1:02d}",
                        "tokenizer": tok_name,
                        "max_length": limit,
                        "context": context,
                        "continuations": list(CHOICE_TEXTS),
                        "labels": list(CHOICE_LABELS),
                        "evidence_spans": [
                            {
                                "start": 0,
                                "end": span_end,
                                "text": context[0:span_end],
                            }
                        ],
                        "fixture_category": "unequal_infeasible",
                    }
                )
    return records


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "fixtures" / "questions.jsonl"))
    args = ap.parse_args()
    records = build_records()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for record in records:
            fh.write(json.dumps(record, ensure_ascii=True, sort_keys=True) + "\n")
    from collections import Counter

    counts = Counter(r["fixture_category"] for r in records)
    print(
        f"wrote {len(records)} fixtures to {out}: "
        + ", ".join(f"{k}={v}" for k, v in sorted(counts.items()))
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
