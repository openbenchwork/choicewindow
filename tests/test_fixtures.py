from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pytest

from choicewindow.fixtures import FixtureError, load_questions, parse_question


def test_checked_in_fixtures_shape_and_counts(fixtures_path: Path, questions) -> None:
    assert len(questions) == 120
    assert all(len(q.continuations) == 4 for q in questions)
    assert {q.tokenizer for q in questions} == {"wordlevel", "byte_bpe"}
    assert sorted({q.max_length for q in questions}) == [32, 40, 48]
    cells = Counter((q.tokenizer, q.max_length) for q in questions)
    assert set(cells.values()) == {20}
    categories = Counter(q.fixture_category for q in questions)
    assert categories == {
        "equal_control": 60,
        "unequal_feasible": 40,
        "unequal_infeasible": 20,
    }
    for q in questions:
        assert q.context.endswith(" ")
        for span in q.evidence_spans:
            assert q.context[span.start : span.end] == span.text
            assert span.text
    # JSONL is actually parseable line-by-line as grouped records.
    lines = fixtures_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 120
    first = json.loads(lines[0])
    assert {"context", "continuations", "evidence_spans", "max_length"} <= set(first)


def test_fixture_parser_rejects_invalid_evidence_span() -> None:
    record = {
        "id": "bad-1",
        "tokenizer": "wordlevel",
        "max_length": 32,
        "context": "witness amber question ",
        "continuations": ["amber", "cedar bloom"],
        "evidence_spans": [{"start": 0, "end": 999, "text": "witness amber"}],
    }
    with pytest.raises(FixtureError):
        parse_question(record)
    record["evidence_spans"] = [{"start": 0, "end": 13, "text": "wrong text"}]
    with pytest.raises(FixtureError):
        parse_question(record)
    record["evidence_spans"] = []
    with pytest.raises(FixtureError):
        parse_question(record)


def test_fixture_loader_rejects_malformed_file(tmp_path: Path) -> None:
    bad = tmp_path / "bad.jsonl"
    bad.write_text(
        json.dumps(
            {
                "id": "x",
                "tokenizer": "nope",
                "max_length": 32,
                "context": "witness amber ",
                "continuations": ["amber", "basalt"],
                "evidence_spans": [{"start": 0, "end": 13}],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(FixtureError):
        load_questions(bad)
    malformed = tmp_path / "malformed.jsonl"
    malformed.write_text("{not valid json}\n", encoding="utf-8")
    with pytest.raises(FixtureError):
        load_questions(malformed)
    duplicate = tmp_path / "duplicate.jsonl"
    line = json.dumps(
        {
            "id": "dup",
            "tokenizer": "wordlevel",
            "max_length": 32,
            "context": "witness amber question ",
            "continuations": ["amber", "cedar bloom"],
            "evidence_spans": [{"start": 0, "end": 13}],
        }
    )
    duplicate.write_text(line + "\n" + line + "\n", encoding="utf-8")
    with pytest.raises(FixtureError):
        load_questions(duplicate)
