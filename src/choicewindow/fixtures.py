"""Grouped context/continuation JSONL fixtures with declared evidence spans."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class EvidenceSpan:
    start: int
    end: int
    text: str | None = None


@dataclass(frozen=True)
class Question:
    id: str
    tokenizer: str
    max_length: int
    context: str
    continuations: list[str]
    evidence_spans: list[EvidenceSpan]
    fixture_category: str | None = None
    labels: list[str] | None = None

    def labels_or_default(self) -> list[str]:
        if self.labels is not None:
            return list(self.labels)
        return [chr(ord("A") + i) for i in range(len(self.continuations))]


class FixtureError(ValueError):
    """Raised when a grouped context/continuation JSONL record is invalid."""


def parse_question(record: dict[str, Any], line_no: int | None = None) -> Question:
    where = f"line {line_no}" if line_no is not None else "record"
    required = ["id", "tokenizer", "max_length", "context", "continuations", "evidence_spans"]
    for key in required:
        if key not in record:
            raise FixtureError(f"{where}: missing required field {key!r}")
    qid = record["id"]
    if not isinstance(qid, str) or not qid:
        raise FixtureError(f"{where}: 'id' must be a non-empty string")
    tokenizer = record["tokenizer"]
    if tokenizer not in {"wordlevel", "byte_bpe"}:
        raise FixtureError(f"{where}: unsupported tokenizer {tokenizer!r}")
    max_length = record["max_length"]
    if not isinstance(max_length, int) or isinstance(max_length, bool) or max_length < 2:
        raise FixtureError(f"{where}: 'max_length' must be an integer >= 2")
    context = record["context"]
    if not isinstance(context, str) or not context:
        raise FixtureError(f"{where}: 'context' must be a non-empty string")
    continuations = record["continuations"]
    if (
        not isinstance(continuations, list)
        or len(continuations) < 2
        or not all(isinstance(c, str) and c for c in continuations)
    ):
        raise FixtureError(f"{where}: 'continuations' must be a list of >=2 non-empty strings")
    raw_spans = record["evidence_spans"]
    if not isinstance(raw_spans, list) or not raw_spans:
        raise FixtureError(f"{where}: 'evidence_spans' must be a non-empty list")
    spans: list[EvidenceSpan] = []
    for i, raw in enumerate(raw_spans):
        if not isinstance(raw, dict) or "start" not in raw or "end" not in raw:
            raise FixtureError(f"{where}: evidence_spans[{i}] needs start/end")
        start, end = raw["start"], raw["end"]
        if (
            not isinstance(start, int)
            or isinstance(start, bool)
            or not isinstance(end, int)
            or isinstance(end, bool)
            or start < 0
            or end <= start
            or end > len(context)
        ):
            raise FixtureError(f"{where}: evidence_spans[{i}] has invalid offsets")
        declared_text = raw.get("text")
        actual_text = context[start:end]
        if declared_text is not None and declared_text != actual_text:
            raise FixtureError(
                f"{where}: evidence_spans[{i}].text does not match context slice"
            )
        spans.append(EvidenceSpan(start=start, end=end, text=actual_text))
    labels = record.get("labels")
    if labels is not None and (
        not isinstance(labels, list)
        or len(labels) != len(continuations)
        or not all(isinstance(x, str) and x for x in labels)
    ):
        raise FixtureError(f"{where}: 'labels' must match continuations length")
    category = record.get("fixture_category")
    if category is not None and not isinstance(category, str):
        raise FixtureError(f"{where}: 'fixture_category' must be a string")
    return Question(
        id=qid,
        tokenizer=tokenizer,
        max_length=max_length,
        context=context,
        continuations=list(continuations),
        evidence_spans=spans,
        fixture_category=category,
        labels=list(labels) if labels is not None else None,
    )


def load_questions(path: str | Path) -> list[Question]:
    """Load a grouped context/continuation JSONL file."""
    path = Path(path)
    questions: list[Question] = []
    seen_ids: set[str] = set()
    with path.open("r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise FixtureError(f"line {line_no}: invalid JSON: {exc}") from exc
            if not isinstance(record, dict):
                raise FixtureError(f"line {line_no}: record must be a JSON object")
            q = parse_question(record, line_no=line_no)
            if q.id in seen_ids:
                raise FixtureError(f"line {line_no}: duplicate id {q.id!r}")
            seen_ids.add(q.id)
            questions.append(q)
    if not questions:
        raise FixtureError("fixture file contains no questions")
    return questions


def evidence_texts(question: Question) -> list[str]:
    """Return the declared evidence span substrings in original order."""
    return [question.context[s.start : s.end] for s in question.evidence_spans]
