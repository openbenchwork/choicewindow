"""Exercise the real pinned lm-eval likelihood preparation path.

``RecordingHFLM`` subclasses ``lm_eval.models.huggingface.HFLM``. It inherits
the real ``TemplateLM.loglikelihood`` -> ``_encode_pair`` ->
``HFLM._loglikelihood_tokens`` path, including the causal left truncation
``(context_enc + continuation_enc)[-(max_length + 1):][:-1]``. Model inference
is replaced by a deterministic recording ``_model_call`` implementing a
declared evidence-sensitive synthetic scorer. No model weights are loaded and
no network access is used.
"""
from __future__ import annotations

import logging
import os
import types
from dataclasses import dataclass
from typing import Any

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch  # noqa: E402
from lm_eval.api.instance import Instance  # noqa: E402
from lm_eval.models.huggingface import HFLM  # noqa: E402
from transformers import PreTrainedTokenizerFast  # noqa: E402

from choicewindow.oracle import oracle_encode_pair  # noqa: E402
from choicewindow.tokenizers import build_tokenizer  # noqa: E402

logging.getLogger("lm_eval").setLevel(logging.ERROR)

SYNTHETIC_DISCLAIMER = (
    "Synthetic evidence-sensitive scorer: deterministic mechanism demonstration only; "
    "not an empirical model or model-performance result."
)


@dataclass(frozen=True)
class SyntheticScorerConfig:
    vocab_size: int
    marker_ids: list[int]
    evidence_target_ids: list[int]
    default_target_ids: list[int]
    evidence_boost: float = 6.0
    default_boost: float = 14.0
    disclaimer: str = SYNTHETIC_DISCLAIMER

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": "deterministic_evidence_sensitive_synthetic",
            "vocab_size": self.vocab_size,
            "marker_ids": list(self.marker_ids),
            "evidence_target_ids": list(self.evidence_target_ids),
            "default_target_ids": list(self.default_target_ids),
            "evidence_boost": self.evidence_boost,
            "default_boost": self.default_boost,
            "disclaimer": self.disclaimer,
        }


class SyntheticEvidenceScorer:
    """Deterministic evidence-sensitive synthetic logit source.

    For every input row, if the declared evidence marker sequence is present in
    the retained input tokens, logits boost the evidence-answer target tokens
    with ``evidence_boost``; otherwise they boost the default/long-answer target
    tokens with the stronger ``default_boost``. All other logits are zero and
    all positions in a row share the same vector.
    """

    def __init__(self, config: SyntheticScorerConfig) -> None:
        self.config = config

    @staticmethod
    def _contains_subsequence(row: list[int], needle: list[int]) -> bool:
        if not needle:
            return False
        n = len(needle)
        return any(row[i : i + n] == needle for i in range(0, len(row) - n + 1))

    def logits_for_input(self, inps: torch.Tensor) -> torch.Tensor:
        if inps.ndim != 2:
            raise ValueError(f"expected 2-D input batch, got shape {tuple(inps.shape)}")
        batch, seq_len = inps.shape
        logits = torch.zeros((batch, seq_len, self.config.vocab_size), dtype=torch.float32)
        for row_idx in range(batch):
            row = [int(x) for x in inps[row_idx].detach().cpu().tolist()]
            has_evidence = self._contains_subsequence(row, self.config.marker_ids)
            if has_evidence:
                targets = self.config.evidence_target_ids
                boost = self.config.evidence_boost
            else:
                targets = self.config.default_target_ids
                boost = self.config.default_boost
            for token_id in targets:
                if token_id < 0 or token_id >= self.config.vocab_size:
                    raise ValueError(f"target token id {token_id} out of vocab")
                logits[row_idx, :, token_id] = boost
        return logits


class _RecordingBackendStub(torch.nn.Module):
    """Minimal local module standing in for a loaded model.

    It provides the attributes HFLM.__init__ reads when handed a pre-initialized
    model (``config``, ``device``, ``eval``, ``tie_weights``). No parameters or
    model weights exist and its forward is never called because
    ``RecordingHFLM._model_call`` replaces inference.
    """

    def __init__(self, vocab_size: int) -> None:
        super().__init__()
        self.config = types.SimpleNamespace(model_type="gpt2", vocab_size=vocab_size)

    @property
    def device(self) -> torch.device:
        return torch.device("cpu")

    def tie_weights(self) -> None:  # pragma: no cover - trivial no-op
        return None


@dataclass
class RequestTrace:
    context: str
    continuation: str
    context_token_ids: list[int]
    continuation_token_ids: list[int]
    input_token_ids: list[int]
    retained_context_ids: list[int] | None
    loglikelihood: float
    greedy: bool


class RecordingHFLM(HFLM):
    """Real HFLM with a deterministic recording replacement for model inference."""

    encoded_pairs: list[tuple[str, str, list[int], list[int]]]
    model_calls: list[torch.Tensor]
    scorer: SyntheticEvidenceScorer

    def __init__(
        self,
        tokenizer: PreTrainedTokenizerFast,
        max_length: int,
        scorer: SyntheticEvidenceScorer,
        batch_size: int = 1,
    ) -> None:
        stub = _RecordingBackendStub(tokenizer.vocab_size)
        super().__init__(
            pretrained=stub,
            tokenizer=tokenizer,
            backend="causal",
            max_length=max_length,
            batch_size=batch_size,
            device="cpu",
            logits_cache=False,
        )
        self.scorer = scorer
        self.encoded_pairs = []
        self.model_calls = []

    def _encode_pair(self, context: str, continuation: str) -> tuple[list[int], list[int]]:
        ctx_ids, cont_ids = super()._encode_pair(context, continuation)
        self.encoded_pairs.append((context, continuation, list(ctx_ids), list(cont_ids)))
        return ctx_ids, cont_ids

    def _model_call(
        self,
        inps: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
    ) -> torch.Tensor:
        self.model_calls.append(inps.detach().cpu().clone())
        assert self.scorer is not None
        return self.scorer.logits_for_input(inps)


def build_synthetic_config(
    tokenizer: PreTrainedTokenizerFast,
    sample_context: str,
    sample_choices: list[str],
) -> SyntheticScorerConfig:
    """Construct the declared synthetic scorer config for a tokenizer."""
    marker_ids = list(tokenizer.encode("witness amber", add_special_tokens=False))
    evidence_choice_ids = oracle_encode_pair(tokenizer, sample_context, sample_choices[0])[1]
    default_choice_ids = oracle_encode_pair(tokenizer, sample_context, sample_choices[-1])[1]
    evidence_targets = sorted(set(evidence_choice_ids))
    default_targets = sorted(set(default_choice_ids))
    overlap = set(evidence_targets) & set(default_targets)
    if overlap:
        raise ValueError(f"synthetic target token sets overlap: {sorted(overlap)}")
    return SyntheticScorerConfig(
        vocab_size=tokenizer.vocab_size,
        marker_ids=marker_ids,
        evidence_target_ids=evidence_targets,
        default_target_ids=default_targets,
    )


class HarnessRunner:
    """Run individual likelihood requests through the real HFLM preparation path."""

    def __init__(self, tokenizer_name: str, max_length: int, scorer_config: SyntheticScorerConfig):
        self.tokenizer_name = tokenizer_name
        self.max_length = max_length
        self.tokenizer = build_tokenizer(tokenizer_name)
        self.scorer_config = scorer_config
        self.scorer = SyntheticEvidenceScorer(scorer_config)
        self.lm = RecordingHFLM(
            tokenizer=self.tokenizer,
            max_length=max_length,
            scorer=self.scorer,
            batch_size=1,
        )
        self.requests_processed = 0

    def score_request(self, context: str, continuation: str) -> RequestTrace:
        self.lm.encoded_pairs = []
        self.lm.model_calls = []
        instance = Instance(
            request_type="loglikelihood",
            doc={},
            arguments=(context, continuation),
            idx=0,
            metadata=("choicewindow", 0, 0),
        )
        result = self.lm.loglikelihood([instance], disable_tqdm=True)
        self.requests_processed += 1
        if len(result) != 1:
            raise RuntimeError(f"expected one likelihood result, got {len(result)}")
        if len(self.lm.encoded_pairs) != 1:
            raise RuntimeError(
                f"expected one harness _encode_pair call, got {len(self.lm.encoded_pairs)}"
            )
        if len(self.lm.model_calls) != 1 or self.lm.model_calls[0].shape[0] != 1:
            raise RuntimeError(
                f"expected one single-row harness _model_call, got {len(self.lm.model_calls)}"
            )
        _, _, ctx_ids, cont_ids = self.lm.encoded_pairs[0]
        input_ids = [int(x) for x in self.lm.model_calls[0][0].tolist()]
        tail_len = len(cont_ids) - 1
        retained: list[int] | None
        if tail_len <= 0:
            retained = list(input_ids)
        elif len(input_ids) >= tail_len and input_ids[-tail_len:] == cont_ids[:-1]:
            retained = list(input_ids[:-tail_len])
        else:
            retained = None
        loglik, greedy = result[0]
        return RequestTrace(
            context=context,
            continuation=continuation,
            context_token_ids=list(ctx_ids),
            continuation_token_ids=list(cont_ids),
            input_token_ids=input_ids,
            retained_context_ids=retained,
            loglikelihood=float(loglik),
            greedy=bool(greedy),
        )

    def score_batch(self, pairs: list[tuple[str, str]]) -> list[tuple[float, bool]]:
        """Optional batched scoring path used to test HFLM batching/sorting."""
        instances = [
            Instance(
                request_type="loglikelihood",
                doc={},
                arguments=pair,
                idx=i,
                metadata=("choicewindow", i, 0),
            )
            for i, pair in enumerate(pairs)
        ]
        result = self.lm.loglikelihood(instances, disable_tqdm=True)
        self.requests_processed += len(instances)
        return [(float(a), bool(b)) for a, b in result]
