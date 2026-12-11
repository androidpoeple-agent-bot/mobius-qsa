"""Deterministic tokenizer and sequence builder for Phase 2 premise-negation training.

Converts immutable `eval/premise_negation.py` samples into token IDs, exact
character-to-token offsets, QSA block-4 stale block indices, and answer-position
loss masks so all 4 architecture variants train on byte-identical token streams.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from eval.premise_negation import PremiseSample

SPECIAL_TOKENS = ("<pad>", "<bos>", "<eos>", "<unk>")
_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+|[^\sA-Za-z0-9_]")


@dataclass(frozen=True)
class EncodedSample:
    """Encoded token sequence with exact QSA block-4 stale span metadata."""

    sample_id: str
    input_ids: tuple[int, ...]
    answer_token_id: int
    stale_token_ids: tuple[int, ...]
    stale_block_ids: frozenset[int]
    prompt_len: int


class PremiseTokenizer:
    """Deterministic closed-domain word/punctuation tokenizer for controlled ablations."""

    def __init__(self, vocab: list[str] | None = None) -> None:
        tokens = list(SPECIAL_TOKENS)
        if vocab:
            for tok in vocab:
                if tok not in tokens:
                    tokens.append(tok)
        self.id_to_token: list[str] = tokens
        self.token_to_id: dict[str, int] = {t: i for i, t in enumerate(tokens)}

    @property
    def pad_id(self) -> int:
        return self.token_to_id["<pad>"]

    @property
    def bos_id(self) -> int:
        return self.token_to_id["<bos>"]

    @property
    def eos_id(self) -> int:
        return self.token_to_id["<eos>"]

    @property
    def unk_id(self) -> int:
        return self.token_to_id["<unk>"]

    @property
    def vocab_size(self) -> int:
        return len(self.id_to_token)

    @classmethod
    def fit(cls, samples: list[PremiseSample]) -> PremiseTokenizer:
        """Build a deterministic sorted vocabulary from benchmark samples."""
        seen: set[str] = set()
        for sample in samples:
            for m in _TOKEN_RE.finditer(sample.prompt):
                seen.add(m.group(0))
            seen.add(sample.expected_answer)
            for stale in sample.stale_answers:
                seen.add(stale)
        return cls(sorted(seen))

    def encode_with_offsets(self, text: str) -> tuple[list[int], list[tuple[int, int]]]:
        """Tokenize text into IDs and exact (start_char, end_char) spans."""
        ids: list[int] = [self.bos_id]
        offsets: list[tuple[int, int]] = [(0, 0)]
        for m in _TOKEN_RE.finditer(text):
            ids.append(self.token_to_id.get(m.group(0), self.unk_id))
            offsets.append((m.start(), m.end()))
        return ids, offsets

    def decode(self, ids: list[int] | tuple[int, ...]) -> str:
        """Decode token IDs back to space-joined readable text."""
        return " ".join(
            self.id_to_token[i]
            for i in ids
            if 0 <= i < len(self.id_to_token) and self.id_to_token[i] not in SPECIAL_TOKENS
        )

    def encode_sample(self, sample: PremiseSample, block_size: int = 4) -> EncodedSample:
        """Encode a PremiseSample and align stale spans to QSA block IDs."""
        if block_size < 1:
            raise ValueError("block_size must be >= 1")
        prompt_ids, offsets = self.encode_with_offsets(sample.prompt)
        answer_id = self.token_to_id.get(sample.expected_answer, self.unk_id)
        stale_ids = tuple(self.token_to_id.get(s, self.unk_id) for s in sample.stale_answers)

        stale_spans = [sp for sp in sample.spans if sp.is_stale]
        stale_blocks: set[int] = set()
        for tok_idx, (t_start, t_end) in enumerate(offsets):
            if tok_idx == 0:
                continue
            for sp in stale_spans:
                if t_start < sp.end_char and t_end > sp.start_char:
                    stale_blocks.add(tok_idx // block_size)
                    break

        full_ids = tuple([*prompt_ids, answer_id, self.eos_id])
        return EncodedSample(
            sample_id=sample.sample_id,
            input_ids=full_ids,
            answer_token_id=answer_id,
            stale_token_ids=stale_ids,
            stale_block_ids=frozenset(stale_blocks),
            prompt_len=len(prompt_ids),
        )


def collate_padded_batch(
    batch: list[EncodedSample],
    pad_id: int,
) -> tuple[list[list[int]], list[list[int]], list[int]]:
    """Pad encoded samples into (inputs, targets, answer_positions) for causal LM training."""
    if not batch:
        raise ValueError("batch must not be empty")
    max_seq = max(len(item.input_ids) - 1 for item in batch)
    inputs: list[list[int]] = []
    targets: list[list[int]] = []
    answer_positions: list[int] = []
    for item in batch:
        inp = list(item.input_ids[:-1])
        tgt = list(item.input_ids[1:])
        pad_len = max_seq - len(inp)
        if pad_len > 0:
            inp.extend([pad_id] * pad_len)
            tgt.extend([-100] * pad_len)
        inputs.append(inp)
        targets.append(tgt)
        # Position whose next-token prediction is `answer_token_id`
        answer_positions.append(item.prompt_len - 1)
    return inputs, targets, answer_positions
