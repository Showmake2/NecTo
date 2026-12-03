"""Scientific function copied unchanged from archived source; see SOURCE_PINS.json."""
from pathlib import Path
import time
CARBON_MAXLEN=600
CARBON_AUTHOR_CHECK_MAXLEN=150
import numpy as np
import torch
def stream_count_matrix(
    path: Path, tokenizer, expected_length: int
) -> tuple[torch.Tensor, int, int, int]:
    count = np.zeros((expected_length, tokenizer.vocab_size), dtype=np.int64)
    vocab = tokenizer.get_vocab()
    lookup = np.full(256, int(tokenizer.unk_token_id), dtype=np.int64)
    for token in "ACDEFGHIKLMNPQRSTVWY":
        lookup[ord(token)] = int(vocab.get(token, tokenizer.unk_token_id))
    lookup[ord("-")] = int(tokenizer.pad_token_id)
    canonical = frozenset("ACDEFGHIKLMNPQRSTVWY-")
    first_header: str | None = None
    header: str | None = None
    current: list[str] = []
    records: dict[str, str] = {}

    def consume(*, final: bool = False) -> None:
        if header is None or not current:
            return
        sequence = "".join(current)
        if not final:
            sequence = sequence.upper().replace("-", "<pad>").replace(".", "<pad>")
        # The upstream reader is a dict keyed by the complete FASTA header;
        # repeated headers therefore retain their final sequence.  Preserve
        # that convention and its special unnormalised final record exactly.
        records[header] = sequence

    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                consume(final=False)
                current = []
                header = line
                if first_header is None:
                    first_header = line
            else:
                current.append(line)
        consume(final=True)
    n_sequences = len(records)
    if n_sequences == 0:
        raise RuntimeError(f"empty MSA: {path}")

    final_header = header

    def add_indices(indices: np.ndarray) -> None:
        if indices.shape[1] != expected_length:
            raise RuntimeError(
                f"tokenized MSA length mismatch in {path}: {indices.shape[1]} != {expected_length}"
            )
        for position in range(expected_length):
            count[position] += np.bincount(
                indices[:, position], minlength=tokenizer.vocab_size
            )

    def consume_chunk(chunk: list[tuple[str, str]]) -> None:
        direct: list[str] = []
        exceptional: list[str] = []
        for record_header, sequence in chunk:
            restored = sequence.replace("<pad>", "-")
            if (
                record_header != final_header
                and len(restored) == expected_length
                and all(token in canonical for token in restored)
            ):
                direct.append(restored)
            else:
                exceptional.append(sequence)
        if direct:
            raw = np.frombuffer("".join(direct).encode("ascii"), dtype=np.uint8)
            add_indices(lookup[raw.reshape(len(direct), expected_length)])
        if exceptional:
            indices = np.asarray(
                tokenizer(
                    exceptional,
                    return_tensors="np",
                    padding="max_length",
                    max_length=expected_length + 2,
                )["input_ids"]
            )[:, 1:-1]
            add_indices(indices)

    chunk: list[tuple[str, str]] = []
    for item in records.items():
        chunk.append(item)
        if len(chunk) == 10_000:
            consume_chunk(chunk)
            chunk.clear()
    if chunk:
        consume_chunk(chunk)

    if not np.all(count.sum(axis=1) == n_sequences):
        raise RuntimeError(f"MSA count conservation failed for {path}")

    start, end = 1, expected_length
    if first_header is not None:
        try:
            start_text, end_text = first_header.split("/")[-1].split("-")
            start, end = int(start_text), int(end_text)
        except (ValueError, IndexError):
            pass
    matrix = torch.from_numpy(count.astype(np.float32))
    return matrix, start - 1, end, n_sequences
