
import numpy as np

from tokenizers import Tokenizer, models
from tokenizers.trainers import BpeTrainer


class IntegerBPE:
    """
    BPE tokenizer for integer coefficient sequences.

    Integer values are mapped to Unicode Private Use Area
    characters to avoid control characters and whitespace.
    """

    UNICODE_OFFSET = 0xE000
    ALPHABET_MIN = -128
    ALPHABET_MAX = 127
    def __init__(self, vocab_size=1024, min_frequency=2):
        self.vocab_size = int(vocab_size)
        self.min_frequency = int(min_frequency)

        self.min_token = None
        self.max_token = None
        self.alphabet_size = None
        self.tokenizer = None

    def _to_text(self, values):
        values = np.asarray(values, dtype=np.int64).reshape(-1)

        shifted = values - self.ALPHABET_MIN

        if np.any(shifted < 0) or np.any(shifted > 255):
            raise ValueError(
                f"Coefficient outside supported range "
                f"[{self.ALPHABET_MIN}, {self.ALPHABET_MAX}]."
            )

        return "".join(chr(self.UNICODE_OFFSET + int(v)) for v in shifted)

    def fit(self, sequences):
        arrays = [
            np.asarray(seq, dtype=np.int64).reshape(-1)
            for seq in sequences
        ]

        if not arrays or not any(seq.size for seq in arrays):
            raise ValueError("BPE requires non-empty training sequences.")

        all_values = np.concatenate(arrays)

        self.min_token = self.ALPHABET_MIN
        self.max_token = self.ALPHABET_MAX
        self.alphabet_size = self.max_token - self.min_token + 1

        if self.alphabet_size > self.vocab_size:
            raise ValueError(
                f"Alphabet size {self.alphabet_size} exceeds "
                f"vocab_size {self.vocab_size}."
            )

        alphabet = [
            chr(self.UNICODE_OFFSET + i)
            for i in range(self.alphabet_size)
        ]

        corpus = [self._to_text(seq) for seq in arrays]

        self.tokenizer = Tokenizer(models.BPE(unk_token=None))

        trainer = BpeTrainer(
            vocab_size=self.vocab_size,
            min_frequency=self.min_frequency,
            show_progress=False,
            special_tokens=[],
            initial_alphabet=alphabet,
        )

        self.tokenizer.train_from_iterator(
            corpus,
            trainer=trainer
        )

        return self

    def encode(self, values):
        self._check()
        text = self._to_text(values)
        return self.tokenizer.encode(text).ids

    def decode(self, ids):
        self._check()

        pieces = [
            self.tokenizer.id_to_token(int(token_id))
            for token_id in ids
        ]

        if any(piece is None for piece in pieces):
            raise ValueError("Unknown BPE token ID.")

        text = "".join(pieces)

        return np.fromiter(
            (
                ord(char) - self.UNICODE_OFFSET + self.ALPHABET_MIN
                for char in text
            ),
            dtype=np.int64
        )

    def _check(self):
        if self.tokenizer is None:
            raise RuntimeError("Call fit() before encode/decode.")
