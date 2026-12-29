
import numpy as np

from tokenizers import Tokenizer, models
from tokenizers.trainers import BpeTrainer


class IntegerBPE:
    """
    BPE tokenizer for signed 16-bit integer coefficient sequences.

    Each integer is mapped to two Unicode Private Use Area characters:
    high byte and low byte.

    Supported integer range: [-32768, 32767].
    """

    UNICODE_OFFSET = 0xE000

    INTEGER_MIN = -32768
    INTEGER_MAX = 32767

    BYTE_MIN = 0
    BYTE_MAX = 255

    def __init__(self, vocab_size=1024, min_frequency=2):
        self.vocab_size = int(vocab_size)
        self.min_frequency = int(min_frequency)

        self.min_token = self.INTEGER_MIN
        self.max_token = self.INTEGER_MAX
        self.alphabet_size = 256

        self.tokenizer = None

    def _to_text(self, values):
        values = np.asarray(values, dtype=np.int64).reshape(-1)

        if np.any(values < self.INTEGER_MIN) or np.any(
            values > self.INTEGER_MAX
        ):
            raise ValueError(
                f"Coefficient outside supported range "
                f"[{self.INTEGER_MIN}, {self.INTEGER_MAX}]."
            )

        # Convert signed integers to unsigned 16-bit representation.
        shifted = values - self.INTEGER_MIN

        high_bytes = (shifted >> 8) & 255
        low_bytes = shifted & 255

        chars = []

        for high, low in zip(high_bytes, low_bytes):
            chars.append(chr(self.UNICODE_OFFSET + int(high)))
            chars.append(chr(self.UNICODE_OFFSET + int(low)))

        return "".join(chars)

    def _from_text(self, text):
        if len(text) % 2 != 0:
            raise ValueError("Invalid BPE output: odd number of characters.")

        byte_values = np.fromiter(
            (
                ord(char) - self.UNICODE_OFFSET
                for char in text
            ),
            dtype=np.int64
        )

        if np.any(byte_values < self.BYTE_MIN) or np.any(
            byte_values > self.BYTE_MAX
        ):
            raise ValueError("Invalid character in BPE output.")

        high = byte_values[0::2]
        low = byte_values[1::2]

        shifted = (high << 8) | low

        return shifted + self.INTEGER_MIN

    def fit(self, sequences):
        arrays = [
            np.asarray(seq, dtype=np.int64).reshape(-1)
            for seq in sequences
        ]

        if not arrays or not any(seq.size for seq in arrays):
            raise ValueError("BPE requires non-empty training sequences.")

        all_values = np.concatenate(arrays)

        if np.any(all_values < self.INTEGER_MIN) or np.any(
            all_values > self.INTEGER_MAX
        ):
            raise ValueError(
                f"Coefficient outside supported range "
                f"[{self.INTEGER_MIN}, {self.INTEGER_MAX}]."
            )

        alphabet = [
            chr(self.UNICODE_OFFSET + i)
            for i in range(256)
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

        return self._from_text(text)

    def _check(self):
        if self.tokenizer is None:
            raise RuntimeError("Call fit() before encode/decode.")
