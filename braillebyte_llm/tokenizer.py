"""Tokenizer bridge: designed semantic bytes are the model vocabulary."""
from __future__ import annotations

from braillebyte.codec import BrailleByteCodec


class BrailleByteTokenizer:
    """Encodes semantic text into a fixed 256-token BrailleByte vocabulary."""
    vocab_size, pad_id, bos_id, eos_id = 256, 0, 1, 2

    def __init__(self) -> None:
        self.codec = BrailleByteCodec()

    def encode(self, text: str) -> list[int]:
        return list(self.codec.encode(text).bytes_)

    def to_braille(self, token_ids: list[int]) -> str:
        return self.codec.bytes_to_braille(token_ids)

    def describe(self, token_ids: list[int]) -> list[str]:
        return [self.codec.token_for(value).name for value in token_ids]
