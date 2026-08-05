"""Bridge to the verified GlyphMatics G000..G332 canonical tokenizer."""
from __future__ import annotations
import json
from pathlib import Path

TOKENIZER = Path(__file__).resolve().parents[1] / "data" / "glyph333" / "tokenizer.json"
GLYPH_COUNT = 333
CONTROL = ("<pad>", "<bos>", "<eos>")


def vocabulary() -> dict[str, int]:
    vocab = json.loads(TOKENIZER.read_text(encoding="utf-8"))["model"]["vocab"]
    expected = {f"G{index:03d}": index for index in range(GLYPH_COUNT)}
    if {name: vocab.get(name) for name in expected} != expected or any(item not in vocab for item in CONTROL):
        raise ValueError("canonical GlyphMatics tokenizer does not match G000..G332 plus controls")
    return vocab


def glyphs_from_ids(ids: list[int]) -> list[str]:
    vocabulary()
    if any(not 0 <= value < GLYPH_COUNT for value in ids):
        raise ValueError("canonical semantic IDs must be between 0 and 332")
    return [f"G{value:03d}" for value in ids]
