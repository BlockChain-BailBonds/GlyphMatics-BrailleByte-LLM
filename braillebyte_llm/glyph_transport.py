"""Lossless transport for canonical GlyphMatics IDs over 8-bit BrailleByte.

The semantic inventory contains 333 canonical glyphs, while one Unicode
8-dot Braille cell carries exactly one byte. A glyph is serialized as a
two-cell page/value pair. ``0xE0`` carries G000..G255 and ``0xE1`` carries
G256..G332. This is a transport encoding, not a second semantic vocabulary.
"""
from __future__ import annotations

from collections.abc import Iterable, Sequence

from braillebyte.codec import BrailleByteCodec
from .canonical_glyph333 import GLYPH_COUNT

GLYPH_PAGE_BASE = 0xE0
GLYPH_PAGE_LIMIT = 0xEF


def glyph_ids_to_bytes(glyph_ids: Iterable[int]) -> tuple[int, ...]:
    """Encode canonical G000..G332 IDs into page/value byte pairs."""
    encoded: list[int] = []
    for glyph_id in glyph_ids:
        value = int(glyph_id)
        if not 0 <= value < GLYPH_COUNT:
            raise ValueError(f'canonical glyph ID must be between 0 and {GLYPH_COUNT - 1}')
        encoded.extend((GLYPH_PAGE_BASE + (value >> 8), value & 0xFF))
    return tuple(encoded)


def bytes_to_glyph_ids(values: Sequence[int]) -> tuple[int, ...]:
    """Decode page/value byte pairs and reject malformed/non-canonical data."""
    if len(values) % 2:
        raise ValueError('GlyphMatics BrailleByte transport requires complete byte pairs')

    decoded: list[int] = []
    for index in range(0, len(values), 2):
        page = int(values[index])
        low = int(values[index + 1])
        if not GLYPH_PAGE_BASE <= page <= GLYPH_PAGE_LIMIT:
            raise ValueError(f'byte {index} is not a GlyphMatics page marker')
        if not 0 <= low <= 0xFF:
            raise ValueError(f'byte {index + 1} is outside the 8-bit range')
        glyph_id = ((page - GLYPH_PAGE_BASE) << 8) | low
        if glyph_id >= GLYPH_COUNT:
            raise ValueError(f'decoded glyph ID G{glyph_id:03d} is outside G000..G332')
        decoded.append(glyph_id)
    return tuple(decoded)


def glyph_ids_to_braille(glyph_ids: Iterable[int]) -> str:
    """Render canonical glyph IDs as Unicode 8-dot Braille cells."""
    return ''.join(BrailleByteCodec.byte_to_braille(value) for value in glyph_ids_to_bytes(glyph_ids))


def braille_to_glyph_ids(text: str) -> tuple[int, ...]:
    """Decode a whitespace-free Unicode Braille transport stream."""
    values = tuple(BrailleByteCodec.braille_to_byte(cell) for cell in text if not cell.isspace())
    return bytes_to_glyph_ids(values)
