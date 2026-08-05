"""Read-only bridge from confirmed canonical meanings to Glyph IDs."""
from __future__ import annotations

import json
from pathlib import Path

from braillebyte_llm.glyph_transport import glyph_ids_to_bytes

CANONICAL_TABLE = (
    Path(__file__).resolve().parents[1]
    / 'data'
    / 'glyph333'
    / 'canonical_g005_g332.json'
)


def canonical_meaning_map() -> dict[str, int]:
    table = json.loads(CANONICAL_TABLE.read_text(encoding='utf-8'))
    meanings: dict[str, int] = {}
    for glyph in table['glyphs']:
        meaning = str(glyph['canonical_meaning']).casefold()
        meanings.setdefault(meaning, int(glyph['numeric_id']))
    return meanings


def confirmed_glyph_stream(meanings: list[str]) -> dict[str, object]:
    """Encode only confirmed meanings; report grammar literals separately."""
    canonical = canonical_meaning_map()
    glyph_ids: list[int] = []
    literals: list[str] = []
    for meaning in meanings:
        glyph_id = canonical.get(meaning.casefold())
        if glyph_id is None:
            literals.append(meaning)
        else:
            glyph_ids.append(glyph_id)
    return {
        'glyph_ids': [f'G{glyph_id:03d}' for glyph_id in glyph_ids],
        'braillebyte_values': list(glyph_ids_to_bytes(glyph_ids)),
        'grammar_literals': literals,
    }
