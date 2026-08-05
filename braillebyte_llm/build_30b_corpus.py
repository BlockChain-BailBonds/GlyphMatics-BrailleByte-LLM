"""Compile canonical alias examples into native 256-token 30B records."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .glyph_transport import glyph_ids_to_bytes

DEFAULT_SOURCE = Path('training/corpora/glyph333_compression/documents.jsonl')
DEFAULT_OUTPUT = Path('artifacts/glyphmatics-braillebyte-30b/glyph333_train.jsonl')


def glyph_id(name: str) -> int:
    if len(name) != 4 or not name.startswith('G') or not name[1:].isdigit():
        raise ValueError(f'invalid canonical glyph name: {name!r}')
    value = int(name[1:])
    if not 0 <= value <= 332:
        raise ValueError(f'canonical glyph is outside G000..G332: {name!r}')
    return value


def compile_record(row: dict[str, object]) -> dict[str, object]:
    alias = str(row['language_alias'])
    canonical = str(row['glyph'])
    prompt = f'language: {alias}\nglyph:'.encode('utf-8')
    answer = list(glyph_ids_to_bytes((glyph_id(canonical),)))
    input_ids = [1, *prompt, *answer, 2]
    labels = [-100] * (1 + len(prompt)) + [*answer, 2]
    return {
        'id': str(row['id']),
        'language_alias': alias,
        'glyph': canonical,
        'input_ids': input_ids,
        'labels': labels,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=DEFAULT_SOURCE)
    parser.add_argument('--out', type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    rows = [
        json.loads(line)
        for line in args.source.read_text(encoding='utf-8').splitlines()
        if line.strip()
    ]
    compiled = [compile_record(row) for row in rows]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        ''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in compiled),
        encoding='utf-8',
    )
    print(
        json.dumps(
            {
                'output': str(args.out),
                'examples': len(compiled),
                'vocab_size': 256,
                'target_bytes_per_glyph': 2,
            }
        )
    )


if __name__ == '__main__':
    main()
