"""Deterministic, checksummed GMX1 binary container."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import struct
import zlib

MAGIC = b'GMX1'
VERSION = 1
HEADER = struct.Struct('>4sBBQQ32s')
MODE_IDS = {'verbatim': 0, 'semantic': 1, 'operational': 2}


def canonical_json(capsule: dict[str, object]) -> bytes:
    return json.dumps(
        capsule,
        ensure_ascii=False,
        sort_keys=True,
        separators=(',', ':'),
    ).encode('utf-8')


def encode_capsule(capsule: dict[str, object]) -> bytes:
    mode = str(capsule['header']['retention_mode'])
    if mode not in MODE_IDS:
        raise ValueError(f'unsupported retention mode: {mode}')
    raw = canonical_json(capsule)
    compressed = zlib.compress(raw, level=9)
    digest = hashlib.sha256(raw).digest()
    return HEADER.pack(MAGIC, VERSION, MODE_IDS[mode], len(raw), len(compressed), digest) + compressed


def decode_capsule(data: bytes) -> dict[str, object]:
    if len(data) < HEADER.size:
        raise ValueError('truncated GMX1 capsule')
    magic, version, mode_id, raw_size, compressed_size, digest = HEADER.unpack(
        data[:HEADER.size]
    )
    if magic != MAGIC or version != VERSION:
        raise ValueError('unsupported GMX1 header')
    if mode_id not in MODE_IDS.values():
        raise ValueError('invalid GMX1 retention mode')
    compressed = data[HEADER.size:]
    if len(compressed) != compressed_size:
        raise ValueError('GMX1 payload length mismatch')
    raw = zlib.decompress(compressed)
    if len(raw) != raw_size or hashlib.sha256(raw).digest() != digest:
        raise ValueError('GMX1 payload integrity failure')
    capsule = json.loads(raw.decode('utf-8'))
    expected_mode = next(name for name, value in MODE_IDS.items() if value == mode_id)
    if capsule.get('header', {}).get('retention_mode') != expected_mode:
        raise ValueError('GMX1 header/payload mode mismatch')
    return capsule


def write_capsule(capsule: dict[str, object], path: str | Path) -> int:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    encoded = encode_capsule(capsule)
    output.write_bytes(encoded)
    return len(encoded)


def read_capsule(path: str | Path) -> dict[str, object]:
    return decode_capsule(Path(path).read_bytes())
