"""Semantics-safe normalization and content-defined byte chunking."""
from __future__ import annotations

import hashlib
import re
import unicodedata


def sha256_hex(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def normalize_text(text: str) -> str:
    """Normalize surface noise without altering fenced code contents."""
    text = unicodedata.normalize('NFKC', text).replace('\r\n', '\n').replace('\r', '\n')
    sections = re.split(r'(```[\s\S]*?```)', text)
    normalized: list[str] = []
    for index, section in enumerate(sections):
        if index % 2:
            normalized.append(section.strip())
            continue
        lines = [re.sub(r'[ \t]+', ' ', line).strip() for line in section.splitlines()]
        normalized.append('\n'.join(line for line in lines if line))
    return '\n'.join(part for part in normalized if part).strip()


def content_defined_chunks(
    data: bytes,
    minimum: int = 256,
    average: int = 1024,
    maximum: int = 4096,
) -> list[bytes]:
    """Split bytes with a deterministic gear hash so shifted repeats deduplicate."""
    if not data:
        return [b'']
    if minimum < 1 or minimum > average or average > maximum:
        raise ValueError('chunk sizes must satisfy 1 <= minimum <= average <= maximum')
    boundary_mask = (1 << max(1, average.bit_length() - 1)) - 1
    chunks: list[bytes] = []
    start = 0
    fingerprint = 0
    for index, value in enumerate(data, start=1):
        gear = ((value + 1) * 0x9E3779B185EBCA87) & 0xFFFFFFFFFFFFFFFF
        fingerprint = ((fingerprint << 1) + gear) & 0xFFFFFFFFFFFFFFFF
        width = index - start
        if width >= minimum and ((fingerprint & boundary_mask) == 0 or width >= maximum):
            chunks.append(data[start:index])
            start = index
            fingerprint = 0
    if start < len(data):
        chunks.append(data[start:])
    return chunks
