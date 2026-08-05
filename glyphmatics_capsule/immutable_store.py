"""Immutable snapshot ingestion for the GMX1 content-addressed cold store."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import tempfile
from typing import Any

from .compiler import _merkle_root
from .reference import _hash_file


def build_immutable_cold_store(
    source_root: str | Path,
    cold_root: str | Path,
    pattern: str = '*.jsonl',
) -> dict[str, Any]:
    """Copy stable byte snapshots before hashing; never hardlink live sources."""
    source_root = Path(source_root).resolve()
    cold_root = Path(cold_root)
    blobs = cold_root / 'blobs'
    blobs.mkdir(parents=True, exist_ok=True)
    entries: list[dict[str, object]] = []
    leaves: list[str] = []

    for source in sorted(source_root.rglob(pattern)):
        if not source.is_file():
            continue
        with source.open('rb') as source_handle, tempfile.NamedTemporaryFile(
            dir=blobs,
            prefix='.ingest-',
            delete=False,
        ) as snapshot_handle:
            shutil.copyfileobj(source_handle, snapshot_handle, length=1024 * 1024)
            snapshot_path = Path(snapshot_handle.name)

        digest = _hash_file(snapshot_path)
        size = snapshot_path.stat().st_size
        destination = blobs / digest
        existing_valid = destination.exists() and _hash_file(destination) == digest
        aliases_live_source = destination.exists() and destination.samefile(source)
        if not existing_valid or aliases_live_source:
            snapshot_path.replace(destination)
        else:
            snapshot_path.unlink()
        destination.chmod(0o444)

        relative = source.relative_to(source_root).as_posix()
        leaf = hashlib.sha256(
            relative.encode('utf-8')
            + b'\0'
            + str(size).encode('ascii')
            + b'\0'
            + bytes.fromhex(digest)
        ).hexdigest()
        leaves.append(leaf)
        entries.append(
            {
                'source': relative,
                'bytes': size,
                'sha256': digest,
                'blob': f'blobs/{digest}',
            }
        )

    manifest = {
        'schema': 'glyphmatics.content-addressed-cold-store.v1',
        'snapshot_semantics': 'immutable copied bytes; live source files are never hardlinked',
        'source_scope': source_root.name,
        'file_count': len(entries),
        'raw_bytes': sum(int(entry['bytes']) for entry in entries),
        'corpus_root': _merkle_root(leaves),
        'entries': entries,
    }
    (cold_root / 'manifest.json').write_text(
        json.dumps(manifest, sort_keys=True, separators=(',', ':')) + '\n',
        encoding='utf-8',
    )
    return manifest
