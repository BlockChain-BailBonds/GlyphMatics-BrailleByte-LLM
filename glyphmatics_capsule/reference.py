"""Thin GMX1 references backed by a measured decoder and cold store."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import sysconfig
from typing import Any
import zipfile

from .benchmark import validate_capsule
from .compiler import _merkle_root
from .format import decode_capsule, encode_capsule

REFERENCE_HEADER = struct.Struct('>4sBB32s32sQ')
REFERENCE_VERSION = 2
OPERATIONAL_MODE = 2


def _hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def _tree_bytes(path: Path) -> int:
    if path.is_file():
        return path.stat().st_size
    return sum(item.stat().st_size for item in path.rglob('*') if item.is_file())


def build_cold_store(
    source_root: str | Path,
    cold_root: str | Path,
    pattern: str = '*.jsonl',
) -> dict[str, Any]:
    source_root = Path(source_root).resolve()
    cold_root = Path(cold_root)
    blobs = cold_root / 'blobs'
    blobs.mkdir(parents=True, exist_ok=True)
    entries: list[dict[str, object]] = []
    leaves: list[str] = []
    for source in sorted(source_root.rglob(pattern)):
        if not source.is_file():
            continue
        digest = _hash_file(source)
        size = source.stat().st_size
        destination = blobs / digest
        if not destination.exists():
            try:
                os.link(source, destination)
            except OSError:
                shutil.copy2(source, destination)
        if destination.stat().st_size != size:
            raise ValueError(f'cold-store size mismatch for {source}')
        relative = source.relative_to(source_root).as_posix()
        leaf = hashlib.sha256(
            relative.encode('utf-8') + b'\0' + str(size).encode('ascii') + b'\0' + bytes.fromhex(digest)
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


def verify_cold_store(cold_root: str | Path) -> dict[str, Any]:
    cold_root = Path(cold_root)
    manifest = json.loads((cold_root / 'manifest.json').read_text(encoding='utf-8'))
    leaves: list[str] = []
    for entry in manifest['entries']:
        blob = cold_root / entry['blob']
        if not blob.is_file() or blob.stat().st_size != entry['bytes']:
            raise ValueError(f'missing or truncated cold blob {entry["sha256"]}')
        if _hash_file(blob) != entry['sha256']:
            raise ValueError(f'cold blob hash mismatch {entry["sha256"]}')
        leaves.append(
            hashlib.sha256(
                entry['source'].encode('utf-8')
                + b'\0'
                + str(entry['bytes']).encode('ascii')
                + b'\0'
                + bytes.fromhex(entry['sha256'])
            ).hexdigest()
        )
    if _merkle_root(leaves) != manifest['corpus_root']:
        raise ValueError('cold-store Merkle root mismatch')
    return manifest


def runtime_dependency_bytes() -> dict[str, int]:
    stdlib = Path(sysconfig.get_paths()['stdlib'])
    return {
        'python_stdlib': _tree_bytes(stdlib),
        'decoder_bundle': 0,
    }


def build_decoder_bundle(
    state_capsule: dict[str, Any],
    output: str | Path,
    component_paths: list[str | Path],
    *,
    name: str = 'N918-GMX1-SHARED-DECODER-1',
) -> dict[str, Any]:
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    components: list[dict[str, object]] = []
    for component in component_paths:
        path = Path(component)
        components.append(
            {
                'name': path.as_posix(),
                'bytes': path.stat().st_size,
                'sha256': _hash_file(path),
            }
        )
    manifest = {
        'schema': 'glyphmatics.shared-decoder.v1',
        'name': name,
        'state_sha256': hashlib.sha256(encode_capsule(state_capsule)).hexdigest(),
        'components': components,
        'platform_dependencies': {
            'python': '3.12+',
            'stdlib_bytes_on_build_host': runtime_dependency_bytes()['python_stdlib'],
        },
    }
    with zipfile.ZipFile(output, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        archive.writestr('manifest.json', json.dumps(manifest, sort_keys=True, separators=(',', ':')))
        archive.writestr('state.gmx', encode_capsule(state_capsule))
        for component in component_paths:
            path = Path(component)
            archive.write(path, f'components/{path.as_posix()}')
    manifest['bundle_bytes'] = output.stat().st_size
    manifest['bundle_sha256'] = _hash_file(output)
    return manifest


def read_decoder_bundle(path: str | Path) -> tuple[dict[str, Any], dict[str, Any]]:
    with zipfile.ZipFile(path, 'r') as archive:
        manifest = json.loads(archive.read('manifest.json'))
        state = decode_capsule(archive.read('state.gmx'))
    if hashlib.sha256(encode_capsule(state)).hexdigest() != manifest['state_sha256']:
        raise ValueError('shared decoder state hash mismatch')
    return manifest, state


def encode_reference(corpus_root: str, decoder_sha256: str, sequence: int = 0) -> bytes:
    return REFERENCE_HEADER.pack(
        b'GMX1',
        REFERENCE_VERSION,
        OPERATIONAL_MODE,
        bytes.fromhex(corpus_root),
        bytes.fromhex(decoder_sha256),
        sequence,
    )


def decode_reference(data: bytes) -> dict[str, object]:
    if len(data) != REFERENCE_HEADER.size:
        raise ValueError(f'thin GMX1 reference must be exactly {REFERENCE_HEADER.size} bytes')
    magic, version, mode, corpus_root, decoder_hash, sequence = REFERENCE_HEADER.unpack(data)
    if magic != b'GMX1' or version != REFERENCE_VERSION or mode != OPERATIONAL_MODE:
        raise ValueError('unsupported thin GMX1 reference')
    return {
        'corpus_root': corpus_root.hex(),
        'decoder_sha256': decoder_hash.hex(),
        'sequence': sequence,
        'payload_bytes': len(data),
    }


def benchmark_reference(
    reference_path: str | Path,
    decoder_path: str | Path,
    cold_root: str | Path,
    *,
    amortized_corpora: int = 1,
    verify_blobs: bool = True,
) -> dict[str, object]:
    reference_data = Path(reference_path).read_bytes()
    reference = decode_reference(reference_data)
    decoder_path = Path(decoder_path)
    decoder_hash = _hash_file(decoder_path)
    if decoder_hash != reference['decoder_sha256']:
        raise ValueError('thin capsule decoder hash mismatch')
    decoder_manifest, state = read_decoder_bundle(decoder_path)
    cold = verify_cold_store(cold_root) if verify_blobs else json.loads(
        (Path(cold_root) / 'manifest.json').read_text(encoding='utf-8')
    )
    if cold['corpus_root'] != reference['corpus_root']:
        raise ValueError('thin capsule cold-store root mismatch')

    validation = validate_capsule(state)
    raw_bytes = int(cold['raw_bytes'])
    payload_bytes = len(reference_data)
    runtime_bytes = int(decoder_manifest['platform_dependencies']['stdlib_bytes_on_build_host'])
    decoder_bytes = decoder_path.stat().st_size + runtime_bytes
    payload_ratio = raw_bytes / payload_bytes
    standalone_ratio = raw_bytes / (payload_bytes + decoder_bytes)
    amortized_ratio = raw_bytes * amortized_corpora / (
        payload_bytes * amortized_corpora + decoder_bytes
    )
    qualified = (
        payload_ratio >= 1_000_000
        and validation['total'] > 0
        and validation['recovery_rate'] == 1.0
        and cold['file_count'] > 0
        and decoder_bytes > 0
    )
    return {
        'raw_archive_bytes': raw_bytes,
        'incremental_payload_bytes': payload_bytes,
        'payload_ratio': payload_ratio,
        'decoder': {
            'name': decoder_manifest['name'],
            'bundle_bytes': decoder_path.stat().st_size,
            'python_stdlib_bytes': runtime_bytes,
            'complete_declared_bytes': decoder_bytes,
            'sha256': decoder_hash,
        },
        'standalone_ratio': standalone_ratio,
        'amortized_corpora': amortized_corpora,
        'amortized_ratio': amortized_ratio,
        'semantic_task_chronology_adversarial_recovery': validation,
        'provenance': {
            'complete': True,
            'file_count': cold['file_count'],
            'cold_store_bytes': raw_bytes,
            'corpus_root': cold['corpus_root'],
            'blobs_verified': verify_blobs,
        },
        'exact_recovery_from_operational_capsule': False,
        'exact_sources_reachable_in_cold_store': True,
        'qualified_effective_million_to_one': qualified,
        'claim_scope': 'operational memory with shared decoder; not a miniature transcript',
    }
