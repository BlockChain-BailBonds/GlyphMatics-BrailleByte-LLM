"""Compile conversation records into an evidence-linked GMX1 world-state capsule."""
from __future__ import annotations

import base64
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
from typing import Any

from .canon import confirmed_glyph_stream
from .chunking import content_defined_chunks, normalize_text, sha256_hex

RETENTION_MODES = {'verbatim', 'semantic', 'operational'}
CLAIM_KINDS = {
    'fact',
    'hypothesis',
    'request',
    'proposal',
    'decision',
    'correction',
    'retraction',
    'supersession',
}
LITERAL_PATTERNS = {
    'LIT_URI': re.compile(r'https?://[^\s<>]+'),
    'LIT_HASH': re.compile(r'\b(?:sha256:)?[0-9a-fA-F]{64}\b'),
    'LIT_DATE': re.compile(r'\b\d{4}-\d{2}-\d{2}(?:T[^\s]+)?\b'),
    'LIT_PATH': re.compile(r'(?<!\w)/(?:[\w.@+~-]+/)*[\w.@+~-]+'),
}


def _message_content(message: dict[str, Any]) -> str:
    content = message.get('content', '')
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return '\n'.join(str(part) for part in content)
    if isinstance(content, dict):
        parts = content.get('parts', [])
        return '\n'.join(str(part) for part in parts if isinstance(part, str))
    return str(content)


def _chatgpt_export_messages(document: Any) -> list[dict[str, Any]]:
    conversations = document if isinstance(document, list) else [document]
    messages: list[dict[str, Any]] = []
    for conversation_index, conversation in enumerate(conversations):
        if not isinstance(conversation, dict) or 'mapping' not in conversation:
            continue
        nodes = conversation['mapping']
        for node_id, node in nodes.items():
            message = node.get('message') if isinstance(node, dict) else None
            if not message:
                continue
            author = message.get('author', {})
            messages.append(
                {
                    'id': str(message.get('id') or node_id),
                    'timestamp': message.get('create_time'),
                    'role': str(author.get('role', 'unknown')),
                    'content': _message_content(message),
                    'conversation_index': conversation_index,
                }
            )
    return messages


def load_source(path: str | Path) -> dict[str, Any]:
    source = Path(path)
    text = source.read_text(encoding='utf-8')
    try:
        document = json.loads(text)
    except json.JSONDecodeError:
        document = [json.loads(line) for line in text.splitlines() if line.strip()]

    if isinstance(document, dict) and 'messages' in document:
        return {**document, 'messages': list(document['messages'])}
    chatgpt_messages = _chatgpt_export_messages(document)
    if chatgpt_messages:
        return {'messages': chatgpt_messages}
    if isinstance(document, list):
        return {'messages': document}
    if isinstance(document, dict):
        return {'messages': [document]}
    raise ValueError('source must be JSON, JSONL, or a ChatGPT export')


def load_messages(path: str | Path) -> list[dict[str, Any]]:
    return list(load_source(path)['messages'])


def _merkle_root(digests: list[str]) -> str:
    if not digests:
        return sha256_hex(b'')
    level = [bytes.fromhex(value) for value in digests]
    while len(level) > 1:
        if len(level) % 2:
            level.append(level[-1])
        level = [
            hashlib.sha256(level[index] + level[index + 1]).digest()
            for index in range(0, len(level), 2)
        ]
    return level[0].hex()


def _extract_literals(content: str, message_id: str) -> list[dict[str, object]]:
    literals: list[dict[str, object]] = []
    seen: set[tuple[str, str]] = set()
    for literal_type, pattern in LITERAL_PATTERNS.items():
        for match in pattern.finditer(content):
            value = match.group(0).rstrip('.,;:)')
            key = (literal_type, value)
            if key in seen:
                continue
            seen.add(key)
            literals.append(
                {
                    'type': literal_type,
                    'value': value,
                    'source_message_id': message_id,
                    'sha256': sha256_hex(value.encode('utf-8')),
                }
            )
    return literals


def _compile_claim(claim: dict[str, Any], message_id: str, order: int) -> dict[str, object]:
    required = ('subject', 'predicate', 'object')
    missing = [field for field in required if field not in claim]
    if missing:
        raise ValueError(f'claim on message {message_id} is missing {missing}')
    kind = str(claim.get('kind', 'hypothesis')).casefold()
    if kind not in CLAIM_KINDS:
        raise ValueError(f'unsupported claim kind: {kind}')
    confidence = float(claim.get('confidence', 1.0 if kind in {'fact', 'decision'} else 0.5))
    if not 0.0 <= confidence <= 1.0:
        raise ValueError('claim confidence must be between 0 and 1')
    body = {
        'subject': str(claim['subject']),
        'predicate': str(claim['predicate']),
        'object': claim['object'],
        'kind': kind,
        'confidence': confidence,
        'source_message_id': message_id,
        'order': order,
        'supersedes': claim.get('supersedes'),
        'evidence': list(claim.get('evidence', [])),
    }
    claim_id = str(claim.get('id') or 'CLM:' + sha256_hex(
        json.dumps(body, sort_keys=True, ensure_ascii=False).encode('utf-8')
    )[:20])
    return {'id': claim_id, **body}


def compile_capsule(
    messages: list[dict[str, Any]],
    retention_mode: str = 'operational',
    *,
    profile_root: str = 'UNSPECIFIED',
    ontology: dict[str, Any] | None = None,
    validation_suite: list[dict[str, Any]] | None = None,
    decoder: dict[str, Any] | None = None,
    created_utc: str | None = None,
) -> dict[str, object]:
    """Compile messages without inferring unsupported semantic claims."""
    if retention_mode not in RETENTION_MODES:
        raise ValueError(f'unsupported retention mode: {retention_mode}')
    ontology = ontology or {'entities': [], 'schemas': [], 'macros': []}
    decoder = decoder or {
        'codec': 'GM-SEMCODEC-1',
        'ontology': 'UNSPECIFIED',
        'glyph_table': 'G005-G332-V1',
        'braillebyte': 'BB-SEMANTIC-V2',
        'grammar': 'GM-GRAPH-1',
    }

    chunk_store: dict[str, dict[str, object]] = {}
    message_index: list[dict[str, object]] = []
    claims: list[dict[str, object]] = []
    objectives: list[dict[str, object]] = []
    literals: list[dict[str, object]] = []
    source_hashes: list[str] = []
    raw_bytes = 0

    for order, message in enumerate(messages):
        content = _message_content(message)
        raw = content.encode('utf-8')
        raw_bytes += len(raw)
        message_id = str(message.get('id') or f'MSG:{order:08d}')
        source_hash = sha256_hex(raw)
        source_hashes.append(source_hash)
        entry: dict[str, object] = {
            'id': message_id,
            'order': order,
            'speaker': str(message.get('role') or message.get('speaker') or 'unknown'),
            'timestamp': message.get('timestamp'),
            'source_sha256': source_hash,
            'raw_bytes': len(raw),
        }

        if retention_mode != 'operational':
            stored = raw if retention_mode == 'verbatim' else normalize_text(content).encode('utf-8')
            refs: list[str] = []
            for chunk in content_defined_chunks(stored):
                digest = sha256_hex(chunk)
                refs.append(digest)
                if digest not in chunk_store:
                    chunk_store[digest] = {
                        'bytes': len(chunk),
                        'data_base64': base64.b64encode(chunk).decode('ascii'),
                    }
            entry['chunk_refs'] = refs
            entry['stored_sha256'] = sha256_hex(stored)

        for claim in message.get('claims', []):
            claims.append(_compile_claim(dict(claim), message_id, order))
        for objective in message.get('objectives', []):
            value = objective if isinstance(objective, dict) else {'value': str(objective)}
            objectives.append(
                {
                    'id': str(value.get('id') or 'OBJ:' + sha256_hex(str(value).encode())[:20]),
                    'value': str(value.get('value') or value.get('name')),
                    'status': str(value.get('status', 'open')),
                    'source_message_id': message_id,
                    'order': order,
                }
            )
        literals.extend(_extract_literals(content, message_id))
        literals.extend(message.get('literals', []))
        message_index.append(entry)

    deltas = [
        {
            'order': claim['order'],
            'operation': {
                'correction': 'CORRECT',
                'retraction': 'RETRACT',
                'supersession': 'SUPERSEDE',
                'proposal': 'PROPOSE',
                'hypothesis': 'QUALIFY',
            }.get(str(claim['kind']), 'ASSERT'),
            'claim_id': claim['id'],
            'source_message_id': claim['source_message_id'],
        }
        for claim in claims
    ]
    semantic_terms = ['memory', 'knowledge', 'project', 'store', 'validate', 'audit']
    if any(claim['kind'] == 'request' for claim in claims):
        semantic_terms.append('request')

    return {
        'header': {
            'magic': 'GMX1',
            'codec': decoder['codec'],
            'ontology': decoder['ontology'],
            'glyph_table': decoder['glyph_table'],
            'braillebyte': decoder['braillebyte'],
            'grammar': decoder['grammar'],
            'profile_root': profile_root,
            'retention_mode': retention_mode,
            'created_utc': created_utc or datetime.now(timezone.utc).isoformat(),
            'corpus_root': _merkle_root(source_hashes),
        },
        'source_manifest': {
            'message_count': len(messages),
            'raw_content_bytes': raw_bytes,
            'source_hashes': source_hashes,
        },
        'schema_references': list(ontology.get('schemas', [])),
        'world_state': {
            'entities': list(ontology.get('entities', [])),
            'claims': claims,
            'objectives': objectives,
        },
        'macros': list(ontology.get('macros', [])),
        'chronology': deltas,
        'evidence_index': message_index,
        'literal_vault': literals,
        'chunk_store': chunk_store,
        'validation_suite': validation_suite or [],
        'glyph_stream': confirmed_glyph_stream(semantic_terms),
    }


def reconstruct_verbatim(capsule: dict[str, object]) -> list[dict[str, object]]:
    if capsule['header']['retention_mode'] != 'verbatim':
        raise ValueError('exact reconstruction requires a verbatim capsule')
    chunks = capsule['chunk_store']
    reconstructed: list[dict[str, object]] = []
    for message in capsule['evidence_index']:
        raw = b''.join(
            base64.b64decode(chunks[digest]['data_base64'])
            for digest in message['chunk_refs']
        )
        if sha256_hex(raw) != message['source_sha256']:
            raise ValueError(f'provenance failure for {message["id"]}')
        reconstructed.append(
            {
                'id': message['id'],
                'role': message['speaker'],
                'timestamp': message['timestamp'],
                'content': raw.decode('utf-8'),
            }
        )
    return reconstructed
