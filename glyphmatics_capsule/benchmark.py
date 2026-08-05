"""Honest payload, standalone, amortized, and recovery metrics for GMX1."""
from __future__ import annotations

from typing import Any

from .compiler import reconstruct_verbatim
from .format import encode_capsule


def _check(capsule: dict[str, Any], test: dict[str, Any]) -> bool:
    kind = str(test['type'])
    world = capsule['world_state']
    if kind in {'claim_present', 'claim_absent'}:
        matched = any(
            all(claim.get(field) == test.get(field) for field in ('subject', 'predicate', 'object'))
            for claim in world['claims']
        )
        return matched if kind == 'claim_present' else not matched
    if kind == 'objective_present':
        return any(
            objective['value'] == test['value']
            and (test.get('status') is None or objective['status'] == test['status'])
            for objective in world['objectives']
        )
    if kind == 'literal_present':
        return any(
            literal.get('type') == test['literal_type']
            and literal.get('value') == test['value']
            for literal in capsule['literal_vault']
        )
    if kind == 'operation_present':
        return any(delta['operation'] == test['operation'] for delta in capsule['chronology'])
    if kind == 'source_reachable':
        return any(
            message['source_sha256'] == test['sha256']
            for message in capsule['evidence_index']
        )
    raise ValueError(f'unsupported validation test type: {kind}')


def validate_capsule(capsule: dict[str, Any]) -> dict[str, object]:
    results = []
    for index, test in enumerate(capsule.get('validation_suite', [])):
        passed = _check(capsule, test)
        results.append(
            {
                'id': str(test.get('id', f'TEST:{index:04d}')),
                'type': test['type'],
                'passed': passed,
            }
        )
    passed_count = sum(bool(result['passed']) for result in results)
    return {
        'tests': results,
        'passed': passed_count,
        'total': len(results),
        'recovery_rate': passed_count / len(results) if results else None,
    }


def benchmark_capsule(
    capsule: dict[str, Any],
    *,
    decoder_bytes: int,
    amortized_corpora: int = 1,
) -> dict[str, object]:
    if decoder_bytes < 0 or amortized_corpora < 1:
        raise ValueError('decoder_bytes must be nonnegative and amortized_corpora positive')
    payload_bytes = len(encode_capsule(capsule))
    raw_bytes = int(capsule['source_manifest']['raw_content_bytes'])
    validation = validate_capsule(capsule)
    evidence = capsule['evidence_index']
    provenance_ok = len(evidence) == capsule['source_manifest']['message_count'] and all(
        message.get('source_sha256') for message in evidence
    )
    exact_recovery = False
    if capsule['header']['retention_mode'] == 'verbatim':
        exact_recovery = len(reconstruct_verbatim(capsule)) == len(evidence)

    payload_ratio = raw_bytes / payload_bytes if payload_bytes else float('inf')
    standalone_denominator = payload_bytes + decoder_bytes
    standalone_ratio = raw_bytes / standalone_denominator if standalone_denominator else float('inf')
    amortized_ratio = (
        raw_bytes * amortized_corpora
        / (payload_bytes * amortized_corpora + decoder_bytes)
    )
    header = capsule['header']
    decoder_declared = all(
        header.get(field) not in (None, '', 'UNSPECIFIED')
        for field in ('codec', 'ontology', 'glyph_table', 'braillebyte', 'grammar')
    )
    qualified = (
        header['retention_mode'] == 'operational'
        and payload_ratio >= 1_000_000
        and validation['total'] > 0
        and validation['recovery_rate'] == 1.0
        and provenance_ok
        and decoder_declared
        and decoder_bytes > 0
    )
    return {
        'raw_bytes': raw_bytes,
        'payload_bytes': payload_bytes,
        'decoder_bytes': decoder_bytes,
        'amortized_corpora': amortized_corpora,
        'payload_ratio': payload_ratio,
        'standalone_ratio': standalone_ratio,
        'amortized_ratio': amortized_ratio,
        'exact_recovery': exact_recovery,
        'semantic_and_task_recovery': validation,
        'chronology_entries': len(capsule['chronology']),
        'provenance_recovery': provenance_ok,
        'shared_decoder_declared': decoder_declared,
        'qualified_effective_million_to_one': qualified,
        'claim_scope': (
            'operational capability only' if header['retention_mode'] == 'operational'
            else header['retention_mode']
        ),
    }
