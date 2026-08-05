"""Build a public-safe GMX1 proof package without private conversation blobs."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from .compiler import compile_capsule, load_source
from .goal_run import decoder_components
from .reference import (
    benchmark_reference,
    build_decoder_bundle,
    encode_reference,
    verify_cold_store,
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--cold-store',
        type=Path,
        default=Path('artifacts/gmx1/million_to_one_immutable/cold_store'),
    )
    parser.add_argument('--state', type=Path, default=Path('examples/gmx1_goal_state.json'))
    parser.add_argument('--out', type=Path, default=Path('proofs/gmx1-million-to-one'))
    parser.add_argument('--amortized-corpora', type=int, default=1000)
    args = parser.parse_args()

    root = Path.cwd()
    args.out.mkdir(parents=True, exist_ok=True)
    cold = verify_cold_store(args.cold_store)
    source = load_source(args.state)
    state = compile_capsule(
        source['messages'],
        'operational',
        profile_root=source['profile_root'],
        ontology=source['ontology'],
        validation_suite=source['validation_suite'],
        decoder=source['decoder'],
    )

    decoder_path = args.out / 'n918-gmx1-public-decoder-1.gmd'
    decoder = build_decoder_bundle(
        state,
        decoder_path,
        decoder_components(root),
        name='N918-GMX1-PUBLIC-DECODER-1',
    )
    reference_path = args.out / 'n918-operational-memory.gmx'
    reference_path.write_bytes(encode_reference(cold['corpus_root'], decoder['bundle_sha256']))
    report = benchmark_reference(
        reference_path,
        decoder_path,
        args.cold_store,
        amortized_corpora=args.amortized_corpora,
        verify_blobs=True,
    )
    report.update(
        {
            'proof_scope': 'effective operational-memory payload with shared decoder',
            'public_decoder_excludes_private_memory_registry': True,
            'raw_conversation_blobs_published': False,
            'public_reverification_boundary': (
                'The public package verifies capsule/decoder structure, metrics, and commitments. '
                'Full provenance rehashing requires the private cold-store blobs.'
            ),
        }
    )
    report_path = args.out / 'benchmark.public.json'
    report_path.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    commitment = {
        'schema': 'glyphmatics.public-corpus-commitment.v1',
        'corpus_root': cold['corpus_root'],
        'file_count': cold['file_count'],
        'raw_archive_bytes': cold['raw_bytes'],
        'source_paths_redacted': True,
        'per_file_hashes_redacted': True,
        'reason': 'Public proof does not disclose private conversation metadata or content.',
    }
    commitment_path = args.out / 'corpus-commitment.json'
    commitment_path.write_text(json.dumps(commitment, indent=2) + '\n', encoding='utf-8')

    readme = f'''# GMX1 Million-to-One Public Proof\n\nThis directory contains the public-safe proof artifacts for the measured GMX1\noperational-memory run.\n\n## Measured result\n\n- Raw committed archive: `{cold['raw_bytes']}` bytes across `{cold['file_count']}` files\n- Incremental capsule: `{reference_path.stat().st_size}` bytes\n- Payload ratio: `{report['payload_ratio']:.6f}:1`\n- Complete declared decoder: `{report['decoder']['complete_declared_bytes']}` bytes\n- Standalone ratio: `{report['standalone_ratio']:.6f}:1`\n- Amortized ratio at `{args.amortized_corpora}` corpora: `{report['amortized_ratio']:.6f}:1`\n- Recovery tests: `{report['semantic_task_chronology_adversarial_recovery']['passed']}/{report['semantic_task_chronology_adversarial_recovery']['total']}`\n- Qualified effective million-to-one: `{str(report['qualified_effective_million_to_one']).lower()}`\n\n## Files\n\n- `n918-operational-memory.gmx`: 78-byte thin GMX1 capsule\n- `n918-gmx1-public-decoder-1.gmd`: public decoder source/data/state bundle\n- `benchmark.public.json`: full three-ratio and recovery report\n- `corpus-commitment.json`: aggregate Merkle commitment with private paths redacted\n- `checksums.sha256`: hashes for all proof artifacts\n\n## Privacy and claim boundary\n\nThe conversation blobs and private memory registry are intentionally excluded.\nThe public artifacts prove the byte-level capsule format, bind the capsule to the\npublic decoder and aggregate corpus root, expose all ratio accounting, and ship\nthe validation state. Recomputing the cold-store root from original conversations\nrequires authorized access to those private source blobs.\n\nThis is an effective operational-memory payload result, not a claim that 78 bytes\nreconstruct every transcript without the declared decoder and cold store.\n'''
    (args.out / 'README.md').write_text(readme, encoding='utf-8')

    checksum_paths = [reference_path, decoder_path, report_path, commitment_path]
    checksums = ''.join(f'{_sha256(path)}  {path.name}\n' for path in checksum_paths)
    (args.out / 'checksums.sha256').write_text(checksums, encoding='utf-8')
    print(
        json.dumps(
            {
                'output': str(args.out),
                'capsule_bytes': reference_path.stat().st_size,
                'decoder_bytes': decoder_path.stat().st_size,
                'payload_ratio': report['payload_ratio'],
                'qualified': report['qualified_effective_million_to_one'],
            },
            indent=2,
        )
    )


if __name__ == '__main__':
    main()
