"""Run the measured GMX1 goal using immutable conversation snapshots."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from .compiler import compile_capsule, load_source
from .goal_run import decoder_components
from .immutable_store import build_immutable_cold_store
from .reference import benchmark_reference, build_decoder_bundle, encode_reference


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sessions', type=Path, default=Path.home() / '.codex' / 'sessions')
    parser.add_argument('--state', type=Path, default=Path('examples/gmx1_goal_state.json'))
    parser.add_argument('--out', type=Path, default=Path('artifacts/gmx1/million_to_one_immutable'))
    parser.add_argument('--amortized-corpora', type=int, default=1000)
    args = parser.parse_args()

    root = Path.cwd()
    args.out.mkdir(parents=True, exist_ok=True)
    cold_root = args.out / 'cold_store'
    cold = build_immutable_cold_store(args.sessions, cold_root)
    source = load_source(args.state)
    state = compile_capsule(
        source['messages'],
        'operational',
        profile_root=source['profile_root'],
        ontology=source['ontology'],
        validation_suite=source['validation_suite'],
        decoder=source['decoder'],
    )
    decoder_path = args.out / 'n918-gmx1-shared-decoder-1.gmd'
    decoder = build_decoder_bundle(state, decoder_path, decoder_components(root))
    reference_path = args.out / 'n918-operational-memory.gmx'
    reference_path.write_bytes(encode_reference(cold['corpus_root'], decoder['bundle_sha256']))
    report = benchmark_reference(
        reference_path,
        decoder_path,
        cold_root,
        amortized_corpora=args.amortized_corpora,
        verify_blobs=True,
    )
    report['cold_store_snapshot_semantics'] = cold['snapshot_semantics']
    report_path = args.out / 'benchmark.json'
    report_path.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    result = {
        'reference': str(reference_path),
        'reference_sha256': hashlib.sha256(reference_path.read_bytes()).hexdigest(),
        'decoder': str(decoder_path),
        'cold_store': str(cold_root),
        'report': str(report_path),
        **report,
    }
    print(json.dumps(result, indent=2))
    if not report['qualified_effective_million_to_one']:
        raise SystemExit('immutable run did not satisfy the million-to-one qualification gate')


if __name__ == '__main__':
    main()
