"""Build and verify the measured Nine1Eight million-to-one GMX1 run."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from .compiler import compile_capsule, load_source
from .reference import (
    benchmark_reference,
    build_cold_store,
    build_decoder_bundle,
    encode_reference,
)


def decoder_components(root: Path) -> list[Path]:
    components = sorted((root / 'glyphmatics_capsule').glob('*.py'))
    components.extend(
        [
            root / 'braillebyte' / 'codec.py',
            root / 'braillebyte_llm' / 'canonical_glyph333.py',
            root / 'braillebyte_llm' / 'glyph_transport.py',
            root / 'data' / 'dot_dictionary.json',
            root / 'data' / 'glyph333' / 'canonical_g005_g332.json',
        ]
    )
    return [path.relative_to(root) for path in components]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sessions', type=Path, default=Path.home() / '.codex' / 'sessions')
    parser.add_argument('--state', type=Path, default=Path('examples/gmx1_goal_state.json'))
    parser.add_argument('--out', type=Path, default=Path('artifacts/gmx1/million_to_one'))
    parser.add_argument('--amortized-corpora', type=int, default=1000)
    args = parser.parse_args()

    root = Path.cwd()
    output = args.out
    output.mkdir(parents=True, exist_ok=True)
    cold_root = output / 'cold_store'
    cold = build_cold_store(args.sessions, cold_root)

    state_source = load_source(args.state)
    state = compile_capsule(
        state_source['messages'],
        'operational',
        profile_root=state_source['profile_root'],
        ontology=state_source['ontology'],
        validation_suite=state_source['validation_suite'],
        decoder=state_source['decoder'],
    )
    decoder_path = output / 'n918-gmx1-shared-decoder-1.gmd'
    decoder = build_decoder_bundle(
        state,
        decoder_path,
        decoder_components(root),
    )
    reference_path = output / 'n918-operational-memory.gmx'
    reference_path.write_bytes(
        encode_reference(cold['corpus_root'], decoder['bundle_sha256'])
    )
    report = benchmark_reference(
        reference_path,
        decoder_path,
        cold_root,
        amortized_corpora=args.amortized_corpora,
        verify_blobs=True,
    )
    report_path = output / 'benchmark.json'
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
        raise SystemExit('measured run did not satisfy the million-to-one qualification gate')


if __name__ == '__main__':
    main()
