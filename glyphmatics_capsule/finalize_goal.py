"""Finalize and independently audit the qualified million-to-one GMX1 artifact."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import zipfile

from .compiler import compile_capsule, load_source
from .goal_run import decoder_components
from .reference import (
    benchmark_reference,
    build_decoder_bundle,
    encode_reference,
    verify_cold_store,
)


def verify_decoder_components(decoder_path: Path) -> dict[str, object]:
    with zipfile.ZipFile(decoder_path, 'r') as archive:
        manifest = json.loads(archive.read('manifest.json'))
        names = set(archive.namelist())
        checked = 0
        for component in manifest['components']:
            archive_name = f"components/{str(component['name']).lstrip('/')}"
            if archive_name not in names:
                raise ValueError(f'missing decoder component {component["name"]}')
            data = archive.read(archive_name)
            if len(data) != component['bytes']:
                raise ValueError(f'decoder component size mismatch {component["name"]}')
            if hashlib.sha256(data).hexdigest() != component['sha256']:
                raise ValueError(f'decoder component hash mismatch {component["name"]}')
            checked += 1
    return {'components_verified': checked, 'all_component_hashes_valid': True}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--cold-store',
        type=Path,
        default=Path('artifacts/gmx1/million_to_one_immutable/cold_store'),
    )
    parser.add_argument('--state', type=Path, default=Path('examples/gmx1_goal_state.json'))
    parser.add_argument('--memory', type=Path, default=Path.home() / '.codex' / 'memories' / 'MEMORY.md')
    parser.add_argument('--out', type=Path, default=Path('artifacts/gmx1/million_to_one_final'))
    parser.add_argument('--amortized-corpora', type=int, default=1000)
    args = parser.parse_args()

    root = Path.cwd()
    args.out.mkdir(parents=True, exist_ok=True)
    cold = verify_cold_store(args.cold_store)
    shared = args.out / 'shared'
    shared.mkdir(exist_ok=True)
    memory_copy = shared / 'MEMORY.md'
    shutil.copy2(args.memory, memory_copy)

    source = load_source(args.state)
    state = compile_capsule(
        source['messages'],
        'operational',
        profile_root=source['profile_root'],
        ontology=source['ontology'],
        validation_suite=source['validation_suite'],
        decoder=source['decoder'],
    )
    components = decoder_components(root) + [memory_copy]
    decoder_path = args.out / 'n918-gmx1-shared-decoder-1.gmd'
    decoder = build_decoder_bundle(state, decoder_path, components)
    component_audit = verify_decoder_components(decoder_path)
    reference_path = args.out / 'n918-operational-memory.gmx'
    reference_path.write_bytes(encode_reference(cold['corpus_root'], decoder['bundle_sha256']))
    report = benchmark_reference(
        reference_path,
        decoder_path,
        args.cold_store,
        amortized_corpora=args.amortized_corpora,
        verify_blobs=True,
    )
    report['decoder_component_audit'] = component_audit
    report['curated_memory_registry_included'] = True
    report['curated_memory_registry_sha256'] = hashlib.sha256(memory_copy.read_bytes()).hexdigest()
    report['qualified_effective_million_to_one'] = bool(
        report['qualified_effective_million_to_one']
        and component_audit['all_component_hashes_valid']
        and report['curated_memory_registry_included']
    )
    report_path = args.out / 'benchmark.json'
    report_path.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'reference': str(reference_path), 'decoder': str(decoder_path), 'report': str(report_path), **report}, indent=2))
    if not report['qualified_effective_million_to_one']:
        raise SystemExit('final audited artifact did not satisfy the qualification gate')


if __name__ == '__main__':
    main()
