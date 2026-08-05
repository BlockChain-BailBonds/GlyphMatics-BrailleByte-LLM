"""Command-line interface for compiling and inspecting GMX1 capsules."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .benchmark import benchmark_capsule
from .compiler import compile_capsule, load_source, reconstruct_verbatim
from .format import read_capsule, write_capsule


def _compile(args: argparse.Namespace) -> None:
    source = load_source(args.source)
    capsule = compile_capsule(
        source['messages'],
        args.mode,
        profile_root=str(source.get('profile_root', 'UNSPECIFIED')),
        ontology=dict(source.get('ontology', {})),
        validation_suite=list(source.get('validation_suite', [])),
        decoder=dict(source.get('decoder', {})) or None,
    )
    payload_bytes = write_capsule(capsule, args.output)
    result: dict[str, object] = {
        'output': str(args.output),
        'retention_mode': args.mode,
        'messages': len(source['messages']),
        'raw_bytes': capsule['source_manifest']['raw_content_bytes'],
        'payload_bytes': payload_bytes,
        'corpus_root': capsule['header']['corpus_root'],
    }
    if args.benchmark:
        result['benchmark'] = benchmark_capsule(
            capsule,
            decoder_bytes=args.decoder_bytes,
            amortized_corpora=args.amortized_corpora,
        )
    print(json.dumps(result, indent=2))


def _inspect(args: argparse.Namespace) -> None:
    capsule = read_capsule(args.capsule)
    summary = {
        'header': capsule['header'],
        'source_manifest': capsule['source_manifest'],
        'claims': len(capsule['world_state']['claims']),
        'objectives': len(capsule['world_state']['objectives']),
        'literals': len(capsule['literal_vault']),
        'unique_chunks': len(capsule['chunk_store']),
        'glyph_stream': capsule['glyph_stream'],
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))


def _benchmark(args: argparse.Namespace) -> None:
    capsule = read_capsule(args.capsule)
    print(
        json.dumps(
            benchmark_capsule(
                capsule,
                decoder_bytes=args.decoder_bytes,
                amortized_corpora=args.amortized_corpora,
            ),
            indent=2,
        )
    )


def _reconstruct(args: argparse.Namespace) -> None:
    messages = reconstruct_verbatim(read_capsule(args.capsule))
    output = Path(args.output)
    output.write_text(json.dumps(messages, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'output': str(output), 'messages': len(messages)}))


def _metrics(parser: argparse.ArgumentParser) -> None:
    parser.add_argument('--decoder-bytes', type=int, required=True)
    parser.add_argument('--amortized-corpora', type=int, default=1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)

    compile_parser = commands.add_parser('compile')
    compile_parser.add_argument('source', type=Path)
    compile_parser.add_argument('output', type=Path)
    compile_parser.add_argument(
        '--mode', choices=('verbatim', 'semantic', 'operational'), default='operational'
    )
    compile_parser.add_argument('--benchmark', action='store_true')
    compile_parser.add_argument('--decoder-bytes', type=int, default=0)
    compile_parser.add_argument('--amortized-corpora', type=int, default=1)
    compile_parser.set_defaults(run=_compile)

    inspect_parser = commands.add_parser('inspect')
    inspect_parser.add_argument('capsule', type=Path)
    inspect_parser.set_defaults(run=_inspect)

    benchmark_parser = commands.add_parser('benchmark')
    benchmark_parser.add_argument('capsule', type=Path)
    _metrics(benchmark_parser)
    benchmark_parser.set_defaults(run=_benchmark)

    reconstruct_parser = commands.add_parser('reconstruct')
    reconstruct_parser.add_argument('capsule', type=Path)
    reconstruct_parser.add_argument('output', type=Path)
    reconstruct_parser.set_defaults(run=_reconstruct)

    args = parser.parse_args()
    args.run(args)


if __name__ == '__main__':
    main()
