"""Build and validate the native Glyphmatics BrailleByte 30B definition."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

from .model_30b import Glyphmatics30BConfig, GlyphmaticsBrailleByte30B

MODEL_NAME = 'Glyphmatics-BrailleByte-30B'


def storage_bytes(parameters: int, bits: int) -> int:
    return (parameters * bits + 7) // 8


def build_manifest(
    validate_meta: bool = True,
) -> tuple[dict[str, object], Glyphmatics30BConfig]:
    config = Glyphmatics30BConfig()
    calculated = config.parameter_count()
    meta_parameters = None
    if validate_meta:
        model = GlyphmaticsBrailleByte30B(config, device='meta')
        meta_parameters = sum(parameter.numel() for parameter in model.parameters())
        if meta_parameters != calculated:
            raise RuntimeError(
                f'parameter accounting mismatch: formula={calculated}, meta={meta_parameters}'
            )

    manifest: dict[str, object] = {
        'model_name': MODEL_NAME,
        'architecture': 'dense decoder-only Transformer, GQA, RoPE, RMSNorm, SwiGLU',
        'status': 'architecture-built; weights require distributed pretraining or distillation',
        'parameters': calculated,
        'parameters_billions_decimal': round(calculated / 1_000_000_000, 9),
        'vocabulary': {
            'size': 256,
            'unit': 'one unsigned byte / one Unicode 8-dot Braille cell',
            'canonical_glyph_transport': 'two cells: 0xE0|page then low byte for G000..G332',
        },
        'minimum_weight_storage_bytes': {
            'fp32': storage_bytes(calculated, 32),
            'bf16_or_fp16': storage_bytes(calculated, 16),
            'int8': storage_bytes(calculated, 8),
            'int4': storage_bytes(calculated, 4),
        },
        'meta_parameter_validation': meta_parameters,
        'created_utc': datetime.now(timezone.utc).isoformat(),
    }
    return manifest, config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', default='artifacts/glyphmatics-braillebyte-30b')
    parser.add_argument('--skip-meta-validation', action='store_true')
    args = parser.parse_args()

    manifest, config = build_manifest(
        validate_meta=not args.skip_meta_validation
    )
    output = Path(args.out)
    output.mkdir(parents=True, exist_ok=True)
    (output / 'config.json').write_text(
        json.dumps(config.to_dict(), indent=2) + '\n', encoding='utf-8'
    )
    (output / 'manifest.json').write_text(
        json.dumps(manifest, indent=2) + '\n', encoding='utf-8'
    )
    print(json.dumps({'output': str(output), **manifest}, indent=2))


if __name__ == '__main__':
    main()
