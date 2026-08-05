# Glyphmatics BrailleByte 30B Architecture Proof

This directory contains the public configuration and meta-device validation
manifest for the native dense Glyphmatics BrailleByte model.

- Trainable parameters: `29,991,836,160`
- Vocabulary: 256 native BrailleByte values
- Context: 8,192 tokens
- Architecture: 64-layer GQA decoder with RoPE, RMSNorm, and SwiGLU
- Meta-device parameter validation: passed

The proof validates architecture shapes and parameter accounting. It does not
claim that trained native 30B weights are included. The manifest reports the
minimum FP32, BF16/FP16, INT8, and INT4 weight-storage requirements.

Rebuild with:

```bash
.venv/bin/python -m braillebyte_llm.build_30b --out proofs/30b-architecture
```
