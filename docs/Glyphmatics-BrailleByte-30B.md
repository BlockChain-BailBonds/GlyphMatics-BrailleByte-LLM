# Glyphmatics BrailleByte 30B

## Build contract

`Glyphmatics-BrailleByte-30B` is a dense decoder-only Transformer with exactly
29,991,836,160 parameters. Its token space is the complete unsigned-byte range:
every model token is one byte and renders as one Unicode 8-dot Braille cell.

The canonical G000..G332 semantic inventory is unchanged. Since 333 meanings
cannot fit into 256 one-cell values, `glyph_transport.py` serializes each glyph
as a page/value pair: E0 carries G000..G255 and E1 carries G256..G332. These are
transport cells, not newly invented semantic glyphs.

Build the validated configuration and compile the approved alias corpus:

```bash
.venv/bin/python -m braillebyte_llm.build_30b
.venv/bin/python -m braillebyte_llm.build_30b_corpus
```

The build writes:

- `artifacts/glyphmatics-braillebyte-30b/config.json`
- `artifacts/glyphmatics-braillebyte-30b/manifest.json`
- `artifacts/glyphmatics-braillebyte-30b/glyph333_train.jsonl`

## Architecture

- 64 decoder layers
- width 6,656
- 52 query heads and 13 key/value heads, head width 128
- SwiGLU width 17,920
- grouped-query attention, RoPE, RMSNorm, tied byte embeddings
- 8,192-token context
- 29,991,836,160 trainable parameters

## Weight and training boundary

The manifest is a real shape-validated build, but it does not claim that random
or trained native weights exist. Minimum raw weight storage is approximately
120 GB FP32, 60 GB BF16, 30 GB INT8, or 15 GB INT4, before runtime metadata and
KV cache. Adam-style full pretraining also needs gradients, master weights,
optimizer state, and activations, so it must use a multi-accelerator FSDP or
ZeRO-3 environment.

The locally cached `nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16`
checkpoint is a complete 30B pretrained teacher candidate (17 weight shards),
not a drop-in native checkpoint: it has a different tokenizer and MoE
architecture. Use it to generate reasoning/response supervision or as a LoRA
teacher, then train/distill the native 256-token student on the compiled byte
records. Do not relabel the teacher weights as native Glyphmatics weights.

The existing `training/glyph333_compression/latest.pt` remains the small pilot
lane. It can validate corpus changes cheaply, but its checkpoint is not shape
compatible with the 30B model.
