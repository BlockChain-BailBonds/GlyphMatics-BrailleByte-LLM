# Canonical Glyph333 Integration

The canonical GlyphMatics semantic inventory is `G000` through `G332`: 333
semantic glyph IDs. The tokenizer adds `<pad>`, `<bos>`, and `<eos>`, giving a
336-entry model vocabulary. It is copied from the verified local tokenizer as
`data/glyph333/tokenizer.json` and validated by `canonical_glyph333.py`.

The earlier `glyph333_seed.json` is a design proposal only. It must not replace
or renumber canonical `G###` IDs. Any multilingual alias or meaning definition
must map to an existing canonical token after the corresponding `G###` meaning
is confirmed in the official GlyphMatics canon.
