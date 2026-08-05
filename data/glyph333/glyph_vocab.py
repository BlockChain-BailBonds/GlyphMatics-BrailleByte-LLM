# 333 canonical glyph tokens
GLYPHS = [f"G{str(i).zfill(3)}" for i in range(333)]

# optional: attach semantics (roles/ops/languages)
META = {
    "G000": {"role": "agent"},
    "G001": {"role": "model"},
    "G002": {"role": "weights"},
    "G003": {"role": "parameters"},
    "G004": {"role": "tokens"},
    # ... fill out deterministically up to G332
}

ID = {g:i for i,g in enumerate(GLYPHS)}
INV = {i:g for g,i in ID.items()}
