# GMX1 Million-to-One Semantic Capsules

GMX1 implements the executable foundation of the GlyphMatics semantic
compilation design. It measures capability retained per stored byte and does
not equate semantic reconstruction with verbatim recovery.

## Implemented now

- JSON, JSONL, and ChatGPT-export ingestion
- per-message SHA-256 provenance and a corpus Merkle root
- semantics-safe normalization that preserves fenced code
- deterministic content-defined chunking and exact deduplication
- explicit claim kinds, confidence, evidence, and supersession links
- timestamped graph operations (`ASSERT`, `PROPOSE`, `QUALIFY`, `CORRECT`,
  `RETRACT`, and `SUPERSEDE`)
- entity, schema, macro, objective, literal, and validation sections
- exact protected URI, hash, date, and path channels
- verbatim, semantic, and operational retention modes
- checksummed and compressed `GMX1` binary containers
- canonical G005-G332 lookup with two-cell BrailleByte transport
- payload, standalone, and amortized ratio reports
- preregistered semantic/task recovery tests
- a hard qualification gate for a 1,000,000:1 effective claim

The compiler never guesses facts from prose. Claims and objectives must be
provided as structured annotations or produced by a separately validated
semantic extractor. Unannotated text retains hashes in operational mode,
normalized chunks in semantic mode, and exact bytes in verbatim mode.

## Source document

```json
{
  "profile_root": "PERSON:MATTHEW_BLAKE_WARD",
  "decoder": {
    "codec": "GM-SEMCODEC-1",
    "ontology": "N918-ONTOLOGY-1",
    "glyph_table": "G005-G332-V1",
    "braillebyte": "BB-SEMANTIC-V2",
    "grammar": "GM-GRAPH-1"
  },
  "ontology": {
    "entities": [],
    "schemas": [],
    "macros": []
  },
  "messages": [
    {
      "id": "MSG:0001",
      "timestamp": "2026-08-05",
      "role": "user",
      "content": "...",
      "claims": [
        {
          "subject": "N918:GLYPHMATICS",
          "predicate": "TARGET_RATIO",
          "object": "1000000:1",
          "kind": "proposal",
          "confidence": 1.0,
          "evidence": []
        }
      ],
      "objectives": []
    }
  ],
  "validation_suite": []
}
```

Supported claim kinds are `fact`, `hypothesis`, `request`, `proposal`,
`decision`, `correction`, `retraction`, and `supersession`. A missing kind
defaults conservatively to `hypothesis`, not `fact`.

## Commands

Compile all three retention tiers:

```bash
.venv/bin/python -m glyphmatics_capsule compile source.json archive.gmx --mode verbatim
.venv/bin/python -m glyphmatics_capsule compile source.json semantic.gmx --mode semantic
.venv/bin/python -m glyphmatics_capsule compile source.json operational.gmx --mode operational
```

Inspect and benchmark a capsule while declaring the complete shared decoder
cost:

```bash
.venv/bin/python -m glyphmatics_capsule inspect operational.gmx
.venv/bin/python -m glyphmatics_capsule benchmark operational.gmx \
  --decoder-bytes 62914560 \
  --amortized-corpora 1000
```

Reconstruct exact message contents from a verbatim capsule:

```bash
.venv/bin/python -m glyphmatics_capsule reconstruct archive.gmx reconstructed.json
```

## Ratio contract

The benchmark always reports:

```text
payload ratio    = raw content bytes / GMX1 payload bytes
standalone ratio = raw content bytes / (payload + complete decoder)
amortized ratio  = total raw corpora / (all payloads + shared decoder)
```

`qualified_effective_million_to_one` becomes true only when every condition is
met:

1. retention mode is operational;
2. measured payload ratio is at least 1,000,000:1;
3. at least one preregistered recovery test exists;
4. every recovery test passes;
5. message provenance is complete;
6. all shared decoder components are named;
7. a nonzero decoder byte cost is declared.

The flag does not claim verbatim recovery. Verbatim recovery is reported
separately and is only true for a verified verbatim capsule.

## Canonical glyph boundary

GMX1 grammar operations are not silently assigned new G-IDs. The serializer
looks up confirmed meanings in `canonical_g005_g332.json` and emits only those
IDs through the existing two-cell BrailleByte transport. Structural operations
without a confirmed canonical meaning remain versioned GM-GRAPH-1 grammar
instructions until the official table defines them.

## Remaining work before a credible million-to-one result

- import the full authorized conversation archive;
- add evidence-scored entity/event/claim extraction;
- implement fuzzy structural deduplication and parameterized template mining;
- build revision-aware world-state reducers;
- learn macros only when their decoder addition reduces total MDL cost;
- add predictive delta and procedural reconstruction programs;
- preregister a much larger adversarial recovery suite;
- measure decoder distribution size and retrieval latency;
- keep the content-addressed verbatim cold store available.

The current implementation is a tested Stage 1/2 foundation. It does not claim
that the million-to-one target has already been achieved.
