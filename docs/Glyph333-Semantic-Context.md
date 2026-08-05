# GlyphMatics Semantic Glyph Context

## Contract

One glyph is one stable meaning atom, not a letter, syllable, or opaque word
substitute. Glyphs use the Unicode Private Use Area so their identity stays
single-character and does not borrow a pre-existing cultural meaning. The
seed inventory is a **draft**: 25 approved foundation atoms and 308 reserved
slots, for a fixed eventual capacity of 333.

## Context grammar

Use ordered semantic roles, not word order:

`BEGIN AGENT <actor> ACTION <event> PATIENT <entity> CAUSE <reason> END`

Tense, quantity, place, and certainty are explicit glyphs. A glyph never
changes meaning by language, only its alias does.

## Multilingual normalization

Map aliases to the smallest sequence of canonical atoms. For example, English
`create`, Spanish `crear`, French `créer`, and Chinese `创造` all map to the
single `CREATE` glyph. Named entities and unsupported concepts must be framed
as BrailleByte literals; do not invent a glyph at runtime.

## BrailleByte transport

Glyph IDs are semantic-layer identifiers. Serialize them to BrailleByte using
the literal fallback until the 333-glyph inventory has an explicit compact
binary transport. This preserves every glyph identity and makes the spoken
BrailleByte stream deterministic.

## Approval rule

Before assigning any reserved glyph, record its definition, positive aliases,
exclusions, and at least two multilingual examples. This prevents one glyph
from collapsing incompatible concepts such as `sky`, `afterlife`, and
religious `heaven`.
