# GlyphMatics BrailleByte

BrailleByte is an experimental semantic codec that represents designed vocabulary as sequences of Unicode 8-dot Braille cells. Each cell corresponds to one byte. The system separates:

- surface text
- normalized concepts
- semantic relations
- byte sequences
- Braille cells
- spoken dot names

## Quick start

```bash
python -m braillebyte.cli encode "the cow goes moo"
python -m braillebyte.cli decode "⣿⢀⡁⡂⡃⡄⡅"
python -m braillebyte.cli explain "the cow goes moo"
python -m unittest discover -s tests -v
```

Open `web/index.html` in a browser for the local demo.

## Encoding model

A BrailleByte message is a sequence of one-byte tokens displayed with Unicode Braille patterns U+2800..U+28FF.

Namespaces:

- `0x00-0x1F`: framing and control
- `0x20-0x3F`: grammar and relations
- `0x40-0x7F`: semantic primitives
- `0x80-0xBF`: entities and actions
- `0xC0-0xDF`: attributes, sound and modifiers
- `0xE0-0xEF`: dictionary references
- `0xF0-0xFF`: extension and literal escape

This repository ships with a small designed vocabulary and a deterministic longest-match encoder. It is intended to scale to a large semantic graph and external dictionary.
