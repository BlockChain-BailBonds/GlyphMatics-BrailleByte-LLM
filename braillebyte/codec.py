from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence
import json
import re

BRAILLE_BASE = 0x2800


@dataclass(frozen=True)
class Token:
    byte: int
    name: str
    kind: str
    meaning: str

    @property
    def braille(self) -> str:
        return chr(BRAILLE_BASE + self.byte)

    @property
    def bits(self) -> str:
        return f"{self.byte:08b}"

    @property
    def dots(self) -> tuple[int, ...]:
        return tuple(i + 1 for i in range(8) if self.byte & (1 << i))


@dataclass(frozen=True)
class EncodingResult:
    source: str
    normalized: str
    bytes_: tuple[int, ...]
    braille: str
    spoken: tuple[str, ...]
    tokens: tuple[Token, ...]


class BrailleByteCodec:
    def __init__(self, dictionary_path: str | Path | None = None, literal_fallback: bool = False) -> None:
        if dictionary_path is None:
            dictionary_path = Path(__file__).resolve().parents[1] / "data" / "dot_dictionary.json"
        with Path(dictionary_path).open("r", encoding="utf-8") as handle:
            data = json.load(handle)

        self.version = str(data["version"])
        self.dot_syllables = {int(k): str(v) for k, v in data["dot_syllables"].items()}
        self.tokens_by_byte = {
            int(item["byte"]): Token(
                byte=int(item["byte"]),
                name=str(item["name"]),
                kind=str(item["kind"]),
                meaning=str(item["meaning"]),
            )
            for item in data["tokens"]
        }
        self.lexicon = {str(k): tuple(int(v) for v in values) for k, values in data["lexicon"].items()}
        self.patterns = {str(k): tuple(int(v) for v in values) for k, values in data["patterns"].items()}
        self._phrases = sorted(self.lexicon, key=lambda p: (-len(p.split()), -len(p)))
        self.literal_fallback = literal_fallback

    @staticmethod
    def normalize(text: str) -> str:
        lowered = text.casefold().strip()
        lowered = re.sub(r"[^\w\s'-]", " ", lowered, flags=re.UNICODE)
        return re.sub(r"\s+", " ", lowered).strip()

    @staticmethod
    def byte_to_braille(value: int) -> str:
        if not 0 <= value <= 255:
            raise ValueError("BrailleByte values must be between 0 and 255")
        return chr(BRAILLE_BASE + value)

    @staticmethod
    def braille_to_byte(cell: str) -> int:
        if len(cell) != 1:
            raise ValueError("Expected exactly one Braille cell")
        value = ord(cell) - BRAILLE_BASE
        if not 0 <= value <= 255:
            raise ValueError(f"Character {cell!r} is not an 8-dot Unicode Braille pattern")
        return value

    def bytes_to_braille(self, values: Iterable[int]) -> str:
        return "".join(self.byte_to_braille(value) for value in values)

    def braille_to_bytes(self, text: str) -> tuple[int, ...]:
        return tuple(self.braille_to_byte(cell) for cell in text if not cell.isspace())

    def speak_byte(self, value: int) -> str:
        dots = [self.dot_syllables[i] for i in range(1, 9) if value & (1 << (i - 1))]
        return "blank" if not dots else "-".join(dots)

    def token_for(self, value: int) -> Token:
        return self.tokens_by_byte.get(value, Token(value, f"BYTE_{value:03d}", "unassigned", "unassigned byte"))

    def encode(self, text: str) -> EncodingResult:
        normalized = self.normalize(text)
        if normalized in self.patterns:
            values = self.patterns[normalized]
        else:
            values = self._encode_lexically(normalized)
        tokens = tuple(self.token_for(value) for value in values)
        return EncodingResult(
            source=text,
            normalized=normalized,
            bytes_=tuple(values),
            braille=self.bytes_to_braille(values),
            spoken=tuple(self.speak_byte(value) for value in values),
            tokens=tokens,
        )

    def _encode_lexically(self, normalized: str) -> tuple[int, ...]:
        words = normalized.split()
        values: list[int] = [1]
        index = 0
        while index < len(words):
            matched = False
            for phrase in self._phrases:
                phrase_words = phrase.split()
                width = len(phrase_words)
                if words[index:index + width] == phrase_words:
                    values.extend(self.lexicon[phrase])
                    index += width
                    matched = True
                    break
            if not matched:
                if self.literal_fallback:
                    literal = words[index].encode("utf-8")
                    if len(literal) > 255:
                        raise ValueError("literal fallback word exceeds 255 UTF-8 bytes")
                    values.extend((240, len(literal), *literal))
                else:
                    values.append(4)
                index += 1
        values.append(2)
        return tuple(values)

    def decode_tokens(self, values: Sequence[int]) -> tuple[Token, ...]:
        return tuple(self.token_for(int(value)) for value in values)

    def decode_literal_words(self, values: Sequence[int]) -> tuple[str, ...]:
        """Recover words framed as ``LITERAL, byte-length, UTF-8 bytes``."""
        words: list[str] = []
        index = 0
        while index < len(values):
            if int(values[index]) != 240:
                index += 1
                continue
            if index + 1 >= len(values):
                raise ValueError("literal marker is missing its byte length")
            width = int(values[index + 1])
            end = index + 2 + width
            if end > len(values):
                raise ValueError("literal marker is truncated")
            words.append(bytes(int(value) for value in values[index + 2:end]).decode("utf-8"))
            index = end
        return tuple(words)

    def explain(self, text: str) -> list[dict[str, object]]:
        result = self.encode(text)
        return [
            {
                "index": index,
                "byte": token.byte,
                "hex": f"0x{token.byte:02X}",
                "bits": token.bits,
                "braille": token.braille,
                "dots": token.dots,
                "spoken": result.spoken[index],
                "name": token.name,
                "kind": token.kind,
                "meaning": token.meaning,
            }
            for index, token in enumerate(result.tokens)
        ]
