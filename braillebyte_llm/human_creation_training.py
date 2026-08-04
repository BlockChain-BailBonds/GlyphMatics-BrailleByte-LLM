"""Autonomous, evidence-based curriculum for explaining human origins."""
from __future__ import annotations

import argparse
from pathlib import Path

from . import creation_training as trainer

PROMPT = "human: how were humans created?\nassistant:"
ANSWER = (
    " Humans arose through evolution from earlier hominin populations and share "
    "common ancestors with other primates. Genetic variation and natural selection "
    "shaped Homo sapiens over millions of years. Fossils, archaeology, and genetics "
    "provide evidence for this scientific account."
)


def passes_human_origins_gate(response: str) -> bool:
    lowered = response.casefold()
    required = ("evolution", "hominin", "common ancestors", "primates", "natural selection", "fossils", "genetics")
    return all(term in lowered for term in required)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train until the human-origins explanation gate passes")
    parser.add_argument("--output", type=Path, default=Path("training/human_creation_chat"))
    parser.add_argument("--runs", type=int, default=1000)
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--records", type=int, default=12000)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    trainer.PROMPT = PROMPT
    trainer.ANSWER = ANSWER
    trainer.passes_creation_gate = passes_human_origins_gate
    trainer.run_training(args.output, args.runs, args.steps, args.device, args.records)


if __name__ == "__main__":
    main()
