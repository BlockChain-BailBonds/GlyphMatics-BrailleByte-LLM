"""Human-origins trainer that mixes persisted loss-feedback examples into each run."""
from __future__ import annotations

from pathlib import Path
from . import creation_training as trainer
from .human_creation_training import ANSWER, PROMPT, passes_human_origins_gate

BASE_BUILD_CORPUS = trainer.build_corpus


def build_with_loss_feedback(path: Path, records: int) -> list[list[int]]:
    sequences = BASE_BUILD_CORPUS(path, records)
    feedback = path.parent / "loss_injected_examples.txt"
    if feedback.exists():
        sequences.extend(trainer.encode(row) for row in feedback.read_text(encoding="utf-8").split("\n\n") if row.strip())
    return sequences


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("training/human_creation_chat"))
    parser.add_argument("--runs", type=int, default=1000)
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--records", type=int, default=12000)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    trainer.PROMPT, trainer.ANSWER = PROMPT, ANSWER
    trainer.passes_creation_gate = passes_human_origins_gate
    trainer.build_corpus = build_with_loss_feedback
    trainer.run_training(args.output, args.runs, args.steps, args.device, args.records)


if __name__ == "__main__":
    main()
