"""Resumable BrailleByte chat training with a measurable self-explanation gate.

This is intentionally byte-native: every UTF-8 byte remains a BrailleByte cell,
so the v0.1 256-cell transport is preserved while the small semantic dictionary
can grow independently.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import torch
from torch.nn import functional as F

from .model import BrailleByteLM, ModelConfig

BOS, EOS, PAD = 1, 2, 0
PROMPT = "human: how were you created?\nassistant:"
ANSWER = (
    " I was created as the GlyphMatics BrailleByte LLM. I use one eight-dot "
    "Braille cell per byte, a 256-byte vocabulary, and a causal Transformer "
    "trained on structured semantic examples."
)


def encode(text: str, complete: bool = True) -> list[int]:
    values = [BOS] + list(text.encode("utf-8"))
    return values + ([EOS] if complete else [])


def decode(values: list[int]) -> str:
    raw = bytes(value for value in values if value not in (BOS, EOS, PAD))
    return raw.decode("utf-8", errors="replace")


def build_corpus(path: Path, records: int = 12000) -> list[list[int]]:
    """Build a large synthetic curriculum with explicit provenance statements."""
    facts = [
        "GlyphMatics BrailleByte maps each byte to one Unicode eight-dot Braille cell.",
        "BrailleByte has a fixed vocabulary of 256 byte values from 00 through FF.",
        "The language model is a causal Transformer that predicts the next byte.",
        "Training uses semantic examples, checkpoints, snapshots, and chat evaluation.",
        "A checkpoint saves model weights, optimizer state, run number, and metrics.",
        "A snapshot records a completed training run so training can resume safely.",
    ]
    questions = [
        ("what is GlyphMatics BrailleByte?", facts[0]),
        ("how many tokens do you use?", facts[1]),
        ("what kind of model are you?", facts[2]),
        ("why save checkpoints?", facts[4]),
        ("what happens after a run?", facts[5]),
        ("how were you created?", ANSWER.strip()),
    ]
    rows: list[str] = []
    for index in range(records):
        question, answer = questions[index % len(questions)]
        preface = facts[(index * 5 + 1) % len(facts)]
        rows.append(f"context: {preface}\nhuman: {question}\nassistant: {answer}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n\n".join(rows) + "\n", encoding="utf-8")
    return [encode(row) for row in rows]


def batch(records: list[list[int]], size: int, context: int, device: str) -> tuple[torch.Tensor, torch.Tensor]:
    chosen = random.choices(records, k=size)
    inputs = torch.full((size, context), PAD, dtype=torch.long)
    targets = torch.full((size, context), -100, dtype=torch.long)
    for row_index, sequence in enumerate(chosen):
        sequence = sequence[: context + 1]
        width = len(sequence) - 1
        inputs[row_index, :width] = torch.tensor(sequence[:-1])
        targets[row_index, :width] = torch.tensor(sequence[1:])
    return inputs.to(device), targets.to(device)


@torch.inference_mode()
def chat(model: BrailleByteLM, device: str, max_tokens: int = 220) -> str:
    ids = torch.tensor([encode(PROMPT, complete=False)], device=device)
    for _ in range(max_tokens):
        logits, _ = model(ids[:, -model.config.context_length:])
        next_id = int(torch.argmax(logits[0, -1]).item())
        ids = torch.cat((ids, torch.tensor([[next_id]], device=device)), dim=1)
        if next_id == EOS:
            break
    return decode(ids[0].tolist())


def passes_creation_gate(response: str) -> bool:
    lowered = response.casefold()
    required = ("glyphmatics", "braille", "byte", "256", "transformer", "semantic")
    return all(term in lowered for term in required)


def save_snapshot(model: BrailleByteLM, optimizer: torch.optim.Optimizer, output: Path, run: int, history: list[dict[str, object]]) -> Path:
    snapshots = output / "snapshots"
    snapshots.mkdir(parents=True, exist_ok=True)
    destination = snapshots / f"run-{run:03d}.pt"
    payload = {"config": model.config.to_dict(), "state_dict": model.state_dict(), "optimizer": optimizer.state_dict(), "run": run, "history": history}
    torch.save(payload, destination)
    torch.save(payload, output / "latest.pt")
    (output / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    return destination


def run_training(output: Path, runs: int, steps: int, device: str, records: int) -> None:
    corpus = build_corpus(output / "corpus" / "creation_chat_corpus.txt", records)
    config = ModelConfig(context_length=256, d_model=128, n_heads=4, n_layers=4, dropout=0.0)
    model, optimizer, history, start = BrailleByteLM(config).to(device), None, [], 1
    latest = output / "latest.pt"
    if latest.exists():
        saved = torch.load(latest, map_location=device, weights_only=False)
        model = BrailleByteLM(ModelConfig(**saved["config"])).to(device)
        model.load_state_dict(saved["state_dict"])
        start, history = int(saved["run"]) + 1, list(saved["history"])
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
        optimizer.load_state_dict(saved["optimizer"])
    if optimizer is None:
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
    for run in range(start, start + runs):
        model.train()
        for _ in range(steps):
            inputs, targets = batch(corpus, 8, config.context_length, device)
            logits, _ = model(inputs)
            loss = F.cross_entropy(logits.reshape(-1, 256), targets.reshape(-1), ignore_index=-100)
            optimizer.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); optimizer.step()
        model.eval()
        response = chat(model, device)
        passed = passes_creation_gate(response)
        event = {"run": run, "loss": round(float(loss.item()), 5), "passed": passed, "response": response}
        history.append(event)
        snapshot = save_snapshot(model, optimizer, output, run, history)
        print(json.dumps({**event, "snapshot": str(snapshot)}, ensure_ascii=False))
        if passed:
            print("creation gate passed")
            return
    raise SystemExit("creation gate not reached; resume with --runs to continue from latest.pt")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train BrailleByte chat model until it explains its creation")
    parser.add_argument("--output", type=Path, default=Path("training/creation_chat"))
    parser.add_argument("--runs", type=int, default=8, help="new snapshot runs to execute")
    parser.add_argument("--steps", type=int, default=300, help="optimizer steps per run")
    parser.add_argument("--records", type=int, default=12000)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    run_training(args.output, args.runs, args.steps, args.device, args.records)


if __name__ == "__main__":
    main()
