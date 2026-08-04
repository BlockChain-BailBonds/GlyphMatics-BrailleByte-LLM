"""Training and checkpoint utilities for BrailleByteLM."""
from __future__ import annotations

import json
from pathlib import Path
import torch
from torch import Tensor
from .model import BrailleByteLM, ModelConfig
from .tokenizer import BrailleByteTokenizer


def load_corpus(path: Path, tokenizer: BrailleByteTokenizer) -> list[list[int]]:
    sequences = [tokenizer.encode(line.strip()) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not sequences:
        raise ValueError("corpus must contain at least one non-empty line")
    return sequences


def batch_sequences(sequences: list[list[int]], batch_size: int, context: int, device: str) -> tuple[Tensor, Tensor]:
    selected = [sequences[index % len(sequences)] for index in torch.randint(len(sequences), (batch_size,)).tolist()]
    rows = [(row + [0] * (context + 1))[:context + 1] for row in selected]
    return torch.tensor([row[:-1] for row in rows], device=device), torch.tensor([row[1:] for row in rows], device=device)


def train(corpus: Path, output: Path, steps: int = 500, batch_size: int = 16, device: str = "cpu") -> None:
    tokenizer, config = BrailleByteTokenizer(), ModelConfig()
    sequences, model = load_corpus(corpus, tokenizer), BrailleByteLM(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
    model.train()
    for step in range(1, steps + 1):
        inputs, targets = batch_sequences(sequences, batch_size, config.context_length, device)
        _, loss = model(inputs, targets)
        assert loss is not None
        optimizer.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); optimizer.step()
        if step == 1 or step % 100 == 0 or step == steps:
            print(f"step={step} loss={loss.item():.4f}")
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"config": config.to_dict(), "state_dict": model.state_dict()}, output)
    output.with_suffix(".json").write_text(json.dumps({"format": "GlyphMatics BrailleByteLM", "steps": steps, "vocab_size": 256}, indent=2), encoding="utf-8")


def load_checkpoint(path: Path, device: str = "cpu") -> BrailleByteLM:
    payload = torch.load(path, map_location=device, weights_only=True)
    model = BrailleByteLM(ModelConfig(**payload["config"]))
    model.load_state_dict(payload["state_dict"])
    return model.to(device).eval()
