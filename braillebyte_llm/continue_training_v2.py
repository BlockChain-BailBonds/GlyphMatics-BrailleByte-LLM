"""Fast resumable training runs; evaluation is intentionally separate."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import torch
from torch.nn import functional as F

from .creation_training import batch, encode, save_snapshot
from .model import BrailleByteLM, ModelConfig


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("training/creation_chat"))
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    saved = torch.load(args.output / "latest.pt", map_location=args.device, weights_only=False)
    model = BrailleByteLM(ModelConfig(**saved["config"])).to(args.device)
    model.load_state_dict(saved["state_dict"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
    optimizer.load_state_dict(saved["optimizer"])
    corpus_path = args.output / "corpus" / "creation_chat_corpus.txt"
    records = [encode(row) for row in corpus_path.read_text(encoding="utf-8").split("\n\n") if row.strip()]
    model.train()
    for _ in range(args.steps):
        inputs, targets = batch(records, 8, model.config.context_length, args.device)
        logits, _ = model(inputs)
        loss = F.cross_entropy(logits.reshape(-1, 256), targets.reshape(-1), ignore_index=-100)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
    run, history = int(saved["run"]) + 1, list(saved["history"])
    event = {"run": run, "loss": round(float(loss.item()), 5), "passed": False, "response": "evaluation deferred to chat test"}
    history.append(event)
    snapshot = save_snapshot(model, optimizer, args.output, run, history)
    print(json.dumps({**event, "snapshot": str(snapshot)}))


if __name__ == "__main__":
    main()
