from __future__ import annotations

import argparse
from pathlib import Path
import torch
from .tokenizer import BrailleByteTokenizer
from .train import load_checkpoint, train


def main() -> None:
    parser = argparse.ArgumentParser(prog="glyphmatics-braillebyte-llm")
    commands = parser.add_subparsers(dest="command", required=True)
    train_parser = commands.add_parser("train", help="train from one semantic sentence per line")
    train_parser.add_argument("--corpus", type=Path, required=True); train_parser.add_argument("--output", type=Path, default=Path("checkpoints/braillebyte-lm.pt")); train_parser.add_argument("--steps", type=int, default=500); train_parser.add_argument("--device", default="cpu")
    generate_parser = commands.add_parser("generate", help="generate BrailleByte tokens")
    generate_parser.add_argument("prompt"); generate_parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/braillebyte-lm.pt")); generate_parser.add_argument("--tokens", type=int, default=24); generate_parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.command == "train":
        train(args.corpus, args.output, args.steps, device=args.device); return
    tokenizer = BrailleByteTokenizer(); model = load_checkpoint(args.checkpoint, args.device)
    generated = model.generate(torch.tensor([tokenizer.encode(args.prompt)], device=args.device), max_new_tokens=args.tokens)[0].tolist()
    print("bytes:", " ".join(f"{value:02X}" for value in generated)); print("braille:", tokenizer.to_braille(generated)); print("tokens:", " ".join(tokenizer.describe(generated)))


if __name__ == "__main__":
    main()
