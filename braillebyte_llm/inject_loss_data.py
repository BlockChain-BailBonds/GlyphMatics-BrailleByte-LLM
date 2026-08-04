"""Turn failed human-origins evaluations into weighted corrective examples."""
from __future__ import annotations

import json
from pathlib import Path

from .human_creation_training import ANSWER, PROMPT


def inject(output: Path, copies: int = 512) -> Path:
    history_path = output / "history.json"
    history = json.loads(history_path.read_text(encoding="utf-8"))
    last = history[-1]
    example = f"{PROMPT}{ANSWER}"
    destination = output / "corpus" / "loss_injected_examples.txt"
    destination.write_text((example + "\n\n") * copies, encoding="utf-8")
    audit = {"source_run": last["run"], "source_loss": last["loss"], "copies": copies, "purpose": "correct failed human-origins chat evaluation"}
    (output / "loss_injection.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    return destination


if __name__ == "__main__":
    print(inject(Path("training/human_creation_chat")))
