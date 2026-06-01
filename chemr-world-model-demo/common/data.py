"""JSONL transition utilities shared by both demos."""

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, List


@dataclass(frozen=True)
class Transition:
    state: str
    action: str
    next_state: str
    reward: float
    done: bool


def save_jsonl(path: Path, transitions: Iterable[Transition]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for transition in transitions:
            handle.write(json.dumps(asdict(transition), ensure_ascii=False) + "\n")


def load_jsonl(path: Path) -> List[Transition]:
    with path.open("r", encoding="utf-8") as handle:
        return [Transition(**json.loads(line)) for line in handle if line.strip()]

