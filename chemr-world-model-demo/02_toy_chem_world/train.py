"""Fit the toy retrosynthesis neural world model."""

from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from common.data import load_jsonl
from common.train_utils import train_world_model


def main() -> None:
    base = Path(__file__).parent / "artifacts"
    dataset_path = base / "toy_chem_transitions.jsonl"
    if not dataset_path.exists():
        raise SystemExit("Dataset missing. Run: python3 collect_data.py")
    transitions = load_jsonl(dataset_path)
    model_path = base / "toy_chem_world_model.pt"
    metrics_path = base / "train_metrics.json"
    metrics = train_world_model(transitions, model_path, metrics_path)
    print(json.dumps(metrics, indent=2))
    print("model=%s" % model_path)


if __name__ == "__main__":
    main()

