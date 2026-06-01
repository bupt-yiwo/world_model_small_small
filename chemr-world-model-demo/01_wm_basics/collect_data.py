"""Collect a complete offline transition dataset from the real KeyDoor environment."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from common.data import Transition, save_jsonl
from env import KeyDoorEnv


def main() -> None:
    env = KeyDoorEnv()
    transitions = []
    states = env.reachable_states()
    for state in states:
        for action in env.actions(state):
            next_state, reward, done = env.step(state, action)
            transitions.append(
                Transition(
                    state=state.encode(),
                    action=action,
                    next_state=next_state.encode(),
                    reward=reward,
                    done=done,
                )
            )
    output = Path(__file__).parent / "artifacts" / "keydoor_transitions.jsonl"
    output.parent.mkdir(exist_ok=True)
    save_jsonl(output, transitions)
    print(f"reachable_states={len(states)}")
    print(f"transitions={len(transitions)}")
    print(f"dataset={output}")


if __name__ == "__main__":
    main()
