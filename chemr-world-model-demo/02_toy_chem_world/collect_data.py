"""Collect all toy retrosynthesis state-action transitions."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from common.data import Transition, save_jsonl
from env import ToyRetrosynthesisEnv


def main() -> None:
    env = ToyRetrosynthesisEnv()
    transitions = []
    states = env.reachable_states()
    for state in states:
        if env.is_done(state):
            continue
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
    output = Path(__file__).parent / "artifacts" / "toy_chem_transitions.jsonl"
    output.parent.mkdir(exist_ok=True)
    save_jsonl(output, transitions)
    print("reachable_states=%d" % len(states))
    print("transitions=%d" % len(transitions))
    print("dataset=%s" % output)


if __name__ == "__main__":
    main()

