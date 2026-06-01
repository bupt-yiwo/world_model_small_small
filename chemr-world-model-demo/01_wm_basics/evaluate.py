"""Compare random, greedy, and world-model planning policies."""

from pathlib import Path
import json
import random
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from common.planner import ModelPlanner
from common.neural_world_model import NeuralWorldModel
from env import ACTIONS, KeyDoorEnv, State, ascii_path


def random_policy(_state: State) -> str:
    return random.choice(ACTIONS)


def greedy_policy(state: State) -> str:
    gx, gy = KeyDoorEnv.goal_pos
    if state.x < gx:
        return "RIGHT"
    if state.x > gx:
        return "LEFT"
    if state.y < gy:
        return "DOWN"
    if state.y > gy:
        return "UP"
    return "RIGHT"


def run_episode(env, policy, max_steps=40):
    state = env.reset()
    states = [state]
    actions = []
    total_reward = 0.0
    for _ in range(max_steps):
        action = policy(state)
        next_state, reward, done = env.step(state, action)
        actions.append(action)
        states.append(next_state)
        total_reward += reward
        state = next_state
        if done:
            break
    return {
        "success": env.is_done(state),
        "steps": len(actions),
        "reward": round(total_reward, 3),
        "states": states,
        "actions": actions,
    }


def summarize(name, episodes):
    return {
        "policy": name,
        "episodes": len(episodes),
        "success_rate": sum(item["success"] for item in episodes) / len(episodes),
        "mean_steps": sum(item["steps"] for item in episodes) / len(episodes),
        "mean_reward": round(sum(item["reward"] for item in episodes) / len(episodes), 3),
    }


def main() -> None:
    random.seed(7)
    env = KeyDoorEnv()
    model_path = Path(__file__).parent / "artifacts" / "keydoor_world_model.pt"
    if not model_path.exists():
        raise SystemExit("Model missing. Run: python3 collect_data.py && python3 train.py")
    model = NeuralWorldModel.load_checkpoint(model_path)
    planner = ModelPlanner(
        model=model,
        actions_for_state=lambda _state: ACTIONS,
        horizon=18,
        beam_width=512,
        discount=0.98,
    )

    def wm_policy(state: State) -> str:
        action, _ = planner.choose_action(state.encode())
        return action

    random_episodes = [run_episode(env, random_policy) for _ in range(100)]
    greedy_episodes = [run_episode(env, greedy_policy) for _ in range(100)]
    wm_episodes = [run_episode(env, wm_policy) for _ in range(100)]
    summaries = [
        summarize("random", random_episodes),
        summarize("greedy_to_goal", greedy_episodes),
        summarize("world_model_mpc", wm_episodes),
    ]
    print(json.dumps(summaries, indent=2))

    state = env.reset()
    first_action, imagined = planner.choose_action(state.encode())
    print("\n=== First imagined rollout ===")
    print(f"chosen_first_action={first_action}")
    print(f"imagined_score={imagined.score:.3f}")
    for idx, step in enumerate(imagined.steps):
        print(
            f"{idx:02d} {step.state} --{step.action}/{step.reward:.2f}--> "
            f"{step.next_state} done={step.done}"
        )

    example = wm_episodes[0]
    print("\n=== Real rollout under receding-horizon MPC ===")
    print(ascii_path(example["states"], example["actions"]))
    print("\n=== Final grid ===")
    print(env.render(example["states"][-1]))

    artifacts = Path(__file__).parent / "artifacts"
    (artifacts / "evaluation.json").write_text(json.dumps(summaries, indent=2), encoding="utf-8")
    (artifacts / "example_rollout.txt").write_text(
        ascii_path(example["states"], example["actions"]) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
