"""Evaluate random actions and world-model planning in the toy chemistry world."""

from pathlib import Path
import json
import random
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from common.neural_world_model import NeuralWorldModel
from common.planner import ModelPlanner
from env import ALL_ACTIONS, RULE_BY_ACTION, State, ToyRetrosynthesisEnv, format_route


def run_episode(env, policy, max_steps=8):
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
        "success": env.is_solved(state),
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


def render_first_level_tree(model, state):
    lines = ["=== First-level counterfactual reaction tree ==="]
    for action in ALL_ACTIONS:
        prediction = model.predict(state.encode(), action, top_k=1)[0]
        lines.append(
            "%-32s -> %-38s reward=%6.2f confidence=%.3f done=%s"
            % (
                action,
                prediction.next_state,
                prediction.reward,
                prediction.probability,
                prediction.done,
            )
        )
    return "\n".join(lines)


def main() -> None:
    random.seed(7)
    env = ToyRetrosynthesisEnv()
    model_path = Path(__file__).parent / "artifacts" / "toy_chem_world_model.pt"
    if not model_path.exists():
        raise SystemExit("Model missing. Run: python3 collect_data.py && python3 train.py")
    model = NeuralWorldModel.load_checkpoint(model_path)
    planner = ModelPlanner(
        model=model,
        actions_for_state=lambda _state: ALL_ACTIONS,
        horizon=5,
        beam_width=256,
        discount=0.98,
    )

    def random_policy(_state):
        return random.choice(ALL_ACTIONS)

    def wm_policy(state):
        action, _ = planner.choose_action(state.encode())
        return action

    random_episodes = [run_episode(env, random_policy) for _ in range(200)]
    wm_episodes = [run_episode(env, wm_policy) for _ in range(50)]
    summaries = [
        summarize("random", random_episodes),
        summarize("world_model_mpc", wm_episodes),
    ]
    print(json.dumps(summaries, indent=2))

    print()
    tree = render_first_level_tree(model, env.reset())
    print(tree)

    example = wm_episodes[0]
    route = format_route(example["states"], example["actions"])
    print("\n=== Selected retrosynthesis route ===")
    print(route)

    state = env.reset()
    _, imagined = planner.choose_action(state.encode())
    print("\n=== First imagined rollout ===")
    print("imagined_score=%.3f" % imagined.score)
    for idx, step in enumerate(imagined.steps):
        print(
            "%02d %s --%s/%.2f--> %s done=%s"
            % (idx, step.state, step.action, step.reward, step.next_state, step.done)
        )

    artifacts = Path(__file__).parent / "artifacts"
    (artifacts / "evaluation.json").write_text(json.dumps(summaries, indent=2), encoding="utf-8")
    (artifacts / "counterfactual_tree.txt").write_text(tree + "\n", encoding="utf-8")
    (artifacts / "selected_route.txt").write_text(route + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

