"""Environment-only sanity test. No PyTorch dependency required."""

from collections import deque

from env import KeyDoorEnv


def main() -> None:
    env = KeyDoorEnv()
    queue = deque([(env.reset(), [])])
    seen = {env.reset()}
    while queue:
        state, actions = queue.popleft()
        if env.is_done(state):
            print("keydoor_smoke_test=PASS")
            print("shortest_steps=%d" % len(actions))
            print("actions=%s" % " -> ".join(actions))
            return
        for action in env.actions(state):
            next_state, _, _ = env.step(state, action)
            if next_state not in seen:
                seen.add(next_state)
                queue.append((next_state, actions + [action]))
    raise SystemExit("keydoor_smoke_test=FAIL")


if __name__ == "__main__":
    main()

