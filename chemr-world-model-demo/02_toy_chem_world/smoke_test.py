"""Environment-only sanity test. No PyTorch dependency required."""

from env import ToyRetrosynthesisEnv, format_route


def main() -> None:
    env = ToyRetrosynthesisEnv()
    correct_actions = [
        "disconnect_target_amide",
        "disconnect_tail_amide",
        "disconnect_core_suzuki",
        "disconnect_ring_coupling",
        "disconnect_linker_substitution",
    ]
    state = env.reset()
    states = [state]
    for action in correct_actions:
        state, _, _ = env.step(state, action)
        states.append(state)
    assert env.is_solved(state), "Expected the supported route to reach SOLVED"

    failed_state, reward, done = env.step(env.reset(), "disconnect_target_unstable")
    assert failed_state.encode() == "dead_unstable"
    failed_state, reward, done = env.step(failed_state, "disconnect_core_suzuki")
    assert failed_state.encode() == "FAIL"
    assert reward == -5.0 and done

    print("toy_chem_smoke_test=PASS")
    print("\n=== Supported route ===")
    print(format_route(states, correct_actions))
    print("\nwrong_branch_terminal=%s" % failed_state.encode())


if __name__ == "__main__":
    main()

