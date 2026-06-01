"""A toy retrosynthesis environment with successful and failed route branches."""

from collections import deque
from dataclasses import dataclass
from typing import Dict, Iterable, List, Tuple


STOCK = {
    "stock_aniline",
    "stock_boronate",
    "stock_acid",
    "stock_amine",
    "stock_halide",
}


@dataclass(frozen=True)
class ReactionRule:
    action: str
    product: str
    precursors: Tuple[str, ...]
    explanation: str


RULES = (
    ReactionRule(
        action="disconnect_target_amide",
        product="target_drug",
        precursors=("advanced_core", "tail_fragment"),
        explanation="Break the target amide bond into an advanced core and a tail fragment.",
    ),
    ReactionRule(
        action="disconnect_target_unstable",
        product="target_drug",
        precursors=("dead_unstable",),
        explanation="A tempting but unstable disconnection that cannot reach available stock.",
    ),
    ReactionRule(
        action="disconnect_core_suzuki",
        product="advanced_core",
        precursors=("aryl_ring", "linker_fragment"),
        explanation="Use a Suzuki-style disconnection to expose two simpler fragments.",
    ),
    ReactionRule(
        action="disconnect_core_wrong",
        product="advanced_core",
        precursors=("dead_protected_core",),
        explanation="A protected intermediate that has no supported deprotection route.",
    ),
    ReactionRule(
        action="disconnect_tail_amide",
        product="tail_fragment",
        precursors=("stock_acid", "stock_amine"),
        explanation="Split the tail into purchasable acid and amine building blocks.",
    ),
    ReactionRule(
        action="disconnect_ring_coupling",
        product="aryl_ring",
        precursors=("stock_aniline", "stock_boronate"),
        explanation="Split the aryl ring into purchasable coupling partners.",
    ),
    ReactionRule(
        action="disconnect_linker_substitution",
        product="linker_fragment",
        precursors=("stock_halide",),
        explanation="Expose a purchasable halide building block.",
    ),
)

ALL_ACTIONS = tuple(rule.action for rule in RULES)
RULE_BY_ACTION: Dict[str, ReactionRule] = {rule.action: rule for rule in RULES}


@dataclass(frozen=True)
class State:
    unresolved: Tuple[str, ...]
    failed: bool = False

    def encode(self) -> str:
        if self.failed:
            return "FAIL"
        if not self.unresolved:
            return "SOLVED"
        return " + ".join(self.unresolved)

    @classmethod
    def decode(cls, value: str) -> "State":
        if value == "FAIL":
            return cls(unresolved=(), failed=True)
        if value == "SOLVED":
            return cls(unresolved=())
        return cls(unresolved=tuple(value.split(" + ")))


class ToyRetrosynthesisEnv:
    start = State(unresolved=("target_drug",))

    def reset(self) -> State:
        return self.start

    def actions(self, _state: State = None) -> Iterable[str]:
        return ALL_ACTIONS

    def is_done(self, state: State) -> bool:
        return state.failed or not state.unresolved

    def is_solved(self, state: State) -> bool:
        return not state.failed and not state.unresolved

    def step(self, state: State, action: str):
        if self.is_done(state):
            return state, 0.0, True
        rule = RULE_BY_ACTION[action]
        if rule.product not in state.unresolved:
            return State(unresolved=(), failed=True), -5.0, True

        unresolved = list(state.unresolved)
        unresolved.remove(rule.product)
        unresolved.extend(item for item in rule.precursors if item not in STOCK)
        next_state = State(unresolved=tuple(sorted(unresolved)))
        if self.is_solved(next_state):
            return next_state, 10.0, True
        return next_state, -0.20, False

    def reachable_states(self) -> List[State]:
        queue = deque([self.start])
        seen = {self.start}
        while queue:
            state = queue.popleft()
            if self.is_done(state):
                continue
            for action in ALL_ACTIONS:
                next_state, _, _ = self.step(state, action)
                if next_state not in seen:
                    seen.add(next_state)
                    queue.append(next_state)
        return sorted(seen, key=lambda item: item.encode())


def format_route(states: List[State], actions: List[str]) -> str:
    lines = []
    for idx, state in enumerate(states):
        if idx < len(actions):
            rule = RULE_BY_ACTION[actions[idx]]
            lines.append(
                "%02d %-38s --%s-->  # %s"
                % (idx, state.encode(), actions[idx], rule.explanation)
            )
        else:
            lines.append("%02d %s" % (idx, state.encode()))
    return "\n".join(lines)

