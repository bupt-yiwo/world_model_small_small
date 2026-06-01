"""A small KeyDoor environment with explicit state, action, and transition semantics."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Iterable, List, Optional


ACTIONS = ("UP", "DOWN", "LEFT", "RIGHT", "PICKUP", "OPEN")


@dataclass(frozen=True)
class State:
    x: int
    y: int
    has_key: bool
    door_open: bool

    def encode(self) -> str:
        return f"{self.x},{self.y}|key={int(self.has_key)}|door={int(self.door_open)}"

    @classmethod
    def decode(cls, value: str) -> "State":
        position, key_part, door_part = value.split("|")
        x, y = position.split(",")
        return cls(
            x=int(x),
            y=int(y),
            has_key=bool(int(key_part.split("=")[1])),
            door_open=bool(int(door_part.split("=")[1])),
        )


class KeyDoorEnv:
    width = 7
    height = 5
    start = State(x=0, y=2, has_key=False, door_open=False)
    key_pos = (1, 0)
    door_pos = (3, 2)
    goal_pos = (6, 2)
    wall_x = 3

    def reset(self) -> State:
        return self.start

    def actions(self, _state: Optional[State] = None) -> Iterable[str]:
        return ACTIONS

    def is_done(self, state: State) -> bool:
        return (state.x, state.y) == self.goal_pos

    def step(self, state: State, action: str):
        if action not in ACTIONS:
            raise ValueError(f"Unknown action: {action}")
        if self.is_done(state):
            return state, 0.0, True

        next_state = state
        reward = -0.10

        if action == "PICKUP":
            if (state.x, state.y) == self.key_pos and not state.has_key:
                next_state = State(state.x, state.y, True, state.door_open)
                reward = 1.00
            else:
                reward = -0.25
        elif action == "OPEN":
            adjacent_to_door = abs(state.x - self.door_pos[0]) + abs(state.y - self.door_pos[1]) == 1
            if adjacent_to_door and state.has_key and not state.door_open:
                next_state = State(state.x, state.y, state.has_key, True)
                reward = 1.00
            else:
                reward = -0.25
        else:
            dx, dy = {
                "UP": (0, -1),
                "DOWN": (0, 1),
                "LEFT": (-1, 0),
                "RIGHT": (1, 0),
            }[action]
            nx, ny = state.x + dx, state.y + dy
            if self._can_enter(nx, ny, state.door_open):
                next_state = State(nx, ny, state.has_key, state.door_open)
            else:
                reward = -0.25

        done = self.is_done(next_state)
        if done:
            reward = 10.0
        return next_state, reward, done

    def _can_enter(self, x: int, y: int, door_open: bool) -> bool:
        if x < 0 or x >= self.width or y < 0 or y >= self.height:
            return False
        if x == self.wall_x:
            return (x, y) == self.door_pos and door_open
        return True

    def reachable_states(self) -> List[State]:
        queue = deque([self.start])
        seen = {self.start}
        while queue:
            state = queue.popleft()
            for action in ACTIONS:
                next_state, _, _ = self.step(state, action)
                if next_state not in seen:
                    seen.add(next_state)
                    queue.append(next_state)
        return sorted(seen, key=lambda item: item.encode())

    def render(self, state: State) -> str:
        lines = []
        for y in range(self.height):
            row = []
            for x in range(self.width):
                if (x, y) == (state.x, state.y):
                    token = "A"
                elif (x, y) == self.goal_pos:
                    token = "G"
                elif (x, y) == self.key_pos and not state.has_key:
                    token = "K"
                elif (x, y) == self.door_pos:
                    token = "d" if state.door_open else "D"
                elif x == self.wall_x:
                    token = "#"
                else:
                    token = "."
                row.append(token)
            lines.append(" ".join(row))
        return "\n".join(lines)


def ascii_path(states: List[State], actions: List[str]) -> str:
    lines = []
    for idx, state in enumerate(states):
        prefix = f"{idx:02d}"
        suffix = f" --{actions[idx]}-->" if idx < len(actions) else ""
        lines.append(f"{prefix} {state.encode()}{suffix}")
    return "\n".join(lines)
