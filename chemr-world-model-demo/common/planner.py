"""Receding-horizon planning with imagined rollouts from a learned neural model."""

from dataclasses import dataclass
from typing import Callable, Iterable, List, Tuple

from common.neural_world_model import NeuralWorldModel


@dataclass(frozen=True)
class ImaginedStep:
    state: str
    action: str
    next_state: str
    reward: float
    probability: float
    done: bool


@dataclass
class Beam:
    state: str
    score: float
    steps: List[ImaginedStep]
    done: bool = False


class ModelPlanner:
    """Beam-search MPC: imagine futures, execute only the first action, then replan."""

    def __init__(
        self,
        model: NeuralWorldModel,
        actions_for_state: Callable[[str], Iterable[str]],
        horizon: int,
        beam_width: int = 128,
        discount: float = 0.98,
        top_k_predictions: int = 1,
    ) -> None:
        self.model = model
        self.actions_for_state = actions_for_state
        self.horizon = horizon
        self.beam_width = beam_width
        self.discount = discount
        self.top_k_predictions = top_k_predictions
        self._prediction_cache = {}

    def _predict(self, state: str, action: str):
        key = (state, action, self.top_k_predictions)
        if key not in self._prediction_cache:
            self._prediction_cache[key] = self.model.predict(
                state,
                action,
                top_k=self.top_k_predictions,
            )
        return self._prediction_cache[key]

    def imagine(self, state: str) -> Beam:
        beams = [Beam(state=state, score=0.0, steps=[])]
        for depth in range(self.horizon):
            expanded: List[Beam] = []
            for beam in beams:
                if beam.done:
                    expanded.append(beam)
                    continue
                for action in self.actions_for_state(beam.state):
                    predictions = self._predict(beam.state, action)
                    for prediction in predictions:
                        step = ImaginedStep(
                            state=beam.state,
                            action=action,
                            next_state=prediction.next_state,
                            reward=prediction.reward,
                            probability=prediction.probability,
                            done=prediction.done,
                        )
                        expanded.append(
                            Beam(
                                state=prediction.next_state,
                                score=beam.score + (self.discount ** depth) * prediction.reward,
                                steps=beam.steps + [step],
                                done=prediction.done,
                            )
                        )
            if not expanded:
                break
            beams = sorted(expanded, key=lambda item: item.score, reverse=True)[: self.beam_width]
        return max(beams, key=lambda item: item.score)

    def choose_action(self, state: str) -> Tuple[str, Beam]:
        best = self.imagine(state)
        if not best.steps:
            actions = list(self.actions_for_state(state))
            if not actions:
                raise RuntimeError("No available action for state: %s" % state)
            return actions[0], best
        return best.steps[0].action, best
