"""A small action-conditioned neural world model for discrete teaching environments."""

from dataclasses import dataclass
import os
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import torch
from torch import nn

from common.data import Transition


@dataclass(frozen=True)
class Prediction:
    next_state: str
    reward: float
    done: bool
    probability: float


class NeuralWorldModel(nn.Module):
    """Learn P(next_state, reward, done | state, action) with a compact MLP."""

    def __init__(
        self,
        states: Iterable[str],
        actions: Iterable[str],
        latent_dim: int = 64,
        hidden_dim: int = 128,
    ) -> None:
        super().__init__()
        self.states = sorted(set(states))
        self.actions = sorted(set(actions))
        self.state_to_id: Dict[str, int] = {value: idx for idx, value in enumerate(self.states)}
        self.action_to_id: Dict[str, int] = {value: idx for idx, value in enumerate(self.actions)}
        self.latent_dim = latent_dim
        self.hidden_dim = hidden_dim

        self.state_encoder = nn.Embedding(len(self.states), latent_dim)
        self.action_encoder = nn.Embedding(len(self.actions), latent_dim)
        self.transition = nn.Sequential(
            nn.Linear(latent_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.next_state_head = nn.Linear(hidden_dim, len(self.states))
        self.reward_head = nn.Linear(hidden_dim, 1)
        self.done_head = nn.Linear(hidden_dim, 1)

    def forward(self, state_ids: torch.Tensor, action_ids: torch.Tensor):
        state_z = self.state_encoder(state_ids)
        action_z = self.action_encoder(action_ids)
        hidden = self.transition(torch.cat([state_z, action_z], dim=-1))
        return (
            self.next_state_head(hidden),
            self.reward_head(hidden).squeeze(-1),
            self.done_head(hidden).squeeze(-1),
        )

    def make_batch(self, transitions: List[Transition], device: torch.device):
        state_ids = torch.tensor(
            [self.state_to_id[item.state] for item in transitions],
            dtype=torch.long,
            device=device,
        )
        action_ids = torch.tensor(
            [self.action_to_id[item.action] for item in transitions],
            dtype=torch.long,
            device=device,
        )
        next_state_ids = torch.tensor(
            [self.state_to_id[item.next_state] for item in transitions],
            dtype=torch.long,
            device=device,
        )
        rewards = torch.tensor(
            [item.reward for item in transitions],
            dtype=torch.float32,
            device=device,
        )
        dones = torch.tensor(
            [float(item.done) for item in transitions],
            dtype=torch.float32,
            device=device,
        )
        return state_ids, action_ids, next_state_ids, rewards, dones

    @torch.no_grad()
    def predict(self, state: str, action: str, top_k: int = 1) -> List[Prediction]:
        if state not in self.state_to_id or action not in self.action_to_id:
            return []
        device = next(self.parameters()).device
        state_ids = torch.tensor([self.state_to_id[state]], device=device)
        action_ids = torch.tensor([self.action_to_id[action]], device=device)
        logits, rewards, done_logits = self.forward(state_ids, action_ids)
        probabilities = logits.softmax(dim=-1)[0]
        values, indices = probabilities.topk(min(top_k, len(self.states)))
        reward = float(rewards[0].item())
        done_probability = float(done_logits.sigmoid()[0].item())
        return [
            Prediction(
                next_state=self.states[int(index.item())],
                reward=reward,
                done=done_probability >= 0.5,
                probability=float(value.item()),
            )
            for value, index in zip(values, indices)
        ]

    def save_checkpoint(self, path: Path) -> None:
        torch.save(
            {
                "states": self.states,
                "actions": self.actions,
                "latent_dim": self.latent_dim,
                "hidden_dim": self.hidden_dim,
                "model_state_dict": self.state_dict(),
            },
            path,
        )

    @classmethod
    def load_checkpoint(
        cls,
        path: Path,
        device: Optional[torch.device] = None,
    ) -> "NeuralWorldModel":
        if device is None:
            requested_device = os.environ.get("CHEMR_WM_DEVICE", "cpu")
            if requested_device == "cuda" and not torch.cuda.is_available():
                requested_device = "cpu"
            device = torch.device(requested_device)
        payload = torch.load(path, map_location=device)
        model = cls(
            states=payload["states"],
            actions=payload["actions"],
            latent_dim=payload["latent_dim"],
            hidden_dim=payload["hidden_dim"],
        )
        model.load_state_dict(payload["model_state_dict"])
        model.to(device)
        model.eval()
        return model
