"""Shared trainer for the small PyTorch world models."""

import json
import os
import random
from pathlib import Path
from typing import Dict, List

import torch
from torch import nn

from common.data import Transition
from common.neural_world_model import NeuralWorldModel


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def evaluate_model(
    model: NeuralWorldModel,
    transitions: List[Transition],
    device: torch.device,
) -> Dict[str, float]:
    model.eval()
    state_ids, action_ids, next_state_ids, rewards, dones = model.make_batch(transitions, device)
    logits, predicted_rewards, done_logits = model(state_ids, action_ids)
    return {
        "examples": len(transitions),
        "next_state_accuracy": float((logits.argmax(dim=-1) == next_state_ids).float().mean().item()),
        "reward_mae": float((predicted_rewards - rewards).abs().mean().item()),
        "done_accuracy": float(((done_logits.sigmoid() >= 0.5) == (dones >= 0.5)).float().mean().item()),
    }


def train_world_model(
    transitions: List[Transition],
    output_path: Path,
    metrics_path: Path,
    epochs: int = 1500,
    learning_rate: float = 3e-3,
    seed: int = 7,
) -> Dict[str, float]:
    set_seed(seed)
    torch.set_num_threads(int(os.environ.get("CHEMR_WM_NUM_THREADS", "1")))
    requested_device = os.environ.get("CHEMR_WM_DEVICE", "cpu")
    if requested_device == "cuda" and not torch.cuda.is_available():
        requested_device = "cpu"
    device = torch.device(requested_device)
    states = [item.state for item in transitions] + [item.next_state for item in transitions]
    actions = [item.action for item in transitions]
    model = NeuralWorldModel(states=states, actions=actions).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    state_ids, action_ids, next_state_ids, rewards, dones = model.make_batch(transitions, device)

    for epoch in range(1, epochs + 1):
        model.train()
        logits, predicted_rewards, done_logits = model(state_ids, action_ids)
        state_loss = nn.functional.cross_entropy(logits, next_state_ids)
        reward_loss = nn.functional.mse_loss(predicted_rewards, rewards)
        done_loss = nn.functional.binary_cross_entropy_with_logits(done_logits, dones)
        loss = state_loss + reward_loss + 0.5 * done_loss
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if epoch == 1 or epoch % 250 == 0 or epoch == epochs:
            print(
                "epoch=%04d loss=%.6f state=%.6f reward=%.6f done=%.6f"
                % (
                    epoch,
                    loss.item(),
                    state_loss.item(),
                    reward_loss.item(),
                    done_loss.item(),
                )
            )

    metrics = evaluate_model(model, transitions, device)
    metrics["device"] = str(device)
    model.save_checkpoint(output_path)
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics
