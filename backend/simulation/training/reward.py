"""Landauer-inspired reward function.

The communication_tax_rate is a tunable hyperparameter (Commandment #2):
finding the "Critical Tax Rate" where the cost of silence exceeds
the cost of coordination.
"""

from __future__ import annotations

import torch
import numpy as np


def compute_reward(
    agent_name: str,
    env_reward: float,
    signal_sent: torch.Tensor,
    energy_remaining: float,
    energy_budget: float,
    communication_tax_rate: float = 0.01,
    reached_target: bool = False,
    survival_bonus: float = 0.1,
) -> float:
    """Compute Landauer-inspired reward with communication tax.

    Components:
    - Base environment reward (distance to target)
    - Communication tax: penalizes signal magnitude (Landauer limit)
    - Survival bonus: small reward for staying alive
    - Energy efficiency: scales with remaining energy fraction

    The communication_tax_rate is the key tunable parameter.
    Too low → agents yell forever. Too high → agents go mute.
    """
    # Base reward from environment
    reward = env_reward

    # Communication tax (Landauer limit)
    signal_cost = communication_tax_rate * signal_sent.abs().sum().item()
    reward -= signal_cost

    # Survival bonus (encourages energy conservation)
    energy_fraction = max(energy_remaining / energy_budget, 0.0)
    reward += survival_bonus * energy_fraction

    # Target bonus already included in env_reward

    return reward
