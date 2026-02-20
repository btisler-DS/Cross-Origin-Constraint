"""Abstract base agent interface for the MARL simulation."""

from __future__ import annotations

from abc import ABC, abstractmethod

import torch
import torch.nn as nn


class BaseAgent(ABC, nn.Module):
    """Base class for all agents in the simulation."""

    def __init__(self, name: str, signal_dim: int = 8):
        super().__init__()
        self.name = name
        self.signal_dim = signal_dim
        self.log_probs: list[torch.Tensor] = []
        self.rewards: list[float] = []

    @abstractmethod
    def forward(
        self,
        observation: torch.Tensor,
        incoming_signals: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Process observation and incoming signals.

        Returns:
            signal: Tensor of shape (signal_dim,) to broadcast
            action_or_logits: Action distribution parameters
        """
        ...

    def store_outcome(self, log_prob: torch.Tensor, reward: float) -> None:
        """Store log probability and reward for REINFORCE update."""
        self.log_probs.append(log_prob)
        self.rewards.append(reward)

    def clear_episode(self) -> None:
        """Clear stored log probs and rewards."""
        self.log_probs = []
        self.rewards = []

    def get_signal_dim(self) -> int:
        return self.signal_dim
