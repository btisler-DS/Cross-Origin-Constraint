"""Simulation engine orchestrator.

Wires together environment, agents, communication buffer, training,
and metrics collection. Runs episodes and epochs, producing metrics
snapshots at each epoch boundary.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable

import torch
import torch.optim as optim
from torch.distributions import Categorical, Normal

from .environment import Environment, EnvironmentConfig
from .comm_buffer import CommBuffer, CommBufferConfig
from .agents import AgentA, AgentB, AgentC
from .training.reinforce import update_agents
from .training.reward import compute_reward
from .metrics.shannon_entropy import compute_per_agent_entropy
from .metrics.mutual_information import compute_pairwise_mi
from .metrics.transfer_entropy import compute_all_pairs_te
from .metrics.zipf_analysis import compute_zipf_per_agent
from .metrics.energy_roi import compute_energy_roi
from .utils.seeding import set_all_seeds


@dataclass
class SimulationConfig:
    seed: int = 42
    num_epochs: int = 100
    episodes_per_epoch: int = 10
    grid_size: int = 20
    num_obstacles: int = 8
    z_layers: int = 8
    max_steps: int = 100
    energy_budget: float = 100.0
    move_cost: float = 1.0
    collision_penalty: float = 5.0
    signal_dim: int = 8
    hidden_dim: int = 64
    learning_rate: float = 1e-3
    gamma: float = 0.99
    communication_tax_rate: float = 0.01
    survival_bonus: float = 0.1


class SimulationEngine:
    """Main simulation orchestrator."""

    def __init__(
        self,
        config: SimulationConfig | None = None,
        epoch_callback: Callable[[dict], None] | None = None,
    ):
        self.config = config or SimulationConfig()
        self.epoch_callback = epoch_callback
        self._paused = False
        self._stopped = False

        # Initialize seeds
        set_all_seeds(self.config.seed)

        # Environment
        env_config = EnvironmentConfig(
            grid_size=self.config.grid_size,
            num_obstacles=self.config.num_obstacles,
            z_layers=self.config.z_layers,
            max_steps=self.config.max_steps,
            energy_budget=self.config.energy_budget,
            move_cost=self.config.move_cost,
            collision_penalty=self.config.collision_penalty,
        )
        self.env = Environment(env_config)

        # Communication buffer
        comm_config = CommBufferConfig(signal_dim=self.config.signal_dim)
        self.comm_buffer = CommBuffer(comm_config)

        # Build agents
        # Agent A obs_dim: 1 (target) + num_obstacles + 2 (other agents)
        obs_dim_a = 1 + self.config.num_obstacles + 2
        self.agent_a = AgentA(
            obs_dim=obs_dim_a,
            signal_dim=self.config.signal_dim,
            hidden_dim=self.config.hidden_dim,
        )

        self.agent_b = AgentB(
            signal_dim=self.config.signal_dim,
            hidden_dim=self.config.hidden_dim,
        )

        # Agent C obs_dim: pairwise distances
        n_entities = 1 + self.config.num_obstacles + 3  # target + obstacles + 3 agents
        obs_dim_c = n_entities * (n_entities - 1) // 2
        self.agent_c = AgentC(
            obs_dim=obs_dim_c,
            signal_dim=self.config.signal_dim,
            hidden_dim=self.config.hidden_dim,
        )

        self.agents = [self.agent_a, self.agent_b, self.agent_c]

        # Optimizers
        self.optimizers = [
            optim.Adam(agent.parameters(), lr=self.config.learning_rate)
            for agent in self.agents
        ]

        # Metrics history
        self.epoch_metrics: list[dict] = []

    def run(self) -> list[dict]:
        """Run the full simulation. Returns list of epoch metrics."""
        for epoch in range(self.config.num_epochs):
            if self._stopped:
                break

            while self._paused:
                time.sleep(0.1)
                if self._stopped:
                    break

            metrics = self._run_epoch(epoch)
            self.epoch_metrics.append(metrics)

            if self.epoch_callback:
                self.epoch_callback(metrics)

        return self.epoch_metrics

    def _run_epoch(self, epoch: int) -> dict:
        """Run one epoch (multiple episodes) and collect metrics."""
        epoch_rewards = {name: 0.0 for name in ["A", "B", "C"]}
        epoch_survivals = 0
        epoch_target_reached = 0
        epoch_steps = 0
        epoch_energy_spent = 0.0

        for agent in self.agents:
            agent.clear_episode()

        last_trajectory = None
        for episode in range(self.config.episodes_per_epoch):
            record_trajectory = (episode == self.config.episodes_per_epoch - 1)
            result = self._run_episode(epoch, record_trajectory=record_trajectory)
            for name in ["A", "B", "C"]:
                epoch_rewards[name] += result["total_rewards"][name]
            epoch_survivals += 1 if result["survived"] else 0
            epoch_target_reached += 1 if result["target_reached"] else 0
            epoch_steps += result["steps"]
            epoch_energy_spent += result["energy_spent"]
            if record_trajectory:
                last_trajectory = result.get("trajectory")

        # Training update
        losses = update_agents(self.agents, self.optimizers, self.config.gamma)

        # Compute signal metrics from comm buffer history (BEFORE reset)
        history = self.comm_buffer.history
        entropy = compute_per_agent_entropy(history)
        mi = compute_pairwise_mi(history)
        te = compute_all_pairs_te(history)
        zipf = compute_zipf_per_agent(history)

        avg_episodes = self.config.episodes_per_epoch
        target_rate = epoch_target_reached / avg_episodes
        avg_energy = epoch_energy_spent / avg_episodes
        roi = compute_energy_roi(target_rate, avg_energy)

        # Clear comm buffer history for next epoch
        self.comm_buffer.reset()

        metrics = {
            "epoch": epoch,
            "avg_reward": {k: v / avg_episodes for k, v in epoch_rewards.items()},
            "survival_rate": epoch_survivals / avg_episodes,
            "target_reached_rate": target_rate,
            "avg_steps": epoch_steps / avg_episodes,
            "avg_energy_spent": avg_energy,
            "losses": losses,
            "entropy": entropy,
            "mutual_information": mi,
            "transfer_entropy": te,
            "zipf": zipf,
            "energy_roi": roi,
            "comm_killed": self.comm_buffer.is_killed,
            "timestamp": time.time(),
            "trajectory": last_trajectory,
        }

        return metrics

    def _run_episode(self, epoch_seed_offset: int, record_trajectory: bool = False) -> dict:
        """Run a single episode and return summary."""
        episode_seed = self.config.seed + epoch_seed_offset
        obs = self.env.reset(seed=episode_seed)

        self.agent_a.reset_hidden()

        total_rewards = {"A": 0.0, "B": 0.0, "C": 0.0}
        done = False

        trajectory = None
        if record_trajectory:
            trajectory = {
                "grid_size": self.env.grid_size,
                "target": self.env.target_pos.tolist(),
                "obstacles": [o.tolist() for o in self.env.obstacles],
                "steps": [],
            }

        while not done:
            # Each agent processes observations and generates signals
            signals = {}
            action_logits = {}

            for agent in self.agents:
                agent_obs = obs[agent.name]
                incoming = self.comm_buffer.receive_all(agent.name)

                signal, logits = agent(agent_obs, incoming)
                signals[agent.name] = signal
                action_logits[agent.name] = logits

            # Store signals in comm buffer
            for name, signal in signals.items():
                self.comm_buffer.send(name, signal)
            self.comm_buffer.record_history()

            # Sample actions and compute log probs
            actions = {}
            for agent in self.agents:
                logits = action_logits[agent.name]
                if agent.name == "C":
                    # Categorical for Agent C
                    dist = Categorical(logits=logits)
                else:
                    # For A and B, use softmax over logits for action selection
                    dist = Categorical(logits=logits)

                action = dist.sample()
                agent.store_outcome(dist.log_prob(action), 0.0)  # reward filled below
                actions[agent.name] = action.item()

            # Environment step
            obs, env_rewards, done, info = self.env.step(actions)

            if trajectory is not None:
                trajectory["steps"].append({
                    "A": self.env.agents_pos["A"].tolist(),
                    "B": self.env.agents_pos["B"].tolist(),
                    "C": self.env.agents_pos["C"].tolist(),
                    "energy": {k: round(v, 1) for k, v in info["energy"].items()},
                })

            # Compute Landauer rewards
            for agent in self.agents:
                reward = compute_reward(
                    agent_name=agent.name,
                    env_reward=env_rewards[agent.name],
                    signal_sent=signals[agent.name],
                    energy_remaining=info["energy"][agent.name],
                    energy_budget=self.config.energy_budget,
                    communication_tax_rate=self.config.communication_tax_rate,
                    reached_target=info["reached_target"][agent.name],
                    survival_bonus=self.config.survival_bonus,
                )
                agent.rewards[-1] = reward
                total_rewards[agent.name] += reward

        result = {
            "total_rewards": total_rewards,
            "survived": info["done_reason"] != "energy_depleted",
            "target_reached": info["done_reason"] == "target_reached",
            "steps": info["step"],
            "energy_spent": self.env.total_energy_spent,
        }
        if trajectory is not None:
            result["trajectory"] = trajectory
        return result

    def pause(self) -> None:
        self._paused = True

    def resume(self) -> None:
        self._paused = False

    def stop(self) -> None:
        self._stopped = True
        self._paused = False

    def kill_communication(self) -> None:
        self.comm_buffer.kill()

    def restore_communication(self) -> None:
        self.comm_buffer.restore()

    @property
    def is_running(self) -> bool:
        return not self._stopped and not self._paused

    def get_agent_weights(self) -> dict[str, dict]:
        """Export all agent state dicts."""
        return {agent.name: agent.state_dict() for agent in self.agents}


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run MARL simulation")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--episodes", type=int, default=5)
    args = parser.parse_args()

    def print_metrics(m: dict) -> None:
        print(
            f"Epoch {m['epoch']:3d} | "
            f"Survival: {m['survival_rate']:.2f} | "
            f"Target: {m['target_reached_rate']:.2f} | "
            f"Reward A: {m['avg_reward']['A']:.3f} | "
            f"Entropy: {list(m['entropy'].values())}"
        )

    config = SimulationConfig(
        seed=args.seed,
        num_epochs=args.epochs,
        episodes_per_epoch=args.episodes,
    )
    engine = SimulationEngine(config=config, epoch_callback=print_metrics)
    engine.run()
    print("Simulation complete.")
