from __future__ import annotations

import argparse
import copy
from pathlib import Path

import numpy as np
import torch
from torch.distributions import Bernoulli

from rl_env import SekiroRLEnv
from sekiro_common import SmallCNN, active_outputs, load_config


class PPOActorCritic(torch.nn.Module):
    def __init__(self, policy: SmallCNN, output_count: int, use_prev_action: bool):
        super().__init__()
        self.policy = policy
        self.use_prev_action = use_prev_action
        value_input = 64 + output_count if use_prev_action else 64
        self.value_head = torch.nn.Sequential(torch.nn.Linear(value_input, 64),
                                              torch.nn.Tanh(),
                                              torch.nn.Linear(64, 1))

    def forward(self, frames: torch.Tensor, previous_action: torch.Tensor | None = None):
        features = self.policy.features(frames).flatten(1)
        if self.use_prev_action:
            if previous_action is None:
                previous_action = torch.zeros(features.shape[0],
                                              self.value_head[0].in_features - features.shape[1],
                                              device=features.device)
            features = torch.cat((features, previous_action), dim=1)
        logits = self.policy.head(features)
        values = self.value_head(features).squeeze(-1)
        return logits, values


def bernoulli_kl(policy_logits: torch.Tensor, reference_logits: torch.Tensor) -> torch.Tensor:
    policy_probability = torch.sigmoid(policy_logits).clamp(1e-6, 1.0 - 1e-6)
    reference_probability = torch.sigmoid(reference_logits).clamp(1e-6, 1.0 - 1e-6)
    return (
        policy_probability * torch.log(policy_probability / reference_probability)
        + (1.0 - policy_probability)
        * torch.log((1.0 - policy_probability) / (1.0 - reference_probability))
    ).sum(dim=-1).mean()


def ppo_update(
    agent: PPOActorCritic,
    reference: SmallCNN,
    optimizer: torch.optim.Optimizer,
    observations: np.ndarray,
    previous_actions: np.ndarray,
    actions: np.ndarray,
    old_log_probabilities: np.ndarray,
    returns: np.ndarray,
    advantages: np.ndarray,
    config: dict,
) -> dict[str, float]:
    device = next(agent.parameters()).device
    frames = torch.as_tensor(observations, dtype=torch.float32, device=device)
    previous = torch.as_tensor(previous_actions, dtype=torch.float32, device=device)
    action_tensor = torch.as_tensor(actions, dtype=torch.float32, device=device)
    old_logp = torch.as_tensor(old_log_probabilities, dtype=torch.float32, device=device)
    return_tensor = torch.as_tensor(returns, dtype=torch.float32, device=device)
    advantage_tensor = torch.as_tensor(advantages, dtype=torch.float32, device=device)
    if len(advantage_tensor) > 1:
        advantage_tensor = (advantage_tensor - advantage_tensor.mean()) / (
            advantage_tensor.std(unbiased=False) + 1e-8
        )

    clip = float(config["clip_epsilon"])
    minibatch_size = min(int(config["minibatch_size"]), len(frames))
    kl_weight = float(config["bc_kl_weight"])
    metrics: dict[str, list[float]] = {"loss": [], "bc_kl": [], "policy_loss": [], "value_loss": []}
    agent.train()
    reference.eval()
    for _ in range(int(config["ppo_epochs"])):
        indices = torch.randperm(len(frames), device=device)
        for start in range(0, len(frames), minibatch_size):
            batch = indices[start:start + minibatch_size]
            logits, values = agent(frames[batch], previous[batch])
            distribution = Bernoulli(logits=logits)
            logp = distribution.log_prob(action_tensor[batch]).sum(dim=-1)
            entropy = distribution.entropy().sum(dim=-1).mean()
            ratio = torch.exp(logp - old_logp[batch])
            unclipped = ratio * advantage_tensor[batch]
            clipped = torch.clamp(ratio, 1.0 - clip, 1.0 + clip) * advantage_tensor[batch]
            policy_loss = -torch.minimum(unclipped, clipped).mean()
            value_loss = torch.nn.functional.mse_loss(values, return_tensor[batch])
            with torch.no_grad():
                reference_logits = reference(frames[batch], previous[batch])
            kl = bernoulli_kl(logits, reference_logits)
            loss = (policy_loss + float(config["value_coefficient"]) * value_loss
                    - float(config["entropy_coefficient"]) * entropy + kl_weight * kl)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(agent.parameters(), 0.5)
            optimizer.step()
            metrics["loss"].append(float(loss.detach().cpu()))
            metrics["bc_kl"].append(float(kl.detach().cpu()))
            metrics["policy_loss"].append(float(policy_loss.detach().cpu()))
            metrics["value_loss"].append(float(value_loss.detach().cpu()))
    return {name: float(np.mean(values)) if values else 0.0 for name, values in metrics.items()}


def episode_returns(rewards: list[float], values: list[float], gamma: float, gae_lambda: float):
    advantages = np.zeros(len(rewards), dtype=np.float32)
    running = 0.0
    next_value = 0.0
    for index in reversed(range(len(rewards))):
        delta = rewards[index] + gamma * next_value - values[index]
        running = delta + gamma * gae_lambda * running
        advantages[index] = running
        next_value = values[index]
    returns = advantages + np.asarray(values, dtype=np.float32)
    return returns, advantages


def main() -> None:
    parser = argparse.ArgumentParser(description="PPO fine-tuning with KL regularization to a BC policy")
    parser.add_argument("--checkpoint", required=True, help="BC checkpoint to initialize policy and reference")
    parser.add_argument("--output-dir", default="checkpoints_rl")
    parser.add_argument("--data-dir", default="data_rl")
    parser.add_argument("--config", default=None)
    parser.add_argument("--episodes", type=int, default=None)
    parser.add_argument("--bc-kl-weight", type=float, default=None)
    parser.add_argument("--resume", default=None, help="Resume from an RL checkpoint")
    args = parser.parse_args()

    config = load_config(args.config)
    rl_config = config.setdefault("rl", {})
    defaults = {
        "episodes": 100, "max_steps_per_episode": 1800, "ppo_epochs": 4,
        "minibatch_size": 64, "learning_rate": 3e-5, "gamma": 0.99,
        "gae_lambda": 0.95, "clip_epsilon": 0.2, "value_coefficient": 0.5,
        "entropy_coefficient": 0.01, "bc_kl_weight": 0.1, "reward_clip": 10.0,
    }
    for key, value in defaults.items():
        rl_config.setdefault(key, value)
    if args.bc_kl_weight is not None:
        rl_config["bc_kl_weight"] = args.bc_kl_weight

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bc_checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    names = active_outputs(config)
    print(f"Active outputs ({len(names)}): {names}")
    if bc_checkpoint.get("active_outputs") != names:
        raise ValueError("BC checkpoint outputs do not match the current active output list")
    stack = int(bc_checkpoint.get("frame_stack", config["training"]["frame_stack"]))
    use_previous = bool(bc_checkpoint.get("use_prev_action", False))
    base_policy = SmallCNN(len(names), stack, use_previous).to(device)
    base_policy.load_state_dict(bc_checkpoint["model"])
    reference = copy.deepcopy(base_policy).to(device).eval()
    for parameter in reference.parameters():
        parameter.requires_grad_(False)
    agent = PPOActorCritic(base_policy, len(names), use_previous).to(device)
    optimizer = torch.optim.Adam(agent.parameters(), lr=float(rl_config["learning_rate"]))

    first_episode = 0
    if args.resume:
        resume_state = torch.load(args.resume, map_location=device, weights_only=False)
        agent.load_state_dict(resume_state["agent"])
        optimizer.load_state_dict(resume_state["optimizer"])
        first_episode = int(resume_state["episode"]) + 1

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    episodes = args.episodes or int(rl_config["episodes"])
    env = SekiroRLEnv(data_dir=args.data_dir, config=config)
    try:
        for episode in range(first_episode, first_episode + episodes):
            observation, _ = env.reset()
            observations, previous_actions, actions = [], [], []
            old_logps, values, rewards = [], [], []
            damage = 0.0
            done = False
            steps = 0
            while not done and steps < int(rl_config["max_steps_per_episode"]):
                frames_tensor = torch.as_tensor(observation, dtype=torch.float32, device=device).unsqueeze(0)
                previous_action = env._previous_action.copy()
                previous_tensor = torch.as_tensor(previous_action, dtype=torch.float32,
                                                  device=device).unsqueeze(0)
                with torch.no_grad():
                    logits, value = agent(frames_tensor, previous_tensor)
                    distribution = Bernoulli(logits=logits)
                    sampled_action = distribution.sample()
                    logp = distribution.log_prob(sampled_action).sum(dim=-1)
                action = sampled_action.squeeze(0).cpu().numpy().astype(np.float32)
                next_observation, reward, terminated, truncated, info = env.step(action)
                observations.append(observation)
                previous_actions.append(previous_action)
                actions.append(action)
                old_logps.append(float(logp.item()))
                values.append(float(value.item()))
                rewards.append(float(reward))
                damage += float(info.get("damage_taken", 0.0))
                observation = next_observation
                done = bool(terminated or truncated)
                steps += 1

            if not done:
                env._done = True
                env.finish_episode("loss", interrupted=True)
            if rewards:
                returns, advantages = episode_returns(
                    rewards, values, float(rl_config["gamma"]), float(rl_config["gae_lambda"])
                )
                update_metrics = ppo_update(
                    agent, reference, optimizer,
                    np.asarray(observations, dtype=np.float32),
                    np.asarray(previous_actions, dtype=np.float32),
                    np.asarray(actions, dtype=np.float32),
                    np.asarray(old_logps, dtype=np.float32),
                    returns, advantages, rl_config,
                )
            else:
                update_metrics = {"loss": 0.0, "bc_kl": 0.0, "policy_loss": 0.0, "value_loss": 0.0}
            total_reward = float(sum(rewards))
            print(
                f"Episode {episode + 1}: reward={total_reward:.3f} "
                f"damage_taken={damage:.2f} steps={steps} "
                f"BC_KL={update_metrics['bc_kl']:.5f}"
            )
            state = {
                "agent": agent.state_dict(),
                "optimizer": optimizer.state_dict(),
                "episode": episode,
                "config": config,
                "active_outputs": names,
                "frame_stack": stack,
                "use_prev_action": use_previous,
                "bc_checkpoint": str(Path(args.checkpoint).resolve()),
                "last_episode_reward": total_reward,
                "last_episode_damage": damage,
            }
            torch.save(state, output_dir / "last.pt")
            torch.save(state, output_dir / f"episode_{episode + 1:04d}.pt")
    finally:
        env.close()


if __name__ == "__main__":
    main()
