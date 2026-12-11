import argparse
import json
import os
import random
from pathlib import Path

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
import torch

from dqn import DQNAgent


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def resolve_env_id():
    # Brief requires LunarLander-v2; gymnasium >= 1.0 deprecates v2 in favor of v3.
    for env_id in ("LunarLander-v2", "LunarLander-v3"):
        try:
            env = gym.make(env_id)
            env.close()
            return env_id
        except Exception:
            continue
    raise RuntimeError("LunarLander environment not available. Install gymnasium[box2d].")


def moving_average(values, window=50):
    if len(values) < window:
        return []
    return np.convolve(values, np.ones(window) / window, mode="valid").tolist()


def train(args):
    set_seed(args.seed)
    env_id = resolve_env_id()
    env = gym.make(env_id)
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n

    agent = DQNAgent(
        state_dim=state_dim,
        action_dim=action_dim,
        hidden_dim=args.hidden_dim,
        lr=args.lr,
        gamma=args.gamma,
        buffer_size=args.buffer_size,
        batch_size=args.batch_size,
        tau=args.tau,
        device="cpu",
    )

    epsilon = args.eps_start
    rewards_history = []
    success_history = []  # landing success proxy: reward >= 200
    losses = []

    for episode in range(1, args.episodes + 1):
        state, _ = env.reset(seed=args.seed + episode)
        total_reward = 0.0
        done = False
        steps = 0

        while not done and steps < args.max_steps:
            action = agent.select_action(state, epsilon)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            agent.push(state, action, reward, next_state, float(done))
            loss = agent.learn()
            if loss is not None:
                losses.append(loss)

            state = next_state
            total_reward += reward
            steps += 1

        rewards_history.append(total_reward)
        success_history.append(1 if total_reward >= 200 else 0)

        # Epsilon decay
        epsilon = max(args.eps_end, epsilon * args.eps_decay)

        if episode % args.log_every == 0:
            avg = np.mean(rewards_history[-args.log_every:])
            succ = np.mean(success_history[-args.log_every:]) * 100
            print(
                f"Episode {episode:4d} | avg reward ({args.log_every}): {avg:8.2f} | "
                f"success: {succ:5.1f}% | epsilon: {epsilon:.3f} | buffer: {len(agent.buffer)}"
            )

    env.close()

    # Save artifacts
    out_dir = Path(args.out_dir)
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    Path(args.model_path).parent.mkdir(parents=True, exist_ok=True)
    agent.save(args.model_path)

    metrics = {
        "env_id_requested": "LunarLander-v2",
        "env_id_used": env_id,
        "episodes": args.episodes,
        "seed": args.seed,
        "hyperparameters": {
            "hidden_dim": args.hidden_dim,
            "lr": args.lr,
            "gamma": args.gamma,
            "buffer_size": args.buffer_size,
            "batch_size": args.batch_size,
            "tau": args.tau,
            "eps_start": args.eps_start,
            "eps_end": args.eps_end,
            "eps_decay": args.eps_decay,
            "max_steps": args.max_steps,
        },
        "final_avg_reward_50": float(np.mean(rewards_history[-50:])),
        "final_success_rate_50": float(np.mean(success_history[-50:])),
        "best_episode_reward": float(np.max(rewards_history)),
        "rewards": rewards_history,
        "success": success_history,
    }
    with open(out_dir / "training_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    # Plot reward curve
    plt.figure(figsize=(10, 5))
    plt.plot(rewards_history, alpha=0.3, label="Episode reward")
    ma = moving_average(rewards_history, 50)
    if ma:
        plt.plot(range(49, 49 + len(ma)), ma, label="Moving average (50 episodes)")
    plt.axhline(200, color="green", linestyle="--", linewidth=1, label="Solved threshold (200)")
    plt.xlabel("Episode")
    plt.ylabel("Total reward")
    plt.title(f"DQN on {env_id} — Learning Curve")
    plt.legend()
    plt.tight_layout()
    plt.savefig(fig_dir / "learning_curve.png", dpi=160)
    plt.close()

    # Plot success rate
    success_ma = moving_average(success_history, 50)
    if success_ma:
        plt.figure(figsize=(10, 4))
        plt.plot(range(49, 49 + len(success_ma)), [s * 100 for s in success_ma], color="tab:orange")
        plt.xlabel("Episode")
        plt.ylabel("Success rate (%)")
        plt.title("Landing success rate (50-episode moving average)")
        plt.ylim(0, 100)
        plt.tight_layout()
        plt.savefig(fig_dir / "success_rate.png", dpi=160)
        plt.close()

    print(f"\nSaved model to {args.model_path}")
    print(f"Saved metrics/plots to {out_dir}")
    print(f"Final 50-episode avg reward: {metrics['final_avg_reward_50']:.2f}")
    print(f"Final 50-episode success rate: {metrics['final_success_rate_50']*100:.1f}%")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=600)
    parser.add_argument("--max-steps", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--buffer-size", type=int, default=100000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--tau", type=float, default=1e-3)
    parser.add_argument("--eps-start", type=float, default=1.0)
    parser.add_argument("--eps-end", type=float, default=0.01)
    parser.add_argument("--eps-decay", type=float, default=0.995)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--model-path", default="models/dqn_lunarlander.pt")
    parser.add_argument("--out-dir", default="reports")
    args = parser.parse_args()
    train(args)
