import argparse
import json
import numpy as np
import gymnasium as gym
from dqn import DQNAgent


def resolve_env_id():
    for env_id in ("LunarLander-v2", "LunarLander-v3"):
        try:
            env = gym.make(env_id)
            env.close()
            return env_id
        except Exception:
            continue
    raise RuntimeError("LunarLander environment not available.")


def evaluate(model_path, episodes=100, seed=1000, hidden_dim=128):
    env_id = resolve_env_id()
    env = gym.make(env_id)
    agent = DQNAgent(state_dim=env.observation_space.shape[0], action_dim=env.action_space.n, hidden_dim=hidden_dim)
    agent.load(model_path)

    rewards, lengths, successes = [], [], 0
    for ep in range(episodes):
        state, _ = env.reset(seed=seed + ep)
        total = 0.0
        done = False
        steps = 0
        while not done and steps < 1000:
            action = agent.select_action(state, epsilon=0.0)  # greedy evaluation
            state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            total += reward
            steps += 1
        rewards.append(total)
        lengths.append(steps)
        if total >= 200:
            successes += 1
    env.close()
    return {
        "env_id": env_id,
        "episodes": episodes,
        "greedy_epsilon": 0.0,
        "mean_reward": float(np.mean(rewards)),
        "std_reward": float(np.std(rewards)),
        "min_reward": float(np.min(rewards)),
        "max_reward": float(np.max(rewards)),
        "success_rate": successes / episodes,
        "mean_episode_length": float(np.mean(lengths)),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model-path", default="models/dqn_lunarlander.pt")
    p.add_argument("--episodes", type=int, default=100)
    p.add_argument("--seed", type=int, default=1000)
    p.add_argument("--hidden-dim", type=int, default=128)
    args = p.parse_args()
    res = evaluate(args.model_path, args.episodes, args.seed, args.hidden_dim)
    print(json.dumps(res, indent=2))
