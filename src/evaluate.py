"""
Evaluation utilities for trained Atari DQN checkpoints.
Runs near-greedy test episodes and computes return statistics, Q-values, and HNS.
"""

import argparse
import numpy as np
import torch

from src.wrappers import make_atari_env
from src.normalization import compute_human_normalized_score


def evaluate_policy(agent, env, episodes: int = 30, eval_eps: float = 0.01):
    """
    Evaluates policy across `episodes` runs.
    Returns dictionary of evaluation statistics, including sample SEM (ddof=1)
    and empirical discounted clipped returns matching the training Bellman target.
    """
    returns = []
    lengths = []
    avg_q_per_ep = []
    avg_mc_per_ep = []
    gamma = getattr(agent, "gamma", 0.99)

    for ep in range(episodes):
        obs, _ = env.reset(seed=1000 + ep)
        done = False
        ep_return = 0.0
        ep_len = 0
        ep_q_vals = []
        ep_clip_rewards = []
        ep_life_dones = []
        lives_before = env.unwrapped.ale.lives() if hasattr(env.unwrapped, "ale") else 0

        while not done:
            action = agent.select_action(obs, eval_mode=True, eval_eps=eval_eps)

            # Record Q-value for chosen action
            obs_t = torch.as_tensor(obs, dtype=torch.float32, device=agent.device).unsqueeze(0)
            with torch.no_grad():
                q_vals = agent.online_net(obs_t)
                ep_q_vals.append(q_vals[0, action].item())

            obs, reward, terminated, truncated, _ = env.step(action)
            ep_return += reward
            ep_len += 1
            done = terminated or truncated

            lives_after = env.unwrapped.ale.lives() if hasattr(env.unwrapped, "ale") else 0
            life_lost = 0 < lives_after < lives_before
            lives_before = lives_after

            ep_clip_rewards.append(float(np.sign(reward)))
            ep_life_dones.append(done or life_lost)

        # Compute empirical discounted clipped return (matching training EpisodicLife + ClipReward)
        ep_mc_vals = []
        g = 0.0
        for r_c, ld in zip(reversed(ep_clip_rewards), reversed(ep_life_dones)):
            g = r_c if ld else (r_c + gamma * g)
            ep_mc_vals.append(g)

        returns.append(ep_return)
        lengths.append(ep_len)
        avg_q_per_ep.append(np.mean(ep_q_vals) if ep_q_vals else 0.0)
        avg_mc_per_ep.append(np.mean(ep_mc_vals) if ep_mc_vals else 0.0)

    returns = np.array(returns, dtype=np.float64)
    lengths = np.array(lengths, dtype=np.float64)
    avg_q_per_ep = np.array(avg_q_per_ep, dtype=np.float64)
    avg_mc_per_ep = np.array(avg_mc_per_ep, dtype=np.float64)

    ddof = 1 if episodes > 1 else 0
    std_ret = float(np.std(returns, ddof=ddof))
    mean_eval_q = float(np.mean(avg_q_per_ep))
    mean_eval_mc = float(np.mean(avg_mc_per_ep))

    stats = {
        "mean_return": float(np.mean(returns)),
        "median_return": float(np.median(returns)),
        "std_return": std_ret,
        "sem_return": float(std_ret / np.sqrt(episodes)),
        "min_return": float(np.min(returns)),
        "max_return": float(np.max(returns)),
        "mean_length": float(np.mean(lengths)),
        "mean_eval_q": mean_eval_q,
        "mean_eval_mc_return": mean_eval_mc,
        "mean_q_bias": float(mean_eval_q - mean_eval_mc),
        "raw_returns": returns.tolist(),
        "episodes": episodes
    }
    return stats


def main():
    parser = argparse.ArgumentParser(description="Evaluate a trained DQN checkpoint.")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to .pt model checkpoint")
    parser.add_argument("--env_id", type=str, default="ALE/Pong-v5", help="Gymnasium environment id")
    parser.add_argument("--episodes", type=int, default=30, help="Number of test episodes")
    parser.add_argument("--eval_eps", type=float, default=0.01, help="Epsilon for near-greedy policy")
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()

    # Load checkpoint
    ckpt = torch.load(args.checkpoint, map_location=args.device)
    algo = ckpt.get("algo", "vanilla_dqn")

    eval_env = make_atari_env(args.env_id, is_eval=True)
    num_actions = eval_env.action_space.n

    from src.agent import DQNAgent
    agent = DQNAgent(algo=algo, num_actions=num_actions, device=args.device)
    agent.load(args.checkpoint)

    print(f"Evaluating {algo} on {args.env_id} over {args.episodes} episodes (eps={args.eval_eps})...")
    stats = evaluate_policy(agent, eval_env, episodes=args.episodes, eval_eps=args.eval_eps)
    hns = compute_human_normalized_score(args.env_id, stats["mean_return"])

    print("\n--- Evaluation Results ---")
    print(f"Mean Return:        {stats['mean_return']:.2f} +/- {stats['sem_return']:.2f}")
    print(f"Median Return:      {stats['median_return']:.2f}")
    print(f"Min / Max Return:   {stats['min_return']:.2f} / {stats['max_return']:.2f}")
    print(f"Mean Episode Steps: {stats['mean_length']:.1f}")
    print(f"Mean Predicted Q:   {stats['mean_eval_q']:.2f}")
    print(f"Human-Norm Score:   {hns * 100:.2f}%")


if __name__ == "__main__":
    main()

