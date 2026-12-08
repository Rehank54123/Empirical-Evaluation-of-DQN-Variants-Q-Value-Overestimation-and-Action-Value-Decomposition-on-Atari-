"""
Plotting utilities for Atari DQN variant experiments.
Generates learning curves, Q-value trajectories, training reward trends,
evaluation score distributions, HNS comparisons, preprocessing visuals,
network architecture diagrams, and qualitative gameplay / dueling analyses.
"""

import os
import glob
import json
import shutil
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import matplotlib.patches as mpatches

plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10.5,
    "axes.labelsize": 11,
    "axes.titlesize": 11.5,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "legend.fontsize": 9.5,
    "figure.titlesize": 13,
    "lines.linewidth": 2.0,
    "axes.edgecolor": "#444444",
    "axes.linewidth": 0.8,
})

GAMES = ["pong", "spaceinvaders", "mspacman", "seaquest"]
GAME_TITLES = {
    "pong": "(a) Pong",
    "spaceinvaders": "(b) Space Invaders",
    "mspacman": "(c) Ms. Pacman",
    "seaquest": "(d) Seaquest",
}
GAME_ENV_IDS = {
    "pong": "ALE/Pong-v5",
    "spaceinvaders": "ALE/SpaceInvaders-v5",
    "mspacman": "ALE/MsPacman-v5",
    "seaquest": "ALE/Seaquest-v5",
}
ALGOS = ["vanilla_dqn", "double_dqn", "dueling_dqn"]
ALGO_LABELS = {
    "vanilla_dqn": "Vanilla DQN",
    "double_dqn": "Double DQN",
    "dueling_dqn": "Dueling DQN",
}
ALGO_COLORS = {
    "vanilla_dqn": "#c0392b",
    "double_dqn": "#2471a3",
    "dueling_dqn": "#1e8449",
}
ALGO_STYLES = {
    "vanilla_dqn": ("-", "o"),
    "double_dqn": ("--", "s"),
    "dueling_dqn": ("-.", "^"),
}


def format_k_ticks(x, _pos=None):
    if x >= 1000:
        return f"{int(x / 1000)}k"
    return "0" if x == 0 else f"{int(x)}"


def _sync_to_report(output_path: str):
    report_fig = os.path.join("report", "figures", os.path.basename(output_path))
    if os.path.isdir(os.path.dirname(report_fig)):
        shutil.copy(output_path, report_fig)


def load_runs_data(runs_dir: str = "runs"):
    runs = []
    pattern = os.path.join(runs_dir, "**", "metrics.json")
    for fpath in sorted(glob.glob(pattern, recursive=True)):
        with open(fpath, "r") as f:
            runs.append(json.load(f))
    return runs


def plot_learning_curves(runs_data, output_path: str = "figures/learning_curves.png"):
    """Plot periodic evaluation return curves (+/- 1 SEM) across all four games."""
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.6))
    axes = axes.flatten()

    for idx, game in enumerate(GAMES):
        ax = axes[idx]
        ax.set_title(GAME_TITLES[game], fontweight="bold")
        ax.set_ylabel("Mean Episodic Return")
        ax.set_xlabel("Environment Steps")
        ax.xaxis.set_major_formatter(ticker.FuncFormatter(format_k_ticks))

        max_step = 0
        for algo in ALGOS:
            matching = [r for r in runs_data if r.get("game") == game and r.get("algo") == algo]
            if not matching:
                continue
            evals = matching[0].get("evaluations", [])
            if not evals:
                continue
            steps = np.array([e["step"] for e in evals])
            means = np.array([e["mean_return"] for e in evals])
            sems = np.array([e.get("sem_return", 0.0) for e in evals])
            max_step = max(max_step, int(steps.max()))

            ls, mk = ALGO_STYLES[algo]
            ax.plot(
                steps, means,
                label=ALGO_LABELS[algo],
                color=ALGO_COLORS[algo],
                linestyle=ls, marker=mk, markersize=5.5,
            )
            ax.fill_between(
                steps, means - sems, means + sems,
                color=ALGO_COLORS[algo], alpha=0.14,
            )

        ax.axvline(150_000, color="#7f8c8d", linestyle=":", linewidth=1.1, alpha=0.8)
        if max_step > 0:
            ax.set_xlim(40_000, max_step + 10_000)
            ax.set_xticks([50_000, 100_000, 150_000, 200_000, 250_000])
        ax.legend(loc="best", framealpha=0.92)

    plt.tight_layout(pad=1.6)
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    _sync_to_report(output_path)
    print(f"Saved {output_path}")


def plot_q_value_overestimation(runs_data, output_path: str = "figures/q_overestimation_curves.png"):
    """Plot average predicted max-Q on fixed probe states across training steps (RQ1)."""
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.6))
    axes = axes.flatten()

    for idx, game in enumerate(GAMES):
        ax = axes[idx]
        ax.set_title(GAME_TITLES[game], fontweight="bold")
        ax.set_ylabel("Mean Fixed-Probe Max Q-Value")
        ax.set_xlabel("Environment Steps")
        ax.xaxis.set_major_formatter(ticker.FuncFormatter(format_k_ticks))

        max_step = 0
        for algo in ALGOS:
            matching = [r for r in runs_data if r.get("game") == game and r.get("algo") == algo]
            if not matching:
                continue
            tracks = matching[0].get("q_bias_tracking", [])
            if not tracks:
                continue
            steps = np.array([t["step"] for t in tracks])
            q_vals = np.array([t["avg_q"] for t in tracks])
            max_step = max(max_step, int(steps.max()))

            ls, mk = ALGO_STYLES[algo]
            ax.plot(
                steps, q_vals,
                label=ALGO_LABELS[algo],
                color=ALGO_COLORS[algo],
                linestyle=ls, marker=mk, markersize=5.5,
            )

        ax.axvline(150_000, color="#7f8c8d", linestyle=":", linewidth=1.1, alpha=0.8)
        if max_step > 0:
            ax.set_xlim(40_000, max_step + 10_000)
            ax.set_xticks([50_000, 100_000, 150_000, 200_000, 250_000])
        ax.legend(loc="best", framealpha=0.92)

    plt.tight_layout(pad=1.6)
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    _sync_to_report(output_path)
    print(f"Saved {output_path}")


def plot_training_progression(runs_data, output_path: str = "figures/training_progression.png"):
    """Plot smoothed clipped training episode returns over environment steps."""
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.6))
    axes = axes.flatten()

    for idx, game in enumerate(GAMES):
        ax = axes[idx]
        ax.set_title(GAME_TITLES[game], fontweight="bold")
        ax.set_ylabel("Smoothed Clipped Episode Return")
        ax.set_xlabel("Environment Steps")
        ax.xaxis.set_major_formatter(ticker.FuncFormatter(format_k_ticks))

        for algo in ALGOS:
            matching = [r for r in runs_data if r.get("game") == game and r.get("algo") == algo]
            if not matching:
                continue
            eps = matching[0].get("train_episodes", [])
            if len(eps) < 20:
                continue
            steps = np.array([e["step"] for e in eps])
            rews = np.array([e["reward"] for e in eps], dtype=np.float64)
            window = max(15, len(rews) // 35)
            kernel = np.ones(window) / window
            smooth = np.convolve(rews, kernel, mode="valid")
            smooth_steps = steps[window - 1:]

            ls, _ = ALGO_STYLES[algo]
            ax.plot(
                smooth_steps, smooth,
                label=ALGO_LABELS[algo],
                color=ALGO_COLORS[algo],
                linestyle=ls, linewidth=1.9,
            )

        ax.axvline(150_000, color="#7f8c8d", linestyle=":", linewidth=1.2, label=r"$\epsilon$ floor (150k)")
        ax.set_xlim(0, 255_000)
        ax.set_xticks([0, 50_000, 100_000, 150_000, 200_000, 250_000])
        ax.legend(loc="best", framealpha=0.92, fontsize=8.8)

    plt.tight_layout(pad=1.6)
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    _sync_to_report(output_path)
    print(f"Saved {output_path}")


def plot_eval_distributions(runs_data, output_path: str = "figures/eval_distribution.png"):
    """Plot 30-episode final test return distributions across variants and games."""
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.2))
    axes = axes.flatten()

    for idx, game in enumerate(GAMES):
        ax = axes[idx]
        ax.set_title(GAME_TITLES[game], fontweight="bold")
        ax.set_ylabel("Episode Return (30 Test Episodes)")

        data_list = []
        labels = []
        colors = []
        for algo in ALGOS:
            matching = [r for r in runs_data if r.get("game") == game and r.get("algo") == algo]
            if not matching:
                continue
            raw = matching[0]["evaluations"][-1].get("raw_returns", [])
            if raw:
                data_list.append(raw)
                labels.append(ALGO_LABELS[algo])
                colors.append(ALGO_COLORS[algo])

        bp = ax.boxplot(
            data_list,
            tick_labels=labels,
            patch_artist=True,
            widths=0.45,
            showmeans=True,
            meanprops=dict(marker="D", markerfacecolor="white", markeredgecolor="black", markersize=5.5),
            medianprops=dict(color="black", linewidth=1.5),
        )
        for patch, color in zip(bp["boxes"], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.55)

        rng = np.random.default_rng(42)
        for i, (vals, color) in enumerate(zip(data_list, colors), start=1):
            jitter = rng.normal(0, 0.05, size=len(vals))
            ax.scatter(np.full(len(vals), i) + jitter, vals, color=color, alpha=0.55, s=16, zorder=3)

    plt.tight_layout(pad=1.6)
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    _sync_to_report(output_path)
    print(f"Saved {output_path}")


def plot_human_normalized_comparison(results_dict: dict, output_path: str = "figures/hns_comparison.png"):
    """Bar chart comparing final Human-Normalized Scores (%) across all four games."""
    game_labels = ["Pong", "Space Invaders", "Ms. Pacman", "Seaquest"]
    x = np.arange(len(GAMES))
    width = 0.25

    fig, ax = plt.subplots(figsize=(10.5, 5.4))
    all_vals = []
    for i, algo in enumerate(ALGOS):
        vals = [results_dict.get(g, {}).get(algo, 0.0) * 100.0 for g in GAMES]
        all_vals.extend(vals)
        rects = ax.bar(
            x + (i - 1) * width, vals, width,
            label=ALGO_LABELS[algo],
            color=ALGO_COLORS[algo],
            alpha=0.88, edgecolor="#222222", linewidth=0.7,
        )
        for rect, val in zip(rects, vals):
            h = rect.get_height()
            va = "bottom" if h >= 0 else "top"
            offset = 3 if h >= 0 else -10
            ax.annotate(
                f"{val:.1f}%",
                xy=(rect.get_x() + rect.get_width() / 2, h),
                xytext=(0, offset),
                textcoords="offset points",
                ha="center", va=va, fontsize=8.5, fontweight="bold",
            )

    ax.set_ylabel("Human-Normalized Score (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(game_labels, fontweight="bold")
    ax.axhline(0.0, color="#2c3e50", linestyle="-", linewidth=0.9)
    top_y = max(24.0, max(all_vals) * 1.25 if all_vals else 24.0)
    low_y = min(-2.0, min(all_vals) - 3.0 if all_vals else -2.0)
    ax.set_ylim(low_y, top_y)
    ax.legend(loc="upper right", framealpha=0.92)

    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    _sync_to_report(output_path)
    print(f"Saved {output_path}")


def plot_atari_preprocessing(output_path: str = "figures/atari_preprocessing.png"):
    """Capture raw 210x160 RGB and preprocessed 84x84 grayscale frames for all 4 games."""
    import gymnasium as gym
    from src.wrappers import make_atari_env

    fig, axes = plt.subplots(2, 4, figsize=(12.0, 6.2))
    names = ["Pong\n(6 actions)", "Space Invaders\n(6 actions)", "Ms. Pacman\n(9 actions)", "Seaquest\n(18 actions)"]

    for col, (game, label) in enumerate(zip(GAMES, names)):
        env_id = GAME_ENV_IDS[game]
        raw_env = gym.make(env_id, render_mode="rgb_array")
        raw_env.reset(seed=42)
        for _ in range(55):
            _, _, term, trunc, _ = raw_env.step(raw_env.action_space.sample())
            if term or trunc:
                raw_env.reset(seed=42)
        rgb = raw_env.render()
        raw_env.close()

        wrap_env = make_atari_env(env_id, is_eval=True)
        obs, _ = wrap_env.reset(seed=42)
        for _ in range(18):
            obs, _, term, trunc, _ = wrap_env.step(wrap_env.action_space.sample())
            if term or trunc:
                obs, _ = wrap_env.reset(seed=42)
        gray = obs[-1]
        wrap_env.close()

        axes[0, col].imshow(rgb)
        axes[0, col].set_title(label, fontweight="bold", fontsize=10.5)
        axes[0, col].set_xticks([])
        axes[0, col].set_yticks([])

        axes[1, col].imshow(gray, cmap="gray", vmin=0, vmax=255)
        axes[1, col].set_xticks([])
        axes[1, col].set_yticks([])

    axes[0, 0].set_ylabel("Raw RGB\n(210 x 160 x 3)", fontweight="bold")
    axes[1, 0].set_ylabel("Preprocessed\n(84 x 84 Gray)", fontweight="bold")

    plt.tight_layout(pad=1.0)
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    _sync_to_report(output_path)
    print(f"Saved {output_path}")


def plot_architecture_diagram(output_path: str = "figures/architecture_diagram.png"):
    """Draw a clean comparison diagram of Standard DQN vs Dueling DQN architectures."""
    fig, ax = plt.subplots(figsize=(11.5, 4.6))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 5.2)
    ax.axis("off")

    def draw_box(x, y, w, h, text, fc="#eaf2f8", ec="#2471a3", fs=9.0, bold=False):
        box = mpatches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.12",
            facecolor=fc, edgecolor=ec, linewidth=1.3,
        )
        ax.add_patch(box)
        ax.text(
            x + w / 2, y + h / 2, text,
            ha="center", va="center", fontsize=fs,
            fontweight="bold" if bold else "normal", color="#1a1a1a",
        )

    def draw_arrow(x1, y1, x2, y2):
        ax.annotate(
            "", xy=(x2, y2), xytext=(x1, y1),
            arrowprops=dict(arrowstyle="-|>", color="#333333", lw=1.3, mutation_scale=12),
        )

    # Shared CNN backbone
    ax.text(3.2, 4.88, "Shared Nature CNN Backbone", ha="center", va="center", fontsize=11.5, fontweight="bold")
    draw_box(0.2, 2.0, 1.3, 1.15, "Input\n4 x 84 x 84\n(Stacked Gray)", fc="#f4f6f7", ec="#566573", fs=9.0)
    draw_box(1.85, 2.0, 1.25, 1.15, "Conv1 (ReLU)\n32 x 8x8, s=4\n32 x 20 x 20", fc="#ebf5fb", ec="#2471a3", fs=8.8)
    draw_box(3.45, 2.0, 1.25, 1.15, "Conv2 (ReLU)\n64 x 4x4, s=2\n64 x 9 x 9", fc="#ebf5fb", ec="#2471a3", fs=8.8)
    draw_box(5.05, 2.0, 1.25, 1.15, "Conv3 (ReLU)\n64 x 3x3, s=1\n64 x 7 x 7\n(Flatten 3136)", fc="#ebf5fb", ec="#2471a3", fs=8.5)

    draw_arrow(1.5, 2.575, 1.85, 2.575)
    draw_arrow(3.1, 2.575, 3.45, 2.575)
    draw_arrow(4.7, 2.575, 5.05, 2.575)

    # Upper branch: Standard DQN / Double DQN
    ax.text(9.35, 4.88, "Standard Head (Vanilla / Double DQN)", ha="center", va="center", fontsize=11.0, fontweight="bold", color="#922b21")
    draw_box(7.1, 3.65, 1.75, 0.95, "FC (ReLU)\n3136 -> 512", fc="#fdedec", ec="#c0392b", fs=9.2)
    draw_box(9.45, 3.65, 2.25, 0.95, "Linear Q-Head\n512 -> |A|\nQ(s, a)", fc="#fdedec", ec="#c0392b", fs=9.5, bold=True)
    draw_arrow(6.3, 2.9, 7.1, 4.12)
    draw_arrow(8.85, 4.12, 9.45, 4.12)

    # Divider
    ax.plot([6.8, 11.8], [3.2, 3.2], linestyle="--", color="#999999", linewidth=1.0)

    # Lower branch: Dueling DQN
    ax.text(9.35, 2.88, "Dueling Head (Dueling DQN)", ha="center", va="center", fontsize=11.0, fontweight="bold", color="#196f3d")
    draw_box(7.1, 1.65, 1.85, 0.9, "Value Stream\n3136 -> 512 -> 1\nV(s)", fc="#eafaf1", ec="#1e8449", fs=9.0)
    draw_box(7.1, 0.35, 1.85, 0.9, "Advantage Stream\n3136 -> 512 -> |A|\nA(s, a)", fc="#eafaf1", ec="#1e8449", fs=9.0)
    draw_box(9.55, 0.78, 2.15, 1.35, "Aggregation\nQ(s,a) = V(s) +\n(A(s,a) - mean A)", fc="#d4efdf", ec="#1e8449", fs=9.2, bold=True)

    draw_arrow(6.3, 2.35, 7.1, 2.1)
    draw_arrow(6.3, 2.2, 7.1, 0.8)
    draw_arrow(8.95, 2.1, 9.55, 1.65)
    draw_arrow(8.95, 0.8, 9.55, 1.25)

    plt.tight_layout(pad=0.4)
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    _sync_to_report(output_path)
    print(f"Saved {output_path}")


def plot_dueling_decomposition(runs_dir: str = "runs", output_path: str = "figures/dueling_decomposition.png"):
    """Inspect trained Dueling DQN value V(s) and centered advantages on real states."""
    import torch
    from src.agent import DQNAgent
    from src.wrappers import make_atari_env

    ckpt_path = os.path.join(runs_dir, "dueling_dqn_seaquest_seed1", "final_model.pt")
    if not os.path.exists(ckpt_path):
        print("Skipping dueling decomposition plot (checkpoint missing).")
        return

    env = make_atari_env("ALE/Seaquest-v5", is_eval=True)
    action_names = env.unwrapped.get_action_meanings()
    agent = DQNAgent(algo="dueling_dqn", num_actions=env.action_space.n, device="cpu")
    agent.load(ckpt_path)
    agent.online_net.eval()

    # Roll out one episode and collect frames + V(s) + centered A(s, a)
    obs, _ = env.reset(seed=1005)
    records = []
    for step_i in range(260):
        obs_t = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            val, adv = agent.online_net.get_value_and_advantage(obs_t)
            val_scalar = float(val.item())
            adv_np = adv.squeeze(0).numpy()
            centered = adv_np - adv_np.mean()
            spread = float(centered.max() - centered.min())
            action = int(np.argmax(val_scalar + centered))
        rgb = env.unwrapped.ale.getScreenRGB()
        records.append((step_i, rgb.copy(), val_scalar, centered.copy(), spread, action))
        obs, _, term, trunc, _ = env.step(action)
        if term or trunc:
            break
    env.close()

    # Pick one low-spread (action-insensitive) state and one high-spread (action-critical) state
    mid_records = records[15:min(len(records) - 5, 220)]
    low_rec = min(mid_records, key=lambda r: r[4])
    high_rec = max(mid_records, key=lambda r: r[4])

    fig = plt.figure(figsize=(12.2, 7.4))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.0, 2.25], hspace=0.72, wspace=0.28)

    pairs = [
        (low_rec, "Low Action-Sensitivity State (Redundant Actions)"),
        (high_rec, "High Action-Sensitivity State (Critical Decision)"),
    ]

    for row, (rec, title) in enumerate(pairs):
        step_i, rgb, val_s, cent, spread, best_a = rec
        ax_img = fig.add_subplot(gs[row, 0])
        ax_img.imshow(rgb)
        ax_img.set_title(f"{title}\nStep {step_i} | V(s) = {val_s:.2f}", fontsize=9.8, fontweight="bold")
        ax_img.set_xticks([])
        ax_img.set_yticks([])

        ax_bar = fig.add_subplot(gs[row, 1])
        x = np.arange(len(action_names))
        bar_colors = ["#1e8449" if i == best_a else "#5dade2" for i in range(len(action_names))]
        ax_bar.bar(x, cent, color=bar_colors, edgecolor="#222222", linewidth=0.6)
        ax_bar.axhline(0.0, color="#333333", linewidth=0.9)
        ax_bar.set_xticks(x)
        ax_bar.set_xticklabels(action_names, rotation=45, ha="right", fontsize=7.8)
        ax_bar.set_ylabel("Centered Advantage")
        ax_bar.set_title(
            f"Best Action: {action_names[best_a]} | Advantage Spread: {spread:.3f}",
            fontsize=9.8, fontweight="bold",
        )

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    _sync_to_report(output_path)
    print(f"Saved {output_path}")


def plot_qualitative_examples(runs_dir: str = "runs", output_path: str = "figures/qualitative_examples.png"):
    """Capture accurate vs challenging/failure gameplay states from trained Double/Dueling checkpoints."""
    import torch
    from src.agent import DQNAgent
    from src.wrappers import make_atari_env

    # Use best-performing checkpoint per game
    best_models = [
        ("pong", "double_dqn", "Double DQN"),
        ("spaceinvaders", "dueling_dqn", "Dueling DQN"),
        ("mspacman", "dueling_dqn", "Dueling DQN"),
        ("seaquest", "double_dqn", "Double DQN"),
    ]

    fig, axes = plt.subplots(2, 4, figsize=(12.4, 6.6))

    for col, (game, algo, label) in enumerate(best_models):
        ckpt = os.path.join(runs_dir, f"{algo}_{game}_seed1", "final_model.pt")
        if not os.path.exists(ckpt):
            continue
        env = make_atari_env(GAME_ENV_IDS[game], is_eval=True)
        action_names = env.unwrapped.get_action_meanings()
        agent = DQNAgent(algo=algo, num_actions=env.action_space.n, device="cpu")
        agent.load(ckpt)
        agent.online_net.eval()

        obs, _ = env.reset(seed=1002)
        frames = []
        for t in range(320):
            obs_t = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
            with torch.no_grad():
                q_vals = agent.online_net(obs_t).squeeze(0).numpy()
            act = int(np.argmax(q_vals))
            max_q = float(q_vals[act])
            rgb = env.unwrapped.ale.getScreenRGB()
            obs, r, term, trunc, _ = env.step(act)
            frames.append((t, rgb.copy(), max_q, action_names[act], float(r), term or trunc))
            if term or trunc:
                break
        env.close()

        # Accurate / scoring or high-confidence moment
        scoring = [f for f in frames if f[4] > 0]
        good_f = max(scoring, key=lambda f: f[2]) if scoring else max(frames[10:], key=lambda f: f[2])
        # Poor / negative reward or lowest-value / near-terminal state
        neg = [f for f in frames if f[4] < 0]
        if neg:
            bad_f = neg[0]
        else:
            tail = frames[max(0, len(frames) - 15):]
            bad_f = min(tail, key=lambda f: f[2]) if tail else frames[-1]

        axes[0, col].imshow(good_f[1])
        axes[0, col].set_title(
            f"{GAME_TITLES[game][4:]} ({label})\nAct: {good_f[3]} | Q={good_f[2]:.2f}",
            fontsize=9.2, fontweight="bold",
        )
        axes[0, col].set_xticks([])
        axes[0, col].set_yticks([])

        axes[1, col].imshow(bad_f[1])
        axes[1, col].set_title(
            f"Act: {bad_f[3]} | Q={bad_f[2]:.2f}",
            fontsize=9.2,
        )
        axes[1, col].set_xticks([])
        axes[1, col].set_yticks([])

    axes[0, 0].set_ylabel("Effective Policy State\n(Scoring / High Q)", fontweight="bold")
    axes[1, 0].set_ylabel("Failure / Challenging\nState (Loss / Low Q)", fontweight="bold")

    plt.tight_layout(pad=1.0)
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    _sync_to_report(output_path)
    print(f"Saved {output_path}")


def generate_all_figures(runs_dir: str = "runs", output_dir: str = "figures"):
    """Load experiment metrics and generate all report figures."""
    from src.normalization import compute_human_normalized_score

    os.makedirs(output_dir, exist_ok=True)
    runs_data = load_runs_data(runs_dir)
    if not runs_data:
        print("No runs data found in", runs_dir)
        return

    plot_learning_curves(runs_data, os.path.join(output_dir, "learning_curves.png"))
    plot_q_value_overestimation(runs_data, os.path.join(output_dir, "q_overestimation_curves.png"))
    plot_training_progression(runs_data, os.path.join(output_dir, "training_progression.png"))
    plot_eval_distributions(runs_data, os.path.join(output_dir, "eval_distribution.png"))

    hns_results = {}
    for r in runs_data:
        game = r.get("game")
        algo = r.get("algo")
        evals = r.get("evaluations", [])
        if not evals:
            continue
        final_ret = evals[-1]["mean_return"]
        hns_results.setdefault(game, {})[algo] = compute_human_normalized_score(game, final_ret)

    plot_human_normalized_comparison(hns_results, os.path.join(output_dir, "hns_comparison.png"))
    plot_atari_preprocessing(os.path.join(output_dir, "atari_preprocessing.png"))
    plot_architecture_diagram(os.path.join(output_dir, "architecture_diagram.png"))
    plot_dueling_decomposition(runs_dir, os.path.join(output_dir, "dueling_decomposition.png"))
    plot_qualitative_examples(runs_dir, os.path.join(output_dir, "qualitative_examples.png"))
    print("All figures generated successfully.")


if __name__ == "__main__":
    generate_all_figures()
