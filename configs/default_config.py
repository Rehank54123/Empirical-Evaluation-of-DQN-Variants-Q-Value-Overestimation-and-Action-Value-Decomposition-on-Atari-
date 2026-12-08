"""
Default configuration for Atari DQN variant experiments.
"""

GAMES_CONFIG = {
    "pong": {
        "env_id": "ALE/Pong-v5",
        "alt_env_id": "PongNoFrameskip-v4",
        "category": "Reactive 2D Ball & Paddle",
        "action_space": 6,
        "effective_actions": 3,
        "description": "Fast reaction task with low action complexity and immediate reward feedback."
    },
    "spaceinvaders": {
        "env_id": "ALE/SpaceInvaders-v5",
        "alt_env_id": "SpaceInvadersNoFrameskip-v4",
        "category": "Fixed-Screen Tactical Shooter",
        "action_space": 6,
        "effective_actions": 6,
        "description": "Defensive swarm shooting with high-variance targets and spatial risk management."
    },
    "mspacman": {
        "env_id": "ALE/MsPacman-v5",
        "alt_env_id": "MsPacmanNoFrameskip-v4",
        "category": "Maze Navigation & Foraging",
        "action_space": 9,
        "effective_actions": 9,
        "description": "Corridor traversal with dense rewards and frequent action redundancy."
    },
    "seaquest": {
        "env_id": "ALE/Seaquest-v5",
        "alt_env_id": "SeaquestNoFrameskip-v4",
        "category": "Multi-Objective Resource Management",
        "action_space": 18,
        "effective_actions": 18,
        "description": "18-action submarine environment with oxygen management, diver rescue, and combat."
    }
}

ALGORITHMS = ["vanilla_dqn", "double_dqn", "dueling_dqn"]

DEFAULT_SEEDS = [1]

DEFAULT_HYPERPARAMS = {
    # Environment preprocessing
    "frame_height": 84,
    "frame_width": 84,
    "frame_stack": 4,
    "frame_skip": 4,
    "noop_max": 30,
    "repeat_action_probability": 0.25,

    # Optimization
    "batch_size": 32,
    "learning_rate": 1e-4,
    "gamma": 0.99,
    "clip_grad_norm": 10.0,
    "loss_fn": "smooth_l1",

    # Replay buffer
    "buffer_capacity": 100_000,
    "learning_starts": 10_000,
    "train_frequency": 4,

    # Target network
    "target_update_frequency": 1_000,

    # Exploration schedule
    "epsilon_start": 1.0,
    "epsilon_end": 0.01,
    "epsilon_decay_steps": 150_000,

    # Training and evaluation budgets
    "total_timesteps": 250_000,
    "eval_frequency": 50_000,
    "eval_episodes": 30,
    "eval_epsilon": 0.01,
}

