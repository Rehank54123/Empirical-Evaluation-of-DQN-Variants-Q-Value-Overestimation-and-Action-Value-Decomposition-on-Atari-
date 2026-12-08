# Empirical Evaluation of DQN Variants on Atari 2600

Comparative evaluation of **Vanilla DQN**, **Double DQN**, and **Dueling DQN** across four stochastic Atari 2600 game categories.

* **Course**: TEK-3601 Machine Vision
* **Institution**: UiT The Arctic University of Norway
* **Candidate Number**: 32

---

## Overview and Research Questions

Standard Deep Q-Networks (DQN) face two recurring challenges in visual reinforcement learning:
1. **Maximization Bias (Overestimation)**: Computing Bellman targets with $\max_{a'} Q(s', a'; \theta^-)$ introduces positive estimation bias under function approximation noise.
2. **Action-Value Coupling**: Monolithic Q-heads estimate every action separately even in states where individual actions have little effect on immediate outcomes.

This project investigates two research questions through a controlled ablation (Double DQN isolates target decoupling; Dueling DQN isolates architectural decomposition):

* **RQ1**: *Does Double Q-learning reduce positive Q-value overestimation bias compared to Vanilla DQN across reactive vs. strategic Atari games?*
* **RQ2**: *Under a fixed sample budget, does the Dueling architecture improve learning performance when multiple discrete actions yield similar environmental transitions?*

---

## Atari Environments and Preprocessing

Four games were selected from the Arcade Learning Environment (ALE) via Gymnasium. All base environments are initialized with `frameskip=1` and `repeat_action_probability=0.25` (standard ALE-v5 sticky actions) so `MaxAndSkipEnv(skip=4)` applies an exact **4-frame skip** with last-2-frame max-pooling (`250,000` environment steps = `1,000,000` raw emulator frames).

| Game | Category | Actions | Key Dynamics | Experimental Focus |
| :--- | :--- | :---: | :--- | :--- |
| **Pong** (`ALE/Pong-v5`) | Reactive 2D Paddle | 6 (3 eff.) | Bounded $\pm 1$ rewards, sticky actions | Baseline; off-ball action redundancy |
| **Space Invaders** (`ALE/SpaceInvaders-v5`) | Fixed-Screen Shooter | 6 | High-variance targets, shields | Spatial defense & value calibration (RQ1) |
| **Ms. Pacman** (`ALE/MsPacman-v5`) | Maze Navigation | 9 | Dense pellet rewards, corridors | Corridor redundancy & underestimation check |
| **Seaquest** (`ALE/Seaquest-v5`) | Resource Management | 18 | Oxygen gauge, diver rescue, combat | Large action space & maximization bias (RQ1/RQ2) |

---

## Empirical Results (250k Steps / 1.0M Raw Frames, 30 Test Episodes)

All 12 single-seed runs were trained for `250,000` environment steps (`1,000,000` raw frames, exact 4-frame skip) with linear $\epsilon$-decay ($1.0 \to 0.01$ over `150,000` steps) and evaluated over `30` near-greedy ($\epsilon = 0.01$) episodes using unbiased sample SEM (`ddof=1`). To measure Q-value bias directly alongside fixed-probe max-$Q$, we compare mean evaluation $Q(s_t, a_t)$ against empirical discounted clipped returns $\bar{G}_{\text{eval}}^{\text{clip}}$ ($\gamma = 0.99$, episodic life boundaries matching training). Raw returns are normalized with Atari-57 baselines:

$$\text{HNS} = \frac{\text{Score}_{\text{agent}} - \text{Score}_{\text{random}}}{\text{Score}_{\text{human}} - \text{Score}_{\text{random}}}$$

| Game | Variant | Mean Return ± SEM | Median | Mean Len | HNS (%) | Eval Q | Emp. $G$ | Q Bias | Probe Q |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Pong** | Vanilla DQN | -14.70 ± 0.50 | -15.0 | 1854.8 | 17.0% | 0.21 | -0.78 | +0.99 | 0.14 |
| | **Double DQN** | **-14.20 ± 0.92** | -15.5 | 1764.7 | **18.4%** | -0.31 | -0.82 | **+0.51** | **-0.40** |
| | Dueling DQN | -16.63 ± 0.36 | -16.5 | **2071.6** | 11.5% | 0.06 | -0.79 | +0.85 | 0.02 |
| **Space Invaders** | Vanilla DQN | 204.67 ± 14.97 | 182.5 | 490.2 | 3.7% | 2.55 | 1.68 | +0.88 | 3.69 |
| | Double DQN | 213.67 ± 21.52 | 205.0 | 546.4 | 4.3% | 2.00 | 1.55 | **+0.45** | **2.43** |
| | **Dueling DQN** | **253.83 ± 15.61** | **215.0** | **579.4** | **7.0%** | 2.41 | 1.68 | +0.73 | 3.18 |
| **Ms. Pacman** | Vanilla DQN | 949.67 ± 59.41 | 925.0 | 671.1 | 9.7% | 6.49 | 7.58 | -1.08 | 6.84 |
| | Double DQN | 927.33 ± 64.77 | 950.0 | 662.0 | 9.3% | 4.54 | 6.84 | -2.30 | **4.73** |
| | **Dueling DQN** | **1201.00 ± 118.56** | **1040.0** | **706.1** | **13.5%** | 6.22 | 6.66 | **-0.44** | 6.93 |
| **Seaquest** | Vanilla DQN | 267.33 ± 15.30 | 260.0 | 884.5 | 0.5% | 6.16 | 1.08 | +5.08 | 5.91 |
| | **Double DQN** | **337.33 ± 21.05** | **310.0** | **970.6** | **0.6%** | 3.32 | 1.28 | **+2.03** | **3.19** |
| | Dueling DQN | 260.67 ± 14.14 | 270.0 | 835.0 | 0.5% | 4.46 | 1.11 | +3.34 | 4.07 |

All evaluation summaries (including per-episode raw test returns, environment configuration metadata, and checkpoint trajectories) are saved in [`results/`](results/benchmark_summary.json) for independent verification.

---

## Figures

### Learning Curves (Unified 250k Steps / 1.0M Raw Frames)
![Learning Curves](figures/learning_curves.png)

### Fixed-Probe Max-Q Trajectories (RQ1)
![Fixed-Probe Max-Q](figures/q_overestimation_curves.png)

### Human-Normalized Score Comparison
![HNS Comparison](figures/hns_comparison.png)

### Dueling Value-Advantage Decomposition (RQ2)
![Dueling Decomposition](figures/dueling_decomposition.png)

---

## Repository Structure

```text
├── Presentation.pdf              # Proposal presentation slides
├── Presentation.pptx             # Editable slide deck
├── requirements.txt              # Python dependencies
├── run_all.py                    # Runs the full 4-game x 3-variant matrix
├── atari_games.ipynb             # Initial Atari exploration notebook
├── atari_games_experiments.ipynb # Experiment walkthrough notebook
├── configs/
│   └── default_config.py         # Hyperparameters and game definitions
├── figures/                      # Generated evaluation and analysis plots
├── results/                      # Lightweight evaluation metric JSON summaries
└── src/
    ├── __init__.py
    ├── agent.py                  # DQNAgent (Vanilla, Double, Dueling)
    ├── evaluate.py               # 30-episode evaluation (ddof=1 SEM & MC bias)
    ├── models.py                 # Nature CNN, StandardDQN, DuelingDQN
    ├── normalization.py          # Atari-57 random and human baselines
    ├── replay_buffer.py          # uint8 circular experience replay buffer
    ├── train.py                  # Training loop with fixed-probe Q-tracking
    ├── visualize.py              # Plotting and qualitative inspection
    └── wrappers.py               # Exact 4-frame-skip Atari wrappers (frameskip=1 base)
```

---

## Setup and Usage

```bash
# Create virtual environment (Python 3.10 - 3.12)
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Run all 12 experiments
python run_all.py

# Train a single configuration
python -m src.train --algo double_dqn --game seaquest --timesteps 250000 --seed 1

# Evaluate a saved checkpoint
python -m src.evaluate --checkpoint runs/double_dqn_seaquest_seed1/final_model.pt --env_id ALE/Seaquest-v5 --episodes 30

# Regenerate all figures
python -m src.visualize
```

---

## References

1. V. Mnih et al., "Human-level control through deep reinforcement learning," *Nature*, vol. 518, no. 7540, pp. 529-533, 2015.
2. H. van Hasselt, A. Guez, and D. Silver, "Deep reinforcement learning with double Q-learning," in *Proc. AAAI Conf. Artif. Intell.*, 2016, pp. 2094-2100.
3. Z. Wang et al., "Dueling network architectures for deep reinforcement learning," in *Proc. Int. Conf. Mach. Learn. (ICML)*, 2016, pp. 1995-2003.
4. M. G. Bellemare et al., "The Arcade Learning Environment: An evaluation platform for general agents," *J. Artif. Intell. Res.*, vol. 47, pp. 253-279, 2013.
5. M. C. Machado et al., "Revisiting the Arcade Learning Environment: Evaluation protocols and open problems for general agents," *J. Artif. Intell. Res.*, vol. 61, pp. 523-562, 2018.
