# Empirical Evaluation of DQN Variants on Atari 2600

Comparative evaluation of **Vanilla DQN**, **Double DQN**, and **Dueling DQN** across four Atari 2600 game categories.

* **Course**: TEK-3601 Machine Vision
* **Institution**: UiT The Arctic University of Norway
* **Candidate Number**: 32

---

## Overview and Research Questions

Standard Deep Q-Networks (DQN) face two recurring issues in visual reinforcement learning:
1. **Maximization Bias (Overestimation)**: Computing Bellman targets with $\max_{a'} Q(s', a'; \theta^-)$ systematically overestimates action values under function approximation noise.
2. **Action-Value Coupling**: Monolithic Q-heads estimate every action separately even in states where individual actions have little effect on immediate transitions.

This project investigates two research questions through a controlled ablation (Double DQN isolates target decoupling; Dueling DQN isolates architectural decomposition):

* **RQ1**: *Does Double Q-learning eliminate positive Q-value overestimation bias compared to Vanilla DQN across reactive vs. strategic games?*
* **RQ2**: *Does the Dueling architecture improve sample efficiency when multiple discrete actions yield identical environmental states?*

---

## Atari Environments

Four games were selected from the Arcade Learning Environment (ALE) to represent distinct visual and control categories:

| Game | Category | Actions | Key Dynamics | Experimental Focus |
| :--- | :--- | :---: | :--- | :--- |
| **Pong** (`ALE/Pong-v5`) | Reactive 2D Paddle | 6 (3 eff.) | Deterministic $\pm 1$ feedback | Low-variance baseline; off-ball action redundancy |
| **Space Invaders** (`ALE/SpaceInvaders-v5`) | Fixed-Screen Shooter | 6 | High-variance targets, shields | Primary test of RQ1 (overestimation bias) |
| **Ms. Pacman** (`ALE/MsPacman-v5`) | Maze Navigation | 9 | Dense pellet rewards, corridors | Dense-reward trade-off for RQ1 and RQ2 |
| **Seaquest** (`ALE/Seaquest-v5`) | Resource Management | 18 | Oxygen gauge, diver rescue, combat | Large action space and delayed horizon (RQ1/RQ2) |

---

## Empirical Results (250k Steps, 30 Test Episodes)

All 12 runs were trained for $250,000$ environment steps ($10^6$ raw frames with frame-skip 4) with identical preprocessing and linear $\epsilon$-decay ($1.0 \to 0.01$ over $150,000$ steps), and evaluated over $30$ near-greedy ($\epsilon = 0.01$) test episodes. Raw scores are normalized with Atari-57 baselines:

$$\text{HNS} = \frac{\text{Score}_{\text{agent}} - \text{Score}_{\text{random}}}{\text{Score}_{\text{human}} - \text{Score}_{\text{random}}}$$

| Game | Variant | Mean Return ± SEM | Median | HNS (%) | Eval Q | Holdout Q |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Pong** | Vanilla DQN | -14.07 ± 0.57 | -14.0 | 18.8% | -0.65 | -0.64 |
| | Double DQN | -15.30 ± 0.47 | -16.0 | 15.3% | -1.57 | -1.59 |
| | **Dueling DQN** | **-12.47 ± 0.71** | **-12.0** | **23.3%** | -0.24 | -0.30 |
| **Space Invaders** | Vanilla DQN | 361.67 ± 22.81 | 340.0 | 14.1% | 8.50 | 9.80 |
| | **Double DQN** | **431.33 ± 34.05** | **407.5** | **18.6%** | **6.72** | **8.08** |
| | Dueling DQN | 368.17 ± 32.78 | 360.0 | 14.5% | 7.97 | 9.49 |
| **Ms. Pacman** | Vanilla DQN | 1341.00 ± 82.69 | 1315.0 | 15.6% | 20.60 | 23.62 |
| | **Double DQN** | **1771.00 ± 110.46** | **1605.0** | **22.0%** | **14.47** | **19.52** |
| | Dueling DQN | 1389.67 ± 62.00 | 1405.0 | 16.3% | 20.95 | 24.31 |
| **Seaquest** | Vanilla DQN | 336.67 ± 24.80 | 320.0 | 0.6% | 8.80 | 8.75 |
| | Double DQN | 453.33 ± 25.32 | 450.0 | 0.9% | **5.45** | **5.49** |
| | **Dueling DQN** | **525.33 ± 30.37** | **470.0** | **1.1%** | 7.18 | 7.29 |

---

## Figures

### Learning Curves (Unified 250k Steps)
![Learning Curves](figures/learning_curves.png)

### Q-Value Overestimation Tracking (RQ1)
![Q-Value Overestimation](figures/q_overestimation_curves.png)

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
└── src/
    ├── __init__.py
    ├── agent.py                  # DQNAgent (Vanilla, Double, Dueling)
    ├── evaluate.py               # 30-episode near-greedy evaluation
    ├── models.py                 # Nature CNN, StandardDQN, DuelingDQN
    ├── normalization.py          # Atari-57 random and human baselines
    ├── replay_buffer.py          # uint8 circular experience replay buffer
    ├── train.py                  # Training loop with holdout Q-tracking
    ├── visualize.py              # Plotting and qualitative inspection
    └── wrappers.py               # Standard Atari preprocessing wrappers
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
python -m src.train --algo double_dqn --game spaceinvaders --timesteps 250000 --seed 1

# Evaluate a saved checkpoint
python -m src.evaluate --checkpoint runs/double_dqn_spaceinvaders_seed1/final_model.pt --env_id ALE/SpaceInvaders-v5 --episodes 30

# Regenerate all figures
python -m src.visualize
```

---

## References

1. V. Mnih et al., "Human-level control through deep reinforcement learning," *Nature*, vol. 518, no. 7540, pp. 529–533, 2015.
2. H. van Hasselt, A. Guez, and D. Silver, "Deep reinforcement learning with double Q-learning," in *Proc. AAAI Conf. Artif. Intell.*, 2016, pp. 2094–2100.
3. Z. Wang et al., "Dueling network architectures for deep reinforcement learning," in *Proc. Int. Conf. Mach. Learn. (ICML)*, 2016, pp. 1995–2003.
4. M. G. Bellemare et al., "The Arcade Learning Environment: An evaluation platform for general agents," *J. Artif. Intell. Res.*, vol. 47, pp. 253–279, 2013.
5. M. C. Machado et al., "Revisiting the Arcade Learning Environment: Evaluation protocols and open problems for general agents," *J. Artif. Intell. Res.*, vol. 61, pp. 523–562, 2018.
