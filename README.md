# Autonomous Drone Landing with Deep Reinforcement Learning

Project 2 (Reinforcement Learning) — Gymnasium LunarLander (DQN)  
**Presentation:** 16 December 2026, 9:30–13:45 (10–12 min)  
**Submission deadline:** 17 December 2026, 23:59

## Overview

This project trains a Deep Q-Network (DQN) agent to control an autonomous drone landing in a warehouse logistics scenario. The **Gymnasium LunarLander** environment is used as a digital twin: the agent learns to land safely while minimizing fuel/energy use.

## Repository structure

```text
.
├── README.md
├── requirements.txt
├── instructions.md
├── Project2_Reinforce_Learning.pdf
├── src/
│   ├── dqn.py                  # DQN agent, replay buffer, Q-network
│   └── train.py                # Training loop + plots/metrics
├── reports/
│   ├── technical_report.md     # Short technical report (required sections)
│   ├── training_metrics.json   # Training metrics
│   ├── train.log               # Training log
│   └── figures/
│       ├── learning_curve.png  # Reward curve (learning progress)
│       ├── success_rate.png    # Landing success rate
│       └── system_architecture.png
├── slides/
│   └── rl_drone_landing_presentation.pptx
└── models/
    └── dqn_lunarlander.pt      # Trained policy weights
```

## RL formulation

| RL Concept | LunarLander | Real System |
|---|---|---|
| Agent | Lander controller | Autonomous drone landing controller |
| Environment | LunarLander simulator | Warehouse landing zone (digital twin) |
| State | Position, velocity, angle, angular velocity, leg contact (8D) | Drone pose/speed/contact sensors |
| Action | 4 thruster commands (noop/left/main/right) | Motor/thruster commands |
| Reward | Safe landing bonus, crash penalty, fuel penalty | Safe docking, energy cost, damage/safety risk |
| Episode | One descent attempt | One landing attempt |

## DQN implementation (PyTorch)

- 2 hidden layers (128, 128), ReLU
- Epsilon-greedy exploration (`1.0 -> 0.01`, decay `0.997`)
- Experience replay buffer (100,000)
- Target network with soft update (`tau=0.001`)
- Adam optimizer (`lr=0.0005`), gamma `0.99`, Huber loss, gradient clipping

## Results

**Training (800 episodes, seed 42):** clear learning progress.

- Episode 50 avg reward: **-149.50** (0% success)
- Episode 500 avg reward: **+118.82** (20% success window)
- Episode 700 avg reward: **+182.91** (58% success window)
- Final 50-ep avg: **+167.72** (48% success window)

**Greedy evaluation (100 episodes, epsilon=0):**
- Mean reward: **174.5** (std 139.4)
- Success rate: **58%**
- Best episode: **297.8**

![Learning curve](reports/figures/learning_curve.png)

The DQN learns useful landing behavior but is not fully reliable (some failed episodes). This is reported honestly; real deployment would require safety constraints, monitoring, and fallback control.

## System design, monitoring, ethics

See the full report: [`reports/technical_report.md`](reports/technical_report.md)

Includes:
- End-to-end system design (simulation -> training server -> policy network -> drone controller)
- Cloud/edge and offline/online deployment discussion
- Monitoring metrics (success rate, crashes, fuel, drift) and retraining triggers
- Ethics/risk analysis (safety, reward hacking, transparency, responsibility)

![System architecture](reports/figures/system_architecture.png)

## Reproduce

```bash
python3 -m pip install -r requirements.txt

# Train (selected run)
python3 src/train.py --episodes 800 --seed 42 --lr 0.0005 --eps-decay 0.997 --model-path models/dqn_lunarlander.pt --out-dir reports

# Evaluate greedy policy
python3 src/evaluate.py --model-path models/dqn_lunarlander.pt --episodes 100 --seed 1000
```

> Note: the brief requests `LunarLander-v2`. The code targets `LunarLander-v2` and falls back to `LunarLander-v3` if `v2` is unavailable in the installed Gymnasium version.

## Deliverables checklist

- [x] Code repository
- [x] Short technical report (`reports/technical_report.md`)
- [x] Learning curve plot (`reports/figures/learning_curve.png`)
- [x] System architecture diagram (`reports/figures/system_architecture.png`)
- [x] Monitoring & ethics section (in report/README)
- [x] Presentation slides (`slides/rl_drone_landing_presentation.pptx`)
