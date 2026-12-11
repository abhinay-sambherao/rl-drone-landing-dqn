# Technical Report — Autonomous Drone Landing (LunarLander DQN)

## 1. Project Scenario

This project designs an **autonomous drone landing controller** for warehouse logistics. Drones are used for inventory inspection, parcel delivery, and internal transport; a critical challenge is safe and energy-efficient landing on charging pads. Failures can damage equipment, cause downtime, and create safety risks for workers.

The Gymnasium **LunarLander** environment is used as a **digital twin** of this real-world landing problem. The agent learns control actions (thrusters) to land safely while minimizing fuel usage.

> Environment note: the brief requests `LunarLander-v2`. The implementation targets `LunarLander-v2` and automatically falls back to `LunarLander-v3` when `v2` is unavailable in newer Gymnasium versions (the environment dynamics/state/action interface are equivalent for this project).

## 2. Reinforcement Learning Formulation

| RL Concept | LunarLander | Real Warehouse Drone System |
|---|---|---|
| **Agent** | Lander controller | Autonomous drone landing controller |
| **Environment** | LunarLander simulator (digital twin) | Warehouse landing zone + drone physics/dynamics |
| **State** | 8 values: x, y position; x, y velocity; angle; angular velocity; left/right leg contact | Drone pose, velocity, orientation, landing-gear contact sensors |
| **Actions** | Discrete(4): 0 do nothing, 1 fire left engine, 2 fire main engine, 3 fire right engine | Motor/thruster commands (main/lateral thrust, no-op) |
| **Reward** | Positive for moving toward/landing safely; negative for crashing/firing engines; +100 successful landing, -100 crash | Safe landing bonus, penalty for crashes/hard impacts, penalty for energy/fuel use and unsafe maneuvers |
| **Episode** | One descent attempt (terminates on landing/crash/out-of-bounds) | One landing attempt from approach to docked/failed state |

**Agent:** autonomous drone controller (policy network).  
**Environment:** LunarLander simulator acting as digital twin.  
**State:** drone position, velocity, orientation, and landing-leg contact.  
**Actions:** thruster commands.  
**Reward:** encourages safe landing with minimal fuel usage.  
**Episode:** one complete descent attempt.

## 3. Business Interpretation

- **What does the lander represent?** A delivery/inspection drone approaching a warehouse charging pad or docking station.
- **What does fuel correspond to in practice?** Battery/energy consumption and actuator wear. Unnecessary thrust wastes energy, reduces operating time, and increases maintenance cost.
- **What are the consequences of crashes?** Damaged drone/sensors/cargo, interrupted warehouse operations, repair cost and downtime, and safety risk to nearby workers.
- **Where would such a system be deployed?** Warehouse drone docking/charging stations, robotic docking systems, autonomous vehicle parking, and (by analogy) spacecraft/VTOL landing guidance.

The RL policy is valuable because landing conditions vary (position, velocity, orientation), making hand-tuned rules brittle.

## 4. Model Implementation

### Algorithm: Deep Q-Network (DQN)

Implemented in PyTorch (`src/dqn.py`, `src/train.py`).

**DQN components used:**
- **Neural network Q-approximator:** MLP maps 8-dimensional state to 4 Q-values (one per action).
- **Epsilon-greedy exploration:** starts at 1.0 (random exploration), decays by 0.995 per episode to 0.01.
- **Experience replay buffer:** capacity 100,000 transitions; random mini-batches break correlation.
- **Target network:** separate target Q-network with soft update (`tau=0.001`) for stable targets.
- **Stabilization:** Huber (SmoothL1) loss and gradient clipping (max norm 1.0).

**Hyperparameters (simple, as required):**

| Parameter | Value | Reason |
|---|---:|---|
| Hidden layers | 2 x 128 (ReLU) | Simple network, enough for 8D state |
| Learning rate | 0.001 | Standard Adam learning rate |
| Discount factor (gamma) | 0.99 | Values future safe landing |
| Batch size | 64 | Stable gradient estimates |
| Replay buffer | 100,000 | Diverse experience |
| Target update (tau) | 0.001 | Soft update for stability |
| Epsilon | 1.0 -> 0.01 (decay 0.995) | Explore early, exploit later |
| Episodes | 600 | Sufficient to show learning progress |
| Max steps/episode | 1000 | Environment limit |

### Results

Training command (final selected run):
```bash
python3 src/train.py --episodes 800 --seed 42 --lr 0.0005 --eps-decay 0.997 --model-path models/dqn_lunarlander.pt --out-dir reports
```

Evaluation command (greedy policy, no exploration):
```bash
python3 src/evaluate.py --model-path models/dqn_lunarlander.pt --episodes 100 --seed 1000
```

Artifacts:
- Learning curve: `reports/figures/learning_curve.png`
- Success-rate curve: `reports/figures/success_rate.png`
- Training metrics: `reports/training_metrics.json`
- Greedy evaluation: `reports/eval_greedy.json`
- Model: `models/dqn_lunarlander.pt`

Observed behavior (from training log/metrics):
- Early episodes (~1-100): average reward around -150 to -116; agent crashes/fails to control descent.
- Mid training (~300-500): average reward improves from -15 to +119; agent learns to stabilize and approach the pad.
- Late training (~700-800): 50-episode average reaches ~183 (ep 700 window), final 50-episode average 167.7 with 48% success window.

Greedy evaluation (100 episodes, epsilon=0):
- Mean reward: **174.5** (std 139.4)
- Success rate: **58%** (reward >= 200)
- Best episode: 297.8; worst: -434.6; mean episode length: 532 steps

**Interpretation:** the DQN clearly learns useful control behavior (reward curve rises strongly and greedy evaluation is positive with 58% successful landings). The policy is still not fully reliable (some failed episodes), which is expected for a minimal DQN and highlights why real deployment needs evaluation, safety constraints, monitoring, and fallback control.

## 5. End-to-End System Design

See diagram: `reports/figures/system_architecture.png`

**Flow:** Simulation (LunarLander digital twin) -> Training Server (DQN training, replay, evaluation) -> Policy Network (versioned model) -> Drone Controller (real-time action selection).

- **Where training happens:** offline on a training server/workstation/cloud using simulator data and logged real flight data.
- **Where inference runs:** on the drone controller (edge/onboard) for low-latency real-time control; cloud only for non-real-time monitoring/retraining.
- **How models are deployed:** versioned model artifact, validated in simulation/regression tests, then rolled out to drones (canary/staged rollout).
- **Update frequency:** periodic retraining (e.g., weekly/monthly) or triggered by drift/performance drop; emergency rollback on safety regression.

**Cloud vs edge inference:** edge for real-time landing decisions (latency/safety). Cloud for training, fleet analytics, model registry.  
**Offline training vs online adaptation:** primary policy trained offline in digital twin; online adaptation only with strict safety constraints, shadow mode, and human approval (to avoid unsafe exploration in production).

## 6. Monitoring and Maintenance

**Operational metrics:**
- Landing success rate (% successful docks)
- Crash/hard-impact frequency
- Average fuel/energy consumption per landing
- Episode duration / time-to-land
- Override/intervention rate
- Q-value/action anomaly rate (policy confidence/behavior drift)

**Drift detection:** monitor rolling metrics by drone/site/weather/load condition; alert when success rate drops or crash/fuel metrics exceed thresholds compared with validation baseline.

**Retraining trigger:** sustained metric degradation, new environment conditions (new pad layout/payload), simulator-reality gap detected, or periodic schedule.

**After repeated failures:** automatically switch to safe fallback (hover/abort/return-to-home), ground affected drone, require human inspection, log incident for root-cause analysis.

**Human override:** always available. Operators can abort landing, take manual control, or disable autonomous landing mode.

## 7. Ethics and Risk Analysis

### Safety
- Humans may be nearby in warehouses: enforce geofencing, speed limits, emergency stop, and minimum-clearance sensors.
- Emergency shutdown/abort-to-hover must override RL policy.

### Reward Hacking
- Example: agent may hover/circle to avoid crash penalty or exploit simulator quirks instead of landing efficiently.
- Mitigations: include time/energy penalties, max-episode limit, evaluate on multiple seeds/scenarios, add hard safety constraints, and test in realistic simulators before real deployment.

### Transparency
- Log states, actions, Q-values, rewards, and outcomes for every landing attempt.
- Post-hoc analysis for incidents; model/version traceability.

### Responsibility
- The deploying organization (warehouse operator/manufacturer) is responsible for safety certification and operations.
- Engineers/release managers approve model deployment; on-call operators can intervene; incidents trigger human review and grounded rollback.

## 8. Limitations and Next Steps

- Simple DQN is sensitive to hyperparameters and can be unstable; evaluation shows learning but not fully reliable landing.
- Next steps: Double DQN / Dueling DQN, longer training, hyperparameter tuning, risk-aware reward shaping, domain randomization, and real sensor-noise simulation before deployment.
