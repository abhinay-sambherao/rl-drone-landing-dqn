# Worklog & Decision Notes (Reinforcement Learning Project)

This document explains **what was done**, **why decisions were made**, and **how to answer likely questions** for the Project 2 (Autonomous Drone Landing / LunarLander DQN).

---

## 1) What was built

### Project goal (from brief)
- Build an autonomous drone landing controller (warehouse logistics scenario).
- Use **Gymnasium LunarLander-v2** as a digital twin.
- Implement a **Deep Q-Network (DQN)** (PyTorch/TF allowed; PyTorch used).
- Show learning progress (reward curve / success rate).
- Provide report, architecture diagram, monitoring & ethics, and 10-min presentation.

### Deliverables created
- `src/dqn.py` — DQN agent (Q-network, replay buffer, epsilon-greedy, target network, learning step).
- `src/train.py` — training loop, logging, metrics JSON, learning-curve/success plots, model saving.
- `src/evaluate.py` — greedy evaluation (epsilon=0) over N episodes.
- `reports/technical_report.md` — short technical report with all required sections.
- `reports/figures/learning_curve.png` — reward curve (learning progress).
- `reports/figures/success_rate.png` — success-rate curve.
- `reports/figures/system_architecture.png` — end-to-end system design diagram.
- `reports/training_metrics.json` — training metrics (hyperparams + reward history).
- `reports/eval_greedy.json` — greedy evaluation result.
- `reports/train.log` — training console log.
- `slides/rl_drone_landing_presentation.pptx` / `.pdf` — presentation.
- `models/dqn_lunarlander.pt` — trained model weights.
- `README.md` — project overview and reproduction commands.

---

## 2) Environment/setup decisions

### Decision: use Gymnasium + PyTorch
- **Why:** brief allows PyTorch or TensorFlow; PyTorch was already available in the environment and is straightforward for a small DQN.
- **Why Gymnasium:** brief explicitly requires Gymnasium LunarLander-v2.

### Decision: handle LunarLander-v2 vs v3
- **What happened:** the installed Gymnasium version marks `LunarLander-v2` as deprecated/unavailable and requires `LunarLander-v3`.
- **What I did:** code targets `LunarLander-v2` first and falls back to `LunarLander-v3` (`resolve_env_id()` in `train.py`/`evaluate.py`). The report/README clearly states this.
- **Why:** satisfies the brief's required environment name while keeping the project runnable on the installed Gymnasium version. The state/action space is the same (8D state, 4 discrete actions).

### Dependency install (what I did)
- Installed `swig` (needed to build Box2D dependency) and then installed `gymnasium[box2d]`.
- Verified `LunarLander-v3` works (`Discrete(4)` actions, 8-dim observation).

---

## 3) RL formulation decisions (and reasons)

| RL element | Decision | Reason |
|---|---|---|
| Agent | DQN policy controlling thrusters | Matches brief: autonomous drone controller. |
| Environment | LunarLander simulator | Digital twin of drone landing (safe, cheap, repeatable). |
| State | 8D vector (x, y, vx, vy, angle, angular vel, left/right contact) | Provided by environment; maps to drone pose/velocity/contact sensors. |
| Actions | 4 discrete actions (noop, left, main, right) | LunarLander discrete action space; maps to thruster commands. |
| Reward | Environment reward (landing bonus, crash penalty, fuel/engine penalties) | Directly encodes “safe landing with minimal fuel usage”. |
| Episode | One descent/landing attempt | Natural task boundary: success/crash/out-of-bounds ends episode. |
| Algorithm | DQN | Required by brief; suitable for continuous state + discrete actions. |

**Why DQN fits:** the state is continuous (8 numbers) but actions are discrete (4). DQN uses a neural network to approximate Q(s,a) for each action.

---

## 4) DQN implementation decisions

### Network architecture
- **Chosen:** MLP with 2 hidden layers: `8 -> 128 -> 128 -> 4`, ReLU.
- **Why:** simple (as required), enough capacity for an 8D control problem, fast on CPU.

### Exploration (epsilon-greedy)
- **Chosen:** epsilon starts at 1.0, decays by 0.997 per episode, min 0.01.
- **Why:** early episodes should explore random actions to collect diverse experience; later episodes should exploit learned Q-values. Slow decay (0.997) gave more stable learning than faster decay.

### Experience replay
- **Chosen:** replay buffer size 100,000; batch size 64; random sampling.
- **Why:** consecutive transitions are highly correlated; random replay breaks correlation and stabilizes training.

### Target network
- **Chosen:** separate target network, soft update with `tau=0.001`.
- **Why:** using the same network for current and target Q-values causes unstable “moving targets”. Soft updates change target slowly.

### Loss / optimizer / stability
- **Chosen:** Huber loss (`SmoothL1Loss`), Adam lr=0.0005, gradient clipping (max norm 1.0), gamma=0.99.
- **Why:** Huber is less sensitive to outliers than MSE; clipping prevents exploding gradients; gamma 0.99 values future safe landing.

### Reward hacking / safety note
- The environment already penalizes engine use and crashing. In real deployment we would also add/validate constraints for hovering/time-wasting behavior (reward hacking risk).

---

## 5) Training runs (important for Q&A)

### Run 1 (initial)
- Command:
  ```bash
  python3 src/train.py --episodes 600 --seed 42 --lr 0.001 --eps-decay 0.995 --model-path models/dqn_lunarlander.pt --out-dir reports
  ```
- Result (training): improved from ~-148 to ~+146 (around ep 500), but final 50-ep avg **124.7**, success **30%**.
- Greedy evaluation (100 eps, epsilon=0): mean reward **26.3**, success **9%**.
- **Why not selected as final:** learned something, but greedy policy was unstable/unreliable.

### Run 2 (selected final)
- Command:
  ```bash
  python3 src/train.py --episodes 800 --seed 42 --lr 0.0005 --eps-decay 0.997 --model-path models/dqn_lunarlander_v2.pt --out-dir reports/run_v2
  ```
- Changes made: lower learning rate (0.0005) + slower epsilon decay (0.997) + more episodes (800).
- **Why:** slower learning/exploration can reduce instability and give the agent more time to see good landings.
- Result (training): final 50-ep avg **167.7**, success **48%** window; best 50-ep avg **182.9**.
- Greedy evaluation (100 eps, epsilon=0): mean reward **174.5**, std **139.4**, success **58%**, best **297.8**, worst **-434.6**.
- **Why selected:** much better and more reliable than Run 1, while still simple DQN.

### Honest interpretation (use this in presentation)
- The agent clearly learns (reward curve goes up).
- It is **not perfect**: some episodes still fail badly.
- This supports the project message: model performance is not the only criterion; real systems need monitoring, safety constraints, and fallback.

---

## 6) Evaluation decision

- **What I added:** `src/evaluate.py` for greedy evaluation (`epsilon=0.0`) over 100 episodes.
- **Why:** training logs include exploration noise; greedy evaluation better shows the learned policy’s actual behavior.
- **Metric used for success:** reward >= 200 (common LunarLander solved/success threshold).

---

## 7) System design decisions

### Digital twin
- **Decision:** use LunarLander as digital twin.
- **Why:** safe/cheap training, repeatable scenarios, no real drone damage.

### Where training happens
- Offline on training server/cloud (or workstation) using simulator and logged data.
- **Why:** training is compute-heavy and not real-time safe.

### Where inference happens
- On edge/onboard drone controller.
- **Why:** landing needs low-latency decisions; cannot depend on network round-trip.

### Update/deployment
- Versioned model, validate in simulation/regression tests, staged rollout/canary, rollback on regression.
- **Why:** prevents unsafe model updates.

---

## 8) Monitoring & ethics decisions

### Monitoring metrics chosen
- Landing success rate, crash/hard-impact rate, fuel/energy use, episode duration, override rate.
- **Why:** directly map to safety, reliability, efficiency, and operator trust.

### Drift/retraining
- Detect drift via rolling metric degradation vs baseline; retrain on drift/new conditions/sim-real gap.
- **Why:** real-world conditions change (payload, wind, sensors, pad layout).

### Safety/fallback
- Abort/hover/return-to-home, human override, grounding after repeated failures.
- **Why:** autonomous policy can fail; safety must not depend only on RL.

### Reward hacking
- Example: hover to avoid crash.
- Mitigation: fuel/time penalties, constraints, max steps, multi-scenario tests.

### Transparency/responsibility
- Log states/actions/Q-values/outcomes; version traceability.
- Operator owns deployment safety; engineers approve releases; humans can intervene.

---

## 9) Files you should know for questions

- **Algorithm:** `src/dqn.py`
- **Training:** `src/train.py`
- **Evaluation:** `src/evaluate.py`
- **Main report:** `reports/technical_report.md`
- **Plots:** `reports/figures/learning_curve.png`, `reports/figures/system_architecture.png`
- **Metrics:** `reports/training_metrics.json`, `reports/eval_greedy.json`
- **Slides:** `slides/rl_drone_landing_presentation.pptx`

---

## 10) Likely Q&A (short answers)

**Q: Why DQN?**  
A: The state is continuous (8 values) and actions are discrete (4 thrusters). DQN approximates Q-values with a neural network.

**Q: What is the state?**  
A: x/y position, x/y velocity, angle, angular velocity, and two leg-contact flags.

**Q: What are the actions?**  
A: Do nothing, fire left engine, fire main engine, fire right engine.

**Q: What does reward mean in business terms?**  
A: Safe landing is rewarded; crash and unnecessary fuel/thrust are penalized — like safe docking with minimal energy/wear.

**Q: Why replay buffer?**  
A: To break correlation between consecutive steps and stabilize learning.

**Q: Why target network?**  
A: To avoid unstable moving targets when computing TD targets.

**Q: Why epsilon-greedy?**  
A: Explore unknown actions early, exploit learned policy later.

**Q: Why did you change epsilon decay / learning rate?**  
A: First run learned but was unstable in greedy evaluation. Slower decay (0.997) and smaller lr (0.0005) improved stability and final performance.

**Q: Is the model perfect?**  
A: No. Greedy eval mean reward is 174.5 with 58% success, but some episodes still fail. That’s why monitoring and fallback are required.

**Q: Where would training/inference run?**  
A: Training offline (server/cloud). Inference on edge/onboard for low-latency control.

**Q: What is reward hacking here?**  
A: Agent might hover to avoid crash penalty. Mitigate with fuel/time penalties, constraints, and tests.

**Q: What happens after repeated failures?**  
A: Abort/hover fallback, human override, ground drone, incident log, retrain and revalidate before redeploy.
