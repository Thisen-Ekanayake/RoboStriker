# Locomotion & Dribbling Policy Training

**Member:** Member 1
**Project:** RoboStriker — Sim-to-Real RL for Autonomous Quadrupedal Football (Unitree Go2 Edu)
**Effort share:** 1/6 of total project effort (equal weighting across the 6-member team)
**Note:** The Isaac Gym simulation environment is already complete; this role trains inside it from day one.

## Role Overview
Own simulation training track A: the main policy that walks, tracks the ball, and dribbles it across the field. Runs fully in the finished simulation environment, in parallel with the kick track (Member 2) and the robustness layer (Member 3).

## Core Responsibilities
1. **Own the PPO training pipeline** for the locomotion/dribbling policy — two-layer MLP with LSTM history encoding, as specified in the proposal.
2. **Base locomotion reward** — upright posture and gait stability terms, plus the energy penalty r_energy = −α Σᵢ τᵢ² q̇ᵢ tuned for smooth, hardware-safe gaits.
3. **Dribbling task rewards** — ball proximity and ball-velocity-toward-goal terms layered on the base reward, trained across the multi-surface scenes.
4. **Reward-hacking prevention** — height-threshold episode termination and posture-stability constraints; monitor training for degenerate behaviors (e.g., ground rolling).
5. **Train with the robustness layer enabled** — consume Member 3's domain-randomization and latency wrappers as config flags (no code coupling); rerun training when wrapper versions update.
6. **Export checkpoints in the frozen checkpoint format**, with documented observation/action scaling so deployment (Member 6) needs no back-and-forth.

## Working Independently
- **Consumes (frozen Week 1):** observation-vector schema v1, action space & scaling, checkpoint format.
- **Produces:** locomotion + dribbling checkpoints; reward module for track A.
- **No waiting required:** the environment is done, so training starts immediately. Early training runs proceed *without* the robustness wrappers; Member 3's wrappers are later enabled by config flag. No dependency on perception, SLAM, or hardware — the sim provides ground-truth observations matching schema v1.

## Key Deliverables
- PPO codebase and training playbook for track A
- Locomotion + dribbling checkpoints (open-source release candidates)
- Reward ablation notes and anti-hacking safeguards documentation

## Timeline & Milestones
| Month | Focus |
|-------|-------|
| 1 | Stable baseline locomotion; energy penalty tuned |
| 2 | Ball tracking and dribbling behavior emerging |
| 3 | Robust dribbling under full DR/latency wrappers |
| 4 | Checkpoint freeze candidates; retrain from hardware findings |
| 5–6 | Final policy freeze; support demo runs |

## Sync Points (kept minimal)
- **Week 1:** interface freeze (obs schema, action scaling, checkpoint format, kick-handoff signal name)
- **Month 3:** mid-project integration checkpoint — dry-run a checkpoint through Member 6's bridge with mock observations
- **Months 4–5:** hardware feedback loop for retraining

## Shared Team Duties
- Weekly 30-minute sync; async progress notes otherwise
- Author the "Locomotion & Dribbling Policy" whitepaper section
- Contribute to the final demo and video at the WSO2 Colombo office
