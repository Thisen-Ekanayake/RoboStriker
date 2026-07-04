# Sim-to-Real Robustness Layer: Domain Randomization, Latency & Evaluation

**Member:** Member 3
**Project:** RoboStriker — Sim-to-Real RL for Autonomous Quadrupedal Football (Unitree Go2 Edu)
**Effort share:** 1/6 of total project effort (equal weighting across the 6-member team)
**Note:** The Isaac Gym simulation environment is already complete; this role wraps it, without touching its internals.

## Role Overview
Own the reality gap — the project's primary research focus — packaged as standalone environment *wrappers* and an evaluation harness. Because everything ships as plug-in configs, this role develops fully in parallel with both policy tracks and is validated using any baseline checkpoint.

## Core Responsibilities
1. **Domain-randomization wrapper across five families** — floor friction (µ ∈ [0.3, 1.2]), robot mass ±15%, motor strength ±10%, random push impulses every 2–5 s, and ball contact stiffness (carpet vs. tile).
2. **Ball-physics randomization** — restitution coefficient and surface drag presets per surface type, coupled to the multi-surface scenes.
3. **Latency wrapper** — configurable control-delay buffer (uniform 1–3 timesteps at 50 Hz) plus fixed-length action-history observation augmentation.
4. **Actuator model** — voltage-dependent torque loss as batteries deplete, calibrated from Go2 specifications and bench measurements.
5. **Robustness evaluation harness** — replace binary success rate with a failure-mode taxonomy, perturbation sweeps, and dashboards showing *where and why* policies fail.
6. **Sim-to-real gap analysis** — consume hardware trial logs (delivered asynchronously by Member 6) to quantify discrepancies and iterate randomization ranges.

## Working Independently
- **Consumes (frozen Week 1):** environment wrapper API, observation-vector schema v1.
- **Produces:** DR + latency wrapper package (config-flag activated), robustness harness, gap-analysis reports.
- **No waiting required:** wrappers and the harness are developed and unit-tested against a public/baseline Go2 locomotion checkpoint — no dependency on Members 1–2's training progress. Hardware logs arrive later as files; no live coordination needed.

## Key Deliverables
- Versioned DR/latency wrapper package with documentation
- Actuator model module and calibration notes
- Robustness evaluation harness with failure-mode dashboards
- Sim-to-real gap analysis report (core whitepaper contribution)

## Timeline & Milestones
| Month | Focus |
|-------|-------|
| 1 | Wrapper architecture; friction/mass/push randomization live |
| 2 | Ball physics + latency wrapper; actuator model v1 |
| 3 | **Wrapper package v1 released to both policy tracks**; harness v1 |
| 4 | Perturbation sweeps on frozen checkpoints; range iteration |
| 5–6 | Gap analysis from hardware logs; final robustness benchmarks |

## Sync Points (kept minimal)
- **Week 1:** interface freeze (wrapper API, config schema)
- **Month 3:** wrapper handoff to Members 1–2 (versioned release, not a meeting)
- **Months 4–5:** hardware log drops from Member 6 for gap analysis

## Shared Team Duties
- Weekly 30-minute sync; async progress notes otherwise
- Author the "Sim-to-Real Methodology & Evaluation" whitepaper section
- Contribute to the final demo and video at the WSO2 Colombo office
