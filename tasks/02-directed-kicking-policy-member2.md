# Directed Kicking & Kick Sub-Policy

**Member:** Member 2
**Project:** RoboStriker — Sim-to-Real RL for Autonomous Quadrupedal Football (Unitree Go2 Edu)
**Effort share:** 1/6 of total project effort (equal weighting across the 6-member team)
**Note:** The Isaac Gym simulation environment is already complete; this role trains inside it from day one.

## Role Overview
Own simulation training track B: the dedicated kick sub-policy and the directed-kicking accuracy problem the proposal identifies as under-studied with no established benchmark. Trained in isolation from the dribbling policy so both tracks run simultaneously.

## Core Responsibilities
1. **Isolated kick-training scenarios** — script randomized approach states (robot pose, ball position, alignment) so the kick skill trains without needing Member 1's dribbling policy upstream.
2. **Train the kick sub-policy** — front-limb leg-swing extension with lateral CoM shift, rewarded for ball speed and stability through the strike.
3. **Directed-kick accuracy** — goal-direction reward with noise injected into simulated self-localisation and approach angle, so accuracy survives real hardware noise.
4. **Build the directed-kicking benchmark** — angular error vs. goal across distances, angles, and surfaces; this fills the "no established benchmark" gap and anchors the whitepaper.
5. **Define the handoff contract** — the learned trigger condition (ball within 15 cm and robot aligned) published as a simple, versioned spec that Member 1's policy emits and Member 6's runtime consumes.
6. **Anti-hacking safeguards for kick rewards** — termination and posture constraints preventing degenerate strikes (e.g., falling into the ball).

## Working Independently
- **Consumes (frozen Week 1):** observation-vector schema v1, action space & scaling, checkpoint format.
- **Produces:** kick checkpoint, handoff-condition spec, accuracy benchmark suite.
- **No waiting required:** scripted approach initializations replace the dribbling policy entirely during training — no dependency on Member 1's progress. Sim ground-truth stands in for perception/SLAM. Member 3's wrappers arrive later as config flags.

## Key Deliverables
- Kick sub-policy checkpoint (open-source release candidate)
- Handoff-condition specification document (one page, versioned)
- Directed-kicking accuracy benchmark and results tables
- Kick reward design and ablation notes

## Timeline & Milestones
| Month | Focus |
|-------|-------|
| 1 | Kick scenario scripting; first strike behaviors |
| 2 | Reliable strikes; CoM-shift stability through contact |
| 3 | Directed accuracy under injected noise; benchmark v1 |
| 4 | Kick under full DR/latency wrappers; handoff spec finalized |
| 5–6 | Hardware-informed retuning; benchmark results for whitepaper |

## Sync Points (kept minimal)
- **Week 1:** interface freeze, including the handoff signal definition
- **Month 3:** mid-project checkpoint — verify handoff spec against Member 1's policy outputs and Member 6's runtime switch (both via mocks)
- **Months 4–5:** hardware kick trials feedback loop

## Shared Team Duties
- Weekly 30-minute sync; async progress notes otherwise
- Author the "Directed Kicking & Benchmark" whitepaper section
- Contribute to the final demo and video at the WSO2 Colombo office
