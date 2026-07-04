# ROS2 Middleware, Deployment, Safety & Demo

**Member:** Member 6
**Project:** RoboStriker — Sim-to-Real RL for Autonomous Quadrupedal Football (Unitree Go2 Edu)
**Effort share:** 1/6 of total project effort (equal weighting across the 6-member team)

## Role Overview
Own hardware track C: the bridge between AI and motors, plus safety, real-world testing, and the demo. Built dependency-free from day one using a dummy policy and mock observation publisher, so the entire motor pathway is proven long before any trained checkpoint exists.

## Core Responsibilities
1. **Build the ROS2 bridge** between the Python AI stack and the Go2's low-level motor SDK, using raw motor command injection to bypass the default locomotion stack.
2. **Real-time 50 Hz control loop** — onboard inference slot, watchdog timers, and measurement of actual control latency (5–20 ms class), with logs delivered as file drops to Member 3.
3. **Deployment toolkit** — checkpoint loader for the frozen format, observation/action scaling parity checks, and launch scripts; exercised first with a **dummy policy** (stand, scripted gait).
4. **Kick-handoff runtime switch** — implement the sub-policy switch per Member 2's one-page handoff spec, testable with scripted trigger signals.
5. **Safety and staged test protocol** — e-stop, harness/gantry staging, and the campaign ladder (stand → walk → dribble → directed kick) at the WSO2 Colombo office; owns robot scheduling so hardware time never becomes a bottleneck for Members 4–5.
6. **Demo and dissemination** — orchestrate the full autonomous demo, lead the production video, and document the reusable AI-inference-to-hardware middleware patterns relevant to WSO2 (Ballerina, Choreo).

## Working Independently
- **Consumes (frozen Week 1):** checkpoint format, observation-vector schema v1, ROS2 topic contract, handoff signal definition.
- **Produces:** bridge middleware, deployment toolkit, safety protocol, hardware logs, demo.
- **No waiting required:** the dummy policy and a mock observation publisher (shared with Member 5's utility) validate the entire SDK → motor pathway in Month 1–2, with no trained checkpoint, no perception, and no SLAM needed. Real components slot in later without code changes.

## Key Deliverables
- ROS2 ↔ Go2 SDK middleware bridge (reusable pattern documented for WSO2)
- Deployment toolkit and dummy-policy test suite
- Safety checklist, robot scheduling calendar, staged test reports + latency logs
- Full autonomous demo, production video, integration-patterns writeup

## Timeline & Milestones
| Month | Focus |
|-------|-------|
| 1 | SDK bring-up; bridge architecture; e-stop and safety rig |
| 2 | **Motor pathway proven with dummy policy at 50 Hz** |
| 3 | Checkpoint loader dry-run with Member 1's early policy (async handoff) |
| 4 | First real-world locomotion/dribble trials; latency logs to Member 3 |
| 5–6 | Kick trials, full autonomous demo, video, patterns writeup |

## Sync Points (kept minimal)
- **Week 1:** interface freeze (checkpoint format, obs schema, topics, handoff signal)
- **Month 3:** dry-run checkpoint exchange with Member 1 (async)
- **Months 4–5:** scheduled on-robot integration windows for Members 4–5

## Shared Team Duties
- Weekly 30-minute sync; async progress notes otherwise
- Author the "Deployment & Middleware Integration" whitepaper section
- Lead coordination of the final demo and video at the WSO2 Colombo office
