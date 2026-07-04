# SLAM, Field Localization & State Fusion

**Member:** Member 5
**Project:** RoboStriker — Sim-to-Real RL for Autonomous Quadrupedal Football (Unitree Go2 Edu)
**Effort share:** 1/6 of total project effort (equal weighting across the 6-member team)

## Role Overview
Own hardware track B: where the robot is and the assembly of the observation vector the policy consumes. LiDAR work proceeds on real hardware and recorded bags; the fusion node is developed against *mock* perception publishers conforming to the Week-1 topic contract — no live dependency on Member 4.

## Core Responsibilities
1. **Deploy FastLIO2-based SLAM** on the Go2's onboard L1 LiDAR for real-time field localization.
2. **Calibration** — LiDAR–camera–body extrinsics, time synchronization, and the project's TF coordinate-frame tree (frozen Week 1).
3. **Build the state-fusion node** — merge SLAM pose, detection, depth, and proprioception into observation vector v1, byte-for-byte matching what the sim-trained policies expect.
4. **Goal-relative pose and approach-angle estimation** — the accuracy-critical input for directed kicking identified in the proposal.
5. **Foot-force sensor integration** — tactile ball-contact feedback added to the state estimate.
6. **Localization robustness** — drift measurement, relocalization strategy, and staying within the Orin NX compute budget split agreed with Member 4.

## Working Independently
- **Consumes (frozen Week 1):** ROS2 topic contract, TF frame tree, observation-vector schema v1, compute budget split.
- **Produces:** localization stack, fusion node emitting observation vector v1, calibration procedures.
- **No waiting required:** SLAM develops on LiDAR hardware/bags alone. The fusion node runs against a **mock detection publisher** built from the topic contract on day one, swapping in Member 4's recorded bags (Month 3) and live nodes (Months 4–5) with zero code changes. Schema v1 guarantees policy compatibility without talking to Members 1–2.

## Key Deliverables
- FastLIO2 localization stack configured for the Go2 and indoor field
- Calibration procedures and reference calibration files
- State-fusion node + mock perception publisher (shared testing utility)
- Localization accuracy and drift report

## Timeline & Milestones
| Month | Focus |
|-------|-------|
| 1 | LiDAR bring-up; TF tree; mock perception publisher built |
| 2 | FastLIO2 stable; fusion node v1 against mocks |
| 3 | **Observation vector v1 emitted end-to-end from recorded bags** |
| 4 | Approach-angle accuracy tuning; foot-force integration |
| 5–6 | Drift/relocalization validation in the demo space |

## Sync Points (kept minimal)
- **Week 1:** interface freeze (topics, TF frames, obs schema, compute budget)
- **Month 3:** bag exchange with Member 4 (async)
- **Months 4–5:** on-robot integration windows scheduled by Member 6

## Shared Team Duties
- Weekly 30-minute sync; async progress notes otherwise
- Author the "Localization & State Fusion" whitepaper section
- Contribute to the final demo and video at the WSO2 Colombo office
