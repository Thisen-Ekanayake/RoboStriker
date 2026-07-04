# Vision Perception: Ball & Goal Detection + Depth Estimation

**Member:** Member 4
**Project:** RoboStriker — Sim-to-Real RL for Autonomous Quadrupedal Football (Unitree Go2 Edu)
**Effort share:** 1/6 of total project effort (equal weighting across the 6-member team)

## Role Overview
Own hardware track A: everything camera-side. Detection and depth run entirely against the physical cameras and recorded data, with outputs published to frozen ROS2 topic contracts — so this workstream never blocks on, or is blocked by, the RL or SLAM tracks.

## Core Responsibilities
1. **Dataset creation** — collect and annotate ball/goalpost imagery across lighting conditions, floor surfaces, distances, and angles; apply augmentation.
2. **Train and fine-tune YOLOv8-nano** for ball and goalpost detection.
3. **Edge deployment on the Jetson Orin NX 16GB** — TensorRT/ONNX optimization sustaining ≥15 FPS within the compute budget agreed with Member 5 in Week 1.
4. **RealSense D435i integration** — close-range ball distance estimation providing the 15 cm kick-trigger signal.
5. **Publish to the frozen ROS2 topic contract** — detection and depth messages validated standalone with rosbag replay, so downstream consumers integrate without live coordination.
6. **Robustness testing** — motion blur, partial occlusion, variable lighting; publish a characterized failure-case log.

## Working Independently
- **Consumes (frozen Week 1):** ROS2 topic contract (message types, rates, frame IDs), Orin NX compute budget split.
- **Produces:** detection + depth ROS2 nodes, trained detector, dataset.
- **No waiting required:** works directly with cameras and recorded bags from day one. Needs no policy, no SLAM, no bridge — correctness is proven by publishing contract-conformant messages against recorded scenes. Member 5 tests fusion against these same bags asynchronously.

## Key Deliverables
- Annotated dataset and annotation tooling
- Trained YOLOv8-nano weights and training recipe
- Optimized Jetson deployment pipeline meeting ≥15 FPS
- Perception ROS2 nodes + recorded validation bags + performance report

## Timeline & Milestones
| Month | Focus |
|-------|-------|
| 1 | Camera bring-up; dataset collection; topic contract conformance stubs |
| 2 | Detector v1 trained; first Jetson deployment |
| 3 | **≥15 FPS onboard; validated bags published for Member 5** |
| 4 | Kick-trigger distance signal validated at 15 cm range |
| 5–6 | Robustness hardening for demo lighting at the WSO2 office |

## Sync Points (kept minimal)
- **Week 1:** interface freeze (ROS2 topics, frame IDs, compute budget)
- **Month 3:** bag exchange with Member 5 (async file drop, not a meeting)
- **Months 4–5:** on-robot integration windows scheduled by Member 6

## Shared Team Duties
- Weekly 30-minute sync; async progress notes otherwise
- Author the "Vision Perception" whitepaper section
- Contribute to the final demo and video at the WSO2 Colombo office
