# Syllabus and chapter plan

This file is the master plan of the repository. It is a **reference guide for master's students**: it explains the concepts
the way a textbook does, at postgraduate introductory depth. It is not a production-grade system, and it does not follow
side topics that lie outside the course. The scope of the guide is set by Craig's *Introduction to Robotics*:
**MFoR follows Craig Chapters 1–8 (with 12–13 treated conceptually) and RMC follows Craig Chapters 9–11.**

Status symbols: ✅ written and verified · ⬜ planned · ➖ out of scope (see [§4](#4-out-of-scope)).

## 1. Depth standard

* Two to four notebooks per chapter, each about two to three hours of study.
* Each notebook: the concept, a worked derivation, a figure, the worked examples and exercises with answers, and a summary.
* Simulation (MuJoCo or a real robot model) only where one cross-check makes a concept concrete. No long simulation campaigns and no
  full case studies of particular robots.
* Every number in the text is recomputed in the notebook, as [docs/STYLE_GUIDE.md](docs/STYLE_GUIDE.md) requires.

## 2. Reading guide

* Start with the [Mathematics Primer](math-primer/README.md) if linear algebra, trigonometry, ODEs or Laplace transforms feel rusty.
* Follow MFoR chapters in order. RMC assumes MFoR Chapters 2, 3, 5 and 6.
* Each notebook has a Colab badge and runs locally ([installation guide](docs/INSTALLATION.md)).

## 3. Coverage of Craig's chapters

| Craig chapter | Where in this repository | Status |
|:--|:--|:--|
| 1 Introduction | MFoR 1 | ✅ done |
| 2 Spatial descriptions and transformations | MFoR 2 (2.1–2.5) | ✅ done |
| 3 Manipulator kinematics | MFoR 3 (3.1–3.3) | ✅ done |
| 4 Inverse manipulator kinematics | MFoR 4 (4.1–4.2) | ✅ done |
| 5 Jacobians: velocities and static forces | MFoR 5 (5.1–5.3) | ✅ done |
| 6 Manipulator dynamics | MFoR 6 (6.1–6.2) | ✅ done |
| 7 Trajectory generation | MFoR 7 (7.1–7.3) | ✅ done |
| 8 Manipulator mechanism design | MFoR 8 (8.1) | ✅ done |
| 9 Linear control of manipulators | RMC 1 and RMC 2 | ✅ done |
| 10 Nonlinear control of manipulators | RMC 3 and RMC 4 | ✅ done |
| 11 Force control of manipulators | RMC 5 | ✅ done |
| 12–13 Robot programming and off-line programming | MFoR 9 (9.1, conceptual) | ✅ done |

## 4. Out of scope

These topics are not in Craig's Chapters 1–13 as the course uses them. They are not planned for this guide, and they should not be
started without a decision from the repository owner. Notebooks that already exist stay in place.

* **MFoR:** screw theory and the product of exponentials (2.6, 3.4); practice-problem collections (2.7, 3.5, 4.5, 5.5, 7.4);
  closed chains and parallel mechanisms (beyond Craig 8); motion planning and collision avoidance (MFoR 11); the Baxter and NAO
  case studies, and the OP3 humanoid and safety studies (MFoR 8 in its earlier form).
* **RMC:** teleoperation and master–slave control (RMC 6); optimal, predictive and learning-based control (RMC 7; the existing notebook
  7.1 on LQR is kept as an extra, but no further notebooks are planned); sensing and visual servoing (RMC 8); underactuated and mobile
  systems (RMC 9).

## 5. Plan by chapter

### Part A — MFoR: Mathematical Foundations of Robotics (Craig 1–8, 12–13)

**Chapter 1 — Introduction, joints and degrees of freedom ✅** (`MFoR/01-introduction-and-degrees-of-freedom/`)
1.1 Robots, links and joints ✅ · 1.2 A tour of real robots ✅ · 1.3 Degrees of freedom and Grübler's formula ✅ ·
1.4 Configuration space ✅ · 1.5 Spaces of a robot and its workspace ✅

**Chapter 2 — Spatial descriptions and transformations ✅** (`MFoR/02-spatial-descriptions-and-transformations/`)
2.1 Positions, orientations and frames ✅ · 2.2 Mappings and operators ✅ · 2.3 Homogeneous transformations ✅ ·
2.4 Fixed angles and Euler angles ✅ · 2.5 Angle–axis and quaternions ✅

**Chapter 3 — Forward kinematics** (`MFoR/03-forward-kinematics/`)
3.1 Link parameters and frame assignment ✅ · 3.2 Worked manipulators: planar 2R and SCARA, symbolic and checked ✅ ·
3.3 One industrial arm (UR5e): D-H model verified against the simulator ✅

**Chapter 4 — Inverse kinematics** (`MFoR/04-inverse-kinematics/`)
4.1 Solvability ✅ · 4.2 Closed-form solutions: the planar 2R branches, decoupling and the spherical wrist ✅

**Chapter 5 — Velocity kinematics, Jacobians and statics** (`MFoR/05-velocity-kinematics-and-statics/`)
5.1 Velocity of rigid bodies and propagation ✅ · 5.2 The manipulator Jacobian ✅ ·
5.3 Singularities, manipulability and statics (τ = JᵀF) ✅

**Chapter 6 — Manipulator dynamics** (`MFoR/06-manipulator-dynamics/`)
6.1 Mass distribution and the inertia tensor ✅ · 6.2 Lagrangian and Newton–Euler dynamics of an arm, with the properties of M(q) and C(q,q̇) ✅

**Chapter 7 — Trajectory generation** (`MFoR/07-trajectory-generation/`)
7.1 Joint-space polynomial trajectories ✅ · 7.2 Via points and splines ✅ · 7.3 Cartesian paths, SLERP and time scaling ✅

**Chapter 8 — Manipulator mechanism design** (`MFoR/08-mechanism-design/`)
8.1 Workspace, torques and gear ratios for a designed arm ✅

**Chapters 12–13 — Programming and off-line programming** (`MFoR/09-programming-and-off-line-programming/`)
9.1 Levels of robot programming and off-line programming, conceptually ✅ (no software system)

### Part B — RMC: Robot Motion Control (Craig 9–11)

**Chapter 1 — Control-systems foundations ✅** (Craig 9.2–9.4; the classical background)
1.1 Modelling a robot joint ✅ · 1.2 Time response, stability and steady-state error ✅ · 1.3 Root locus, frequency response and margins ✅ ·
1.4 PID control ✅ · 1.5 State-space design ✅

**Chapter 2 — Independent-joint control ✅** (Craig 9.5–9.10)
2.1 The single-joint model ✅ · 2.2 Set-point control: P, PD, PID and the disturbance offset of gravity (9.4, 9.7, 9.9) ✅ ·
2.3 Control-law partitioning and trajectory following (9.5, 9.6) ✅ · 2.4 Digital implementation and the industrial controller
architecture (9.8, 9.10) ✅

**Chapter 3 — Lyapunov and model-based control ✅** (Craig 10.2, 10.4, 10.5, 10.7)
3.1 Lyapunov stability ✅ · 3.2 Computed-torque control and PD with gravity compensation (10.4) ✅ ·
3.3 Coupling and practical considerations (10.3, 10.5) ✅

**Chapter 4 — Cartesian and adaptive control ✅** (Craig 10.8, 10.9)
4.1 Cartesian-based (operational-space) control (10.8) ✅ · 4.2 Adaptive control of a manipulator (10.9) ✅

**Chapter 5 — Force and hybrid control ✅** (Craig 11)
5.1 Constrained motion and force control of a contact (11.2–11.5) ✅ ·
5.2 Hybrid position/force control and current industrial schemes (11.6–11.7) ✅

**Existing notebook kept as extra:** 7.1 Linear-quadratic regulation (`RMC/07-optimal-predictive-and-learning-control/`). No further
notebooks are planned in that chapter.

## 6. Craig Chapters 9–11, section by section

| Craig section | RMC notebook that covers it | Status |
|:--|:--|:--|
| 9.2 Feedback and closed-loop control | RMC 1.1–1.2 | ✅ |
| 9.3 Second-order linear systems | RMC 1.2 | ✅ |
| 9.4 Control of second-order systems | RMC 1.4, 2.2 | ✅ |
| 9.5 Control-law partitioning | RMC 2.3 | ✅ |
| 9.6 Trajectory-following control | RMC 2.3 | ✅ |
| 9.7 Disturbance rejection | RMC 2.2 | ✅ |
| 9.8 Continuous vs discrete-time control | RMC 2.4 | ✅ |
| 9.9 Modelling and control of a single joint | RMC 2.1 ✅, 2.2 | ✅ |
| 9.10 Architecture of an industrial-robot controller | RMC 2.4 | ✅ |
| 10.2 Nonlinear and time-varying systems | RMC 3.1 | ✅ |
| 10.3 Multi-input, multi-output systems | RMC 3.3 | ✅ |
| 10.4 The control problem for manipulators | RMC 3.2 | ✅ |
| 10.5 Practical considerations | RMC 3.3 | ✅ |
| 10.6 Current industrial-robot control systems | RMC 2.4 | ✅ |
| 10.7 Lyapunov stability analysis | RMC 3.1 | ✅ |
| 10.8 Cartesian-based control systems | RMC 4.1 | ✅ |
| 10.9 Adaptive control | RMC 4.2 | ✅ |
| 11.2 Industrial robots in assembly | RMC 5.1 | ✅ |
| 11.3 Partially constrained tasks | RMC 5.1 | ✅ |
| 11.4 The hybrid position/force control problem | RMC 5.2 | ✅ |
| 11.5 Force control of a mass–spring system | RMC 5.1 | ✅ |
| 11.6 The hybrid position/force control scheme | RMC 5.2 | ✅ |
| 11.7 Current industrial-robot control schemes | RMC 5.2 | ✅ |

The Craig section titles follow the third edition as recorded in the research notes; check them against your copy.

## Appendix — Mathematics Primer ✅

[`math-primer/`](math-primer/README.md): vectors; matrices; eigenvalues, SVD and least squares; trigonometry and atan2;
calculus and differential equations; Laplace transforms and linear systems; numerical methods; Lagrangian mechanics.

## How this plan was revised

The plan was reduced in line with the owner's instruction that the guide is a postgraduate reference and not a production system.
The section list of Craig's Chapters 1–13 sets the scope. Topics that lie outside it are listed in [§4](#4-out-of-scope) and are not
planned, so that no effort goes into side topics. The IIIT Allahabad course outlines (course codes IT 4020 and IT 4030, from public
search results) and the lecture playlists are used only to check that the Craig-based scope covers the courses.
