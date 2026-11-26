# RMC — Chapter 2: Independent-Joint Control

**Status: complete at reference depth** — four notebooks, following Craig Chapter 9 (sections 9.4–9.10). The scope follows
the revised [syllabus](../../SYLLABUS.md): concepts and a single check per topic, not production tuning.

This chapter treats each robot joint as an independent servo, and asks how a controller acting on one joint's own angle
behaves, what gravity and loads do to it, how the desired motion is partitioned between a model and a servo, and how the
computer implements it.

| Notebook | Topics | Time | Status |
|:--|:--|:--|:--|
| [2.1 The Single-Joint Model: Actuator, Gearing and Disturbances](2.1-the-single-joint-model.ipynb) | actuator, gearing, effective inertia and damping; coupling and gravity as disturbances | ~3 h | ✅ written |
| [2.2 Set-Point Control: P, PD and PID Action on a Joint](2.2-set-point-control.ipynb) | P and PD closed loops; the gravity offset and the load offset; critical damping; integral action and its stability limit | ~2 h | ✅ written |
| [2.3 Trajectory Following: Control-Law Partitioning and Feedforward](2.3-trajectory-following.ipynb) | model-based and servo parts of the control law; tracking error of feedback alone; feedforward and its model error | ~2 h | ✅ written |
| [2.4 Digital Implementation and the Industrial Controller Architecture](2.4-digital-implementation-and-industrial-architecture.ipynb) | zero-order hold and sample time; exact discrete stability test; nested current, velocity and position loops | ~2 h | ✅ written |

## Where the textbooks cover this

| Topic | Textbook (chapter level) |
|:--|:--|
| Single-joint model, gravity and disturbances | Craig, *Introduction to Robotics*, Ch. 9 |
| P, PD and PID set-point control; integral action | Craig, Ch. 9; Ogata, *Modern Control Engineering* |
| Control-law partitioning, trajectory following | Craig, Ch. 9 |
| Digital implementation; industrial architecture | Craig, Ch. 9 |

See the [syllabus](../../SYLLABUS.md) for the full plan and [docs/STYLE_GUIDE.md](../../docs/STYLE_GUIDE.md) for the format.
