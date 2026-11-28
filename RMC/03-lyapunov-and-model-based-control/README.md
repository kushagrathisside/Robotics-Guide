# RMC — Chapter 3: Lyapunov Stability and Model-Based Control

**Status: complete at reference depth** — three notebooks, following Craig Chapter 10 (sections 10.2, 10.4, 10.5, 10.7).
The scope follows the revised [syllabus](../../SYLLABUS.md).

This chapter moves from the single joint to the whole manipulator. It introduces Lyapunov's direct method and the
PD and computed-torque laws that it justifies, and it shows how coupling and model error affect them.

## Learning path and notebooks

| Notebook | Topics | Time | Prerequisites | Status |
|:--|:--|:--|:--|:--|
| [3.1 Lyapunov stability and passivity](3.1-lyapunov-stability.ipynb) | definitions, direct method, LaSalle's principle, passivity; an energy balance for a pendulum | ~3 h | RMC Chapter 1, MFoR Chapter 6 | ✅ written |
| [3.2 Computed-torque control of a manipulator](3.2-computed-torque-control.ipynb) | the manipulator equations, PD with gravity compensation and its Lyapunov proof, computed torque and feedback linearisation, the effect of a model error | ~2 h | 3.1 | ✅ written |
| [3.3 Coupling and practical considerations](3.3-coupling-and-practical-considerations.ipynb) | joint coupling and configuration-dependent inertia, decentralised control versus computed torque at slow and fast motion, friction, actuator limits, sampling | ~2 h | 3.2 and Chapter 2 | ✅ written |

## Where the textbooks cover this

| Topic | Textbook (chapter level) |
|:--|:--|
| Lyapunov stability, LaSalle | Craig, Ch. 10; Slotine & Li, *Applied Nonlinear Control* |
| PD with gravity compensation; computed torque | Craig, Ch. 10; Spong, Hutchinson & Vidyasagar, Ch. 8 |
| Coupling and decentralised control | Craig, Ch. 10; Lynch & Park, Ch. 11 |

See the [syllabus](../../SYLLABUS.md) for the full plan and [docs/STYLE_GUIDE.md](../../docs/STYLE_GUIDE.md) for the format.
