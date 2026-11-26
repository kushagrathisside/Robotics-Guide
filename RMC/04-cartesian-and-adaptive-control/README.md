# RMC — Chapter 4: Cartesian and Adaptive Control

**Status: complete at reference depth** — two notebooks, following Craig Chapter 10 (sections 10.8 and 10.9). The scope follows
the revised [syllabus](../../SYLLABUS.md).

This chapter writes the control of a manipulator in the coordinates in which the task is specified, and it treats the case in
which the model parameters are unknown.

| Notebook | Topics | Time | Status |
|:--|:--|:--|:--|
| [4.1 Operational-Space (Cartesian-Based) Control](4.1-operational-space-control.ipynb) | task-space dynamics with $\Lambda$, $\mu$, $p$; the operational-space law; its error dynamics; comparison with task-space PD on a circular path | ~2 h | ✅ written |
| [4.2 Adaptive Control of a Manipulator](4.2-adaptive-control.ipynb) | linearity in the parameters; the Slotine–Li law; persistent excitation; a payload the controller does not know about | ~2 h | ✅ written |

## Where the textbooks cover this

| Topic | Textbook (chapter level) |
|:--|:--|
| Cartesian-based control | Craig, *Introduction to Robotics*, Ch. 10; Khatib (1987) |
| Adaptive control of manipulators | Craig, Ch. 10; Slotine & Li (1987); Slotine & Li, *Applied Nonlinear Control*, Ch. 6 |

See the [syllabus](../../SYLLABUS.md) for the full plan and [docs/STYLE_GUIDE.md](../../docs/STYLE_GUIDE.md) for the format.
