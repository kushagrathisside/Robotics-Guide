# Chapter 6 — Manipulator Dynamics

*Mathematical Foundations of Robotics · follows Craig, Ch. 6.* The scope follows the revised [syllabus](../../SYLLABUS.md).

**Status: complete at reference depth** — two notebooks. The tested library module `rgkit/dynamics.py` supports the
MuJoCo cross-checks of Notebook 6.1.

## Notebooks

| Notebook | Topics | Time | Prerequisites | Status |
|:--|:--|:--|:--|:--|
| [6.1 Mass Distribution and the Inertia Tensor](6.1-mass-distribution-and-the-inertia-tensor.ipynb) | centre of mass, inertia tensor, principal axes, parallel-axis theorem, composite bodies | 2.5 h | Ch. 2 | ✅ written |
| [6.2 Lagrangian and Newton–Euler Dynamics of an Arm](6.2-lagrangian-and-newton-euler-dynamics.ipynb) | the energy of a planar two-link arm; Lagrange's equations; the recursive Newton–Euler inverse dynamics; agreement of the two; properties of $M$, $C$, $g$ | 2–3 h | 6.1 | ✅ written |

## Where the textbooks cover this

| Topic | Textbook (chapter level) |
|:--|:--|
| Inertia tensor, centre of mass | Craig, Ch. 6; Spong, Hutchinson & Vidyasagar, Ch. 6 |
| Lagrangian and Newton–Euler dynamics, properties | Craig, Ch. 6; Siciliano et al., Ch. 7; Lynch & Park, Ch. 8 |

## Scope

Not covered in this chapter, by design: friction and gearing as separate topics (they appear in RMC Chapter 1), and forward dynamics with
numerical integration. The dynamics of the joints as control plants are developed in RMC Chapters 1–3.

See the [syllabus](../../SYLLABUS.md) for the full plan and [docs/STYLE_GUIDE.md](../../docs/STYLE_GUIDE.md) for the format.
