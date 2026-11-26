# MFoR Chapter 7 — Trajectory Generation

*Mathematical Foundations of Robotics · follows Craig, Ch. 7.* The scope follows the revised [syllabus](../../SYLLABUS.md).

**Status: complete at reference depth** — three notebooks. A robot must be told, hundreds of times per second, where each
joint or the tool should be *now*. This chapter separates the **path** (the geometry) from the **trajectory** (the path together
with a time law), derives the polynomial time laws from their boundary conditions, joins points by via points and splines, and
treats Cartesian paths with orientation interpolation.

## Notebooks

| Notebook | Topics | Status |
|:--|:--|:--|
| [7.1 Joint-Space Polynomial Trajectories](7.1-joint-space-polynomial-trajectories.ipynb) | path versus trajectory; cubic and quintic polynomials from boundary conditions | ✅ written |
| [7.2 Via Points and Splines](7.2-via-points-and-splines.ipynb) | via points; cubic splines through several points | ✅ written |
| [7.3 Cartesian Paths, Orientation Interpolation and Time Scaling](7.3-cartesian-paths-and-slerp.ipynb) | straight-line paths; the quintic time law; SLERP of orientation; the singularity check of a Cartesian path | ✅ written |

## Where the textbooks cover this

| Topic | Textbook (chapter level) |
|:--|:--|
| Joint-space polynomials, via points | Craig, Ch. 7; Spong, Hutchinson & Vidyasagar, Ch. 5 |
| Cartesian paths, orientation interpolation | Craig, Ch. 7; Siciliano et al., Ch. 4 |

## Scope

Not covered in this chapter, by design: the time-optimal and run-time generation of trajectories beyond Craig's description, and the
execution of trajectories on arm models in simulation as a separate topic.

See the [syllabus](../../SYLLABUS.md) for the full plan and [docs/STYLE_GUIDE.md](../../docs/STYLE_GUIDE.md) for the format.
