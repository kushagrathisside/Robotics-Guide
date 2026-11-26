# RMC — Chapter 1: Control-Systems Foundations

**Status: complete** — all five notebooks are written and build against the shared library. The notebooks were executed with
MuJoCo rendering through EGL, and every worked example and exercise answer is checked in the notebook.

This chapter gives the classical and state-space tools that the rest of *Robot Motion Control* uses. Each notebook takes one
robot joint, the motor-driven link of Notebook 1.1, and asks a control question about it. The later chapters reuse the same
joint, so the models and the notation introduced here appear again throughout the course.

## Learning path

Follow the notebooks in order. Notebook 1.1 builds the model, and Notebooks 1.2 to 1.5 each use it.

1. Model the joint as a transfer function and a state-space system, and check the model against MuJoCo.
2. Read the time response of a loop from its poles, and decide stability with the Routh–Hurwitz test.
3. Shape the loop with the root locus, Bode and Nyquist plots, and the lead compensator.
4. Design PID control, including the tuning rules and the anti-windup and derivative-filter details.
5. Place the poles or minimise a quadratic cost with state feedback, and build an observer.

| Notebook | Topics | Time | Prerequisites | Status |
|:--|:--|:--|:--|:--|
| [1.1 Modelling a Robot Joint](1.1-modelling-a-robot-joint.ipynb) | transfer functions, block diagrams, DC-motor joint with gearing, state space, linearisation with gravity, MuJoCo `dcmotor` cross-check | ~3 h | MFoR 1, maths primer M5–M6 | ✅ written |
| [1.2 Time Response, Stability and Steady-State Error](1.2-time-response-stability-and-steady-state-error.ipynb) | first- and second-order step responses, poles and modes, Routh–Hurwitz, system type and error constants, gravity offset of a MuJoCo joint | ~3 h | Notebook 1.1 | ✅ written |
| [1.3 The Root-Locus Method, Frequency Response and Margins](1.3-root-locus.ipynb) | root-locus construction, design by damping ratio, Bode plots, gain and phase margins, Nyquist criterion, lead compensation, frequency response of a MuJoCo joint | ~3 h | Notebooks 1.1–1.2 | ✅ written |
| [1.4 PID Control](1.4-pid-control.ipynb) | PID law, effect of each term, design from P to PID, Ziegler–Nichols rules, filtered derivative, anti-windup, integral action removing the gravity offset in MuJoCo | ~3 h | Notebooks 1.2–1.3 | ✅ written |
| [1.5 State-Space Design](1.5-state-space-design.ipynb) | state-space model of the joint, controllability and observability, pole placement, LQR, observers, state feedback on the MuJoCo joint | ~3 h | Notebooks 1.1–1.4 | ✅ written |

## Previews

![1.1-linearisation-swing](assets/1.1-linearisation-swing.gif)

## Where the textbooks cover this

| Topic | Textbook (chapter level) |
|:--|:--|
| Transfer functions, block diagrams, DC-motor model | Ogata, *Modern Control Engineering*; Nise, *Control Systems Engineering* |
| Time response, Routh–Hurwitz, steady-state error | Ogata; Franklin, Powell & Emami-Naeini |
| Root locus, Bode and Nyquist, margins, lead compensation | Ogata; Franklin, Powell & Emami-Naeini |
| PID control and tuning | Åström & Murray, *Feedback Systems*; Ogata |
| State space, pole placement, LQR, observers | Ogata; Åström & Murray |
| Joint control of a manipulator | Craig, *Introduction to Robotics*, Ch. 9; Spong, Hutchinson & Vidyasagar, Ch. 8 |

## Scope

The chapter covers continuous-time linear control of a single joint, with a short treatment of sampled implementation (filtered
derivative, anti-windup and the discrete closed loop in the simulations). It does not cover digital control design in the
z-plane, the Kalman filter, or nonlinear and adaptive control, which are the subjects of Chapters 3 and 4.

See the [syllabus](../../SYLLABUS.md) for the full plan and [docs/STYLE_GUIDE.md](../../docs/STYLE_GUIDE.md) for the format.
