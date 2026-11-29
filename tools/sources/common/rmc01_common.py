"""Shared constants for the Chapter 8.1 (Control-Systems Foundations) notebook sources."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))   # repository root
from tools.nbbuild import md, code, SETUP, header, nav, build

COURSE = "Control Systems"
CHAPTER = "Chapter 8.1 — Feedback foundations"
CH_DIR = "02-mechanics-and-control/08-control-systems/01-feedback-foundations"

NB = {
    1: ("1.1 Modelling a Robot Joint", "1.1-modelling-a-robot-joint.ipynb"),
    2: ("1.2 Time Response, Stability and Steady-State Error", "1.2-time-response-stability-and-steady-state-error.ipynb"),
    3: ("1.3 The Root-Locus Method, Frequency Response and Margins", "1.3-root-locus.ipynb"),
    4: ("1.4 PID Control", "1.4-pid-control.ipynb"),
    5: ("1.5 State-Space Design", "1.5-state-space-design.ipynb"),
}




# lecture links: only items listed in docs/REFERENCES.md
BRUNTON = "[S. Brunton, *Control Bootcamp* (overview video)](https://www.youtube.com/watch?v=Pi7l8mMjYVE)"
TECHTALKS = "[MathWorks *MATLAB Tech Talks* — control systems](https://www.mathworks.com/videos/tech-talks/controls.html)"
NPTEL_RMC = "[NPTEL (IIT Palakkad), *Mechanics and Control of Robotic Manipulators*](https://nptel.ac.in/courses/112106304)"
NANDI2 = "Prof. G. C. Nandi, *Mathematical Foundation of Robotics — Execution Level …* (his second playlist, closest to this course)"
M6 = "[Maths primer M6 — Laplace transforms and linear systems](../../../01-foundations/01-mathematics-for-robotics/primer/M6-laplace-and-linear-systems.md)"
M5 = "[M5 — Calculus and differential equations](../../../01-foundations/01-mathematics-for-robotics/primer/M5-calculus-and-differential-equations.md)"
