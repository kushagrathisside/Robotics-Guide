import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))   # repository root
from tools.nbbuild import md, code, SETUP, header, nav, build
from tools.nbbuild import nav_for

COURSE = "Mechanisms and Mechanical Design"
CHAPTER = "Chapter 4.10 — Manipulator mechanism design"
CH_DIR = "01-foundations/04-mechanisms-and-design/10-manipulator-mechanism-design"
FN = "4.10.1-workspace-torques-and-gear-ratios.ipynb"

cells = [
header(COURSE, CHAPTER, "4.10.1", "Mechanism Design: Workspace, Torques and Gear Ratios",
       f"{CH_DIR}/{FN}", [
    ("Primary reading", "Craig, *Introduction to Robotics*, Ch. 8 — the design of manipulator mechanisms: workspace, link lengths, actuator sizing and the choice of gearing"),
    ("Parallel reading", "Spong, Hutchinson & Vidyasagar, Ch. 4 (workspace) · Siciliano et al., Ch. 2"),
    ("Lectures", "Prof. G. C. Nandi, *Mathematical Foundation of Robotics* (first playlist, by title)"),
    ("Prerequisites", "[6.1.5 Spaces of a Robot and Its Workspace](../../../02-mechanics-and-control/06-robot-kinematics/01-robots-joints-and-configuration-space/6.1.5-spaces-of-a-robot-and-its-workspace.ipynb) · [6.5.3 Singularities, Manipulability and Statics](../../../02-mechanics-and-control/06-robot-kinematics/05-velocity-kinematics-jacobians-and-statics/6.5.3-singularities-manipulability-and-statics.ipynb)"),
    ("Study time", "about 2 hours"),
], """\
A manipulator is designed backwards from its task. The task states a reach, a payload and a speed; the designer chooses link
lengths that give the reach, estimates the torques that the payload and the arm's own weight demand at each joint, and picks
actuators and gearing that deliver them. This notebook follows that sequence for a planar two-link arm. It is a design
estimate in the sense of a textbook, not a production calculation: it neglects friction, dynamic loads and safety factors
beyond a single stated margin."""),

md(r"""
## Learning objectives

1. Relate the link lengths of a two-link arm to its workspace area and to its reach.
2. Estimate the static torques at each joint that hold a payload and the arm's own weight in a given posture.
3. Choose a gear ratio from a required joint torque and a motor torque limit.
4. State the trade-offs of link length, mass and gearing, and the posture in which the requirements are most severe.

## Contents

1. [The design task](#1.-The-design-task)
2. [Workspace of a planar two-link arm](#2.-Workspace-of-a-planar-two-link-arm)
3. [Static torques and the gear ratio](#3.-Static-torques-and-the-gear-ratio)
4. [Worked examples, summary and exercises](#4.-Worked-examples,-summary-and-exercises)
"""),

code(SETUP + r'''
g_acc = 9.81
'''),

md(r"""
## 1. The design task

Suppose the arm must reach any point within $0.9$ m of its base, must carry a payload of $2$ kg at its tool, and each link must have a mass that a designer can
estimate from its length. The design variables are the link lengths $l_1$, $l_2$, the link masses and their centres of mass, and the gear ratios of the joints. The
task fixes the reach and the payload; the rest follows from the static balance of the arm.
"""),

md(r"""
## 2. Workspace of a planar two-link arm

The reachable set of the planar two-link arm is the annulus between the radii $|l_1-l_2|$ and $l_1+l_2$ (Notebook 6.1.5). Its area is

$$
A=\pi(l_1+l_2)^2-\pi(l_1-l_2)^2=4\pi\,l_1l_2 ,
$$

so for a fixed total length the area is largest when the two links are equal. The reach, the largest distance from the base, is $l_1+l_2$. The cell below tabulates the
area and the reach for several link choices.
"""),

code(r'''
choices = [(0.5, 0.4), (0.45, 0.45), (0.6, 0.3)]
print(f"{'l1 (m)':>8} {'l2 (m)':>8} {'reach (m)':>10} {'min radius (m)':>15} {'area (m^2)':>11}")
for l1_, l2_ in choices:
    area = 4 * np.pi * l1_ * l2_
    print(f"{l1_:8.2f} {l2_:8.2f} {l1_ + l2_:10.2f} {abs(l1_ - l2_):15.2f} {area:11.4f}")
assert abs(4 * np.pi * 0.5 * 0.4 - 2.5133) < 1e-4
'''),

md(r"""
The first choice, $l_1=0.5$ m and $l_2=0.4$ m, reaches $0.9$ m and has an area of $2.51$ m². The equal-link choice has the same total length and a larger area,
$2.54$ m², and the unequal choice of $0.6$ and $0.3$ m covers only $2.26$ m² at the same reach. The reach is the same for all three, since it depends only on
the sum of the lengths. The area is therefore a secondary criterion, and the reach and the minimum radius (the hole in the middle of the annulus) usually decide the design.

## 3. Static torques and the gear ratio

The arm holds a payload and its own weight. Take the arm horizontal, so that the gravity torques are the moments of the weights about the joints. The masses are
$m_1=1.5$ kg for link 1, with its centre of mass at $0.25$ m, and $m_2=1.0$ kg for link 2, with its centre at $0.2$ m from the elbow. The payload $m_p=2$ kg sits at the
tool, $l_1+l_2$ from the shoulder. The static torques with the arm horizontal are

$$
\tau_1=g\big[m_1l_{c1}+m_2l_1+m_p(l_1+l_2)\big],\qquad
\tau_2=g\big[m_2l_{c2}+m_pl_2\big].
$$

A motor with a torque limit $\tau_m$ driving the joint through a gear ratio $N$ delivers $N\tau_m$ at the joint, less its efficiency. The gear ratio must satisfy
$N\tau_m\ge\tau_{\rm joint}$, with a margin for dynamic loads. The next cell computes the torques for the first link choice, and the gear ratios for a motor with a continuous
torque of $2$ N m and a safety margin of $1.5$.
"""),

code(r'''
l1_d, l2_d = 0.5, 0.4
m1_d, m2_d, mp_d = 1.5, 1.0, 2.0
lc1_d, lc2_d = 0.25, 0.2
tau1_d = g_acc * (m1_d * lc1_d + m2_d * l1_d + mp_d * (l1_d + l2_d))
tau2_d = g_acc * (m2_d * lc2_d + mp_d * l2_d)
tau_motor, margin = 2.0, 1.5
N1_min = margin * tau1_d / tau_motor; N2_min = margin * tau2_d / tau_motor
print(f"static torque at the shoulder: {tau1_d:.2f} N m;  at the elbow: {tau2_d:.2f} N m")
print(f"gear ratio needed with a {tau_motor} N m motor and margin {margin}: shoulder {N1_min:.1f}:1, elbow {N2_min:.1f}:1")
assert abs(tau1_d - 26.2418) < 1e-3 and abs(tau2_d - 9.81) < 1e-9
'''),

md(r"""
With the arm horizontal the shoulder carries $26.2$ N m and the elbow $9.8$ N m. A $2$ N m motor with a margin of $1.5$ needs a gear ratio of at least $19.7{:}1$ at
the shoulder and $7.4{:}1$ at the elbow. The shoulder is the critical joint, because the payload and the whole arm act on it. The choice of gearing follows from this
estimate, and the next step, which the course does not treat here, is to check the chosen gears against the speed the task requires and against the reflected inertia
of Notebook 9.1.1.

The estimate also shows the trade-off of mass. Lengthening $l_1$ raises $\tau_1$ through the payload lever arm, so a reach of $0.9$ m achieved with a long first link
costs more shoulder torque than the same reach with links of equal length. The choice of link lengths is therefore a compromise between workspace shape and actuator size.

## 4. Worked examples, summary and exercises

**Example 4.10.1.1 — the workspace area.** Find the area of the workspace of a two-link arm with $l_1=0.3$ m and $l_2=0.3$ m.

*Solution.* $A=4\pi(0.3)(0.3)=1.131$ m².

**Example 4.10.1.2 — the gear ratio of a joint.** A joint needs $12$ N m. A motor with a continuous torque of $1.5$ N m is used with a margin of $1.5$. Find the minimum gear ratio.

*Solution.* $N\ge1.5\times12/1.5=12$, so the gear ratio is $12{:}1$.

**Summary.**

| Quantity | Formula |
|:--|:--|
| Workspace area | $A=4\pi l_1l_2$ |
| Reach | $l_1+l_2$ |
| Shoulder static torque | $g[m_1l_{c1}+m_2l_1+m_p(l_1+l_2)]$ |
| Elbow static torque | $g[m_2l_{c2}+m_pl_2]$ |
| Gear ratio | $N\ge\text{margin}\cdot\tau_{\rm joint}/\tau_m$ |

**Common mistakes.**

* Sizing the gears for the static torque only and ignoring dynamic loads, which this estimate leaves out on purpose.
* Measuring the reach from the wrong joint. The reach is measured from the shoulder axis.
* Choosing the largest workspace without considering the torque at the shoulder, which grows with the length of the links that the payload acts through.

**Exercises.** Answers are in the blocks below.

**4.10.1.1** For $l_1=l_2=0.5$ m, find the reach and the workspace area.

<details><summary>Answer</summary>

Reach $1.0$ m and area $A=4\pi(0.5)(0.5)=3.14$ m².

</details>

**4.10.1.2** With the design of Section 3, what is the shoulder torque if the payload is removed ($m_p=0$)?

<details><summary>Answer</summary>

$\tau_1=g(m_1l_{c1}+m_2l_1)=9.81\times(0.375+0.5)=8.58$ N m.

</details>

**4.10.1.3** Why is the shoulder the critical joint of a horizontal two-link arm?

<details><summary>Answer</summary>

Its lever arms to the payload and to both links are the longest, so the gravity moments about the shoulder are the largest.

</details>
"""),

code(r'''
# ---- Verification of the worked examples and exercises ------------------------------------------
A811 = 4 * np.pi * 0.3 * 0.3; print(f"Example 4.10.1.1: area {A811:.4f} m^2"); assert abs(A811 - 1.131) < 1e-3
N812 = 1.5 * 12.0 / 1.5; print(f"Example 4.10.1.2: gear ratio {N812:.1f}:1"); assert abs(N812 - 12.0) < 1e-12
A881 = 4 * np.pi * 0.5 * 0.5; print(f"4.10.1.1: area {A881:.3f} m^2, reach {0.5 + 0.5} m"); assert abs(A881 - 3.1416) < 1e-3
t882 = g_acc * (1.5 * 0.25 + 1.0 * 0.5); print(f"4.10.1.2: shoulder torque without payload {t882:.2f} N m"); assert abs(t882 - 8.5838) < 1e-3
'''),

md(r"""
## Further reading and lectures

* Craig, *Introduction to Robotics*, Ch. 8 — the design of manipulator mechanisms.
* Spong, Hutchinson & Vidyasagar, Ch. 4 — workspace and the design of arms.
* Siciliano et al., Ch. 2 — the workspace of serial arms.
* Lectures: [Prof. G. C. Nandi, *Mathematical Foundation of Robotics*] (first playlist, by title).
"""),

nav_for("4.10.1"),
]

if __name__ == "__main__":
    build(cells, f"{CH_DIR}/{FN}")
