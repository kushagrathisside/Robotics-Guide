import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))   # repository root
from tools.nbbuild import md, code, SETUP, header, nav, build
from tools.nbbuild import nav_for

COURSE = "Robot Motion and Force Control"
CHAPTER = "Chapter 9.5 — Force and hybrid control"
CH_DIR = "02-mechanics-and-control/09-motion-and-force-control/05-force-and-hybrid-control"
FN = "9.5.1-constrained-motion-and-force-control.ipynb"

PRIMARY = "Craig, *Introduction to Robotics*, Ch. 11 — constrained motion and force control of manipulators"
PARALLEL = "Raibert & Craig (1981), *Hybrid position/force control of manipulators* · Spong, Hutchinson & Vidyasagar, Ch. 8 · Siciliano et al., Ch. 9"
NANDI2 = "Prof. G. C. Nandi, *Mathematical Foundation of Robotics — Execution Level …* (second playlist; by title)"
M5 = "[Maths primer M5 — calculus and differential equations](../../../01-foundations/01-mathematics-for-robotics/primer/M5-calculus-and-differential-equations.md)"
M6 = "[Maths primer M6 — Laplace transforms and linear systems](../../../01-foundations/01-mathematics-for-robotics/primer/M6-laplace-and-linear-systems.md)"

cells = [
header(COURSE, CHAPTER, "9.5.1", "Constrained Motion and Force Control",
       f"{CH_DIR}/{FN}", [
    ("Primary reading", PRIMARY),
    ("Parallel reading", PARALLEL),
    ("Lectures", NANDI2),
    ("Prerequisites", f"{M5} · {M6} · Chapters 9.1–9.2 of this course (joint control, computed torque)"),
    ("Study time", "about 2 hours"),
], """\
A manipulator that only positions its tool is not enough for assembly, polishing or pressing. When the tool touches a surface,
the motion is constrained, and the controller must regulate the contact force as well as the position. This notebook
introduces constrained motion, the natural and artificial constraints that a task imposes, and the control of a contact force
by an integral action on the contact. The model is a stiff environment with a spring, and the results are derived in closed form and
checked numerically."""),

md(r"""
## Learning objectives

1. Describe a constrained task by its natural and artificial constraints, and say which directions are position-controlled and which force-controlled.
2. Model a contact with a stiff environment as a spring, and compute the steady contact force produced by a position command.
3. Derive the force loop of a manipulator with an integral force controller acting through an inner position loop, and compute its time constant.
4. Explain why the force of a stiff contact is very sensitive to position error, and why force control is needed.

## Contents

1. [Constrained motion](#1.-Constrained-motion)
2. [A stiff contact and the force it produces](#2.-A-stiff-contact-and-the-force-it-produces)
3. [Force control by integral action](#3.-Force-control-by-integral-action)
4. [Worked examples, summary and exercises](#4.-Worked-examples,-summary-and-exercises)
"""),

code(SETUP + r'''
'''),

md(r"""
## 1. Constrained motion

A task is constrained when the tool is in contact with a surface or a part. The constraints divide the workspace directions into two groups. The motion
of the tool along the surface is **free** and is controlled by position. The direction normal to the surface is **constrained**, and the force in that direction
is what the task needs to control. The constraints that the geometry of the task imposes are called **natural** constraints; the constraints that the controller
imposes, by choosing which directions to force-control, are **artificial**. Craig's treatment of the subject is built on this distinction, and the next chapter
turns it into a selection of directions for the controller.

For a planar tool pressed against a wall, the natural constraint is that the tool cannot penetrate the wall. The artificial constraint is that the force normal to the
wall is commanded to a set value, which is the force-control task.
"""),

md(r"""
## 2. A stiff contact and the force it produces

Model the environment as a linear spring of stiffness $k_e$ with its surface at $x_w$. The tool is driven by a position controller of stiffness $K_p$ toward a command
$x_d$. The tool settles where its controller force and the spring force balance:

$$
K_p(x_d-x)=k_e(x-x_w)\qquad\Longrightarrow\qquad x=\frac{K_px_d+k_ex_w}{K_p+k_e},
$$

and the contact force is

$$
F=k_e(x-x_w)=\frac{K_pk_e}{K_p+k_e}\,(x_d-x_w).
$$

The force is set by the difference $x_d-x_w$ between the command and the surface, scaled by the two stiffnesses. The sensitivity of the force to
the command is $dF/dx_d=K_pk_e/(K_p+k_e)$, which is large when the environment is stiff. The next cell evaluates these formulas for a position controller of
stiffness $5000$ N/m against a contact stiffness of $10^4$ N/m.
"""),

code(r'''
Kp_c, ke_c, xw_c = 5000.0, 1.0e4, 0.5
for xd_c in [0.505, 0.510, 0.515]:
    F_c = Kp_c * ke_c * (xd_c - xw_c) / (Kp_c + ke_c)
    x_c = (Kp_c * xd_c + ke_c * xw_c) / (Kp_c + ke_c)
    assert abs(ke_c * (x_c - xw_c) - F_c) < 1e-9 and abs(Kp_c * (xd_c - x_c) - F_c) < 1e-9
    print(f"command {xd_c:.3f} m:  contact force {F_c:6.2f} N,  tool position {x_c:.5f} m")
sens = Kp_c * ke_c / (Kp_c + ke_c)
print(f"sensitivity dF/dx_d = {sens:.0f} N/m: a 1 mm position error changes the force by {sens * 1e-3:.2f} N")
assert abs(sens * 1e-3 - 3.333) < 1e-3
'''),

md(r"""
A command $0.01$ m beyond the surface produces a contact force of $33$ N, and each millimetre of command error changes the force by about $3.3$ N. A
position controller cannot therefore set a small, accurate force on a stiff surface: a small error in the surface position or in the command produces a large
force, which may damage the part. The cure is to close a loop on the force itself.

## 3. Force control by integral action

Suppose an inner position loop tracks the command $y_d$ well enough that the tool is at $y\approx y_d$ (the inner loop is taken as ideal here; its bandwidth
is a separate design question). The force is then $F=k_e(y-y_w)$. An outer force controller adjusts the command by an integral action on the force error:

$$
\dot y_d=K_i\,(F_d-F) .
$$

Substituting $F=k_e(y-y_w)$ and differentiating gives the force loop

$$
\dot F=k_e\dot y=k_eK_i(F_d-F),
$$

a first-order system with time constant $\tau=1/(k_eK_i)$. Choosing $K_i=1/(k_e\tau)$ sets the time constant directly. The force reaches $95\,\%$ of its set value after about
$3\tau$, and its steady value equals the set value, because the integral holds $y$ until the error is zero. The next cell simulates this loop for three time constants.
"""),

code(r'''
ke_f, yw_f, Fd_f, dt_f, T_f = 1000.0, 0.0, 10.0, 1e-3, 1.0
rows = []
for tau_f in [0.05, 0.1, 0.2]:
    Ki_f = 1.0 / (ke_f * tau_f)
    y_f, Fs = 0.0, []
    for _ in range(int(T_f / dt_f)):
        F_f = ke_f * (y_f - yw_f)
        Fs.append(F_f)
        y_f += dt_f * Ki_f * (Fd_f - F_f)
    Fs = np.array(Fs)
    t95 = np.argmax(Fs >= 0.95 * Fd_f) * dt_f
    rows.append((tau_f, Ki_f, t95, Fs[-1]))
    print(f"tau = {tau_f:4.2f} s:  K_i = {Ki_f:.4f} m/(N s),  time to 95 % = {t95:.3f} s (3 tau = {3 * tau_f:.3f} s),  force at 1 s = {Fs[-1]:.4f} N")
assert all(abs(r[2] - 3 * r[0]) < 2e-3 and abs(r[3] - Fd_f) < 0.1 for r in rows[:2])

fig, ax = plt.subplots(figsize=(7.2, 3.8))
tt_f = np.arange(int(T_f / dt_f)) * dt_f
for tau_f, c in zip([0.05, 0.1, 0.2], ["C0", "C1", "C2"]):
    Ki_f = 1.0 / (ke_f * tau_f)
    y_f, Fs = 0.0, []
    for _ in range(int(T_f / dt_f)):
        F_f = ke_f * (y_f - yw_f); Fs.append(F_f); y_f += dt_f * Ki_f * (Fd_f - F_f)
    ax.plot(tt_f, Fs, c, lw=2, label=fr"$\tau={tau_f}$ s")
ax.axhline(Fd_f, color="grey", ls=":", lw=1)
ax.set(xlabel="time (s)", ylabel="contact force (N)", title=r"Force loop with integral action, $F_d=10$ N"); ax.legend(fontsize=9)
plt.tight_layout(); plt.show()
'''),

md(r"""
The force follows the first-order law with the chosen time constant: the $95\,\%$ time is $0.149$ s for $\tau=0.05$ s and $0.299$ s for $\tau=0.1$ s, which is $3\tau$ in both
cases. The slowest case has not fully settled at one second, which is the expected behaviour of a first-order loop with a long time constant. The integral action gives
zero steady error, but the speed of the force response is limited by the environment stiffness and the gain $K_i$, and a faster response needs a larger $K_i$, which
must stay within the stability limit of the inner loop.

## 4. Worked examples, summary and exercises

**Example 9.5.1.1 — the contact force.** A position controller of stiffness $K_p=2000$ N/m drives a tool against a surface of stiffness $k_e=4000$ N/m. The command is $0.02$ m
beyond the surface. Find the contact force.

*Solution.* $F=K_pk_e(x_d-x_w)/(K_p+k_e)=2000\times4000\times0.02/6000=26.7$ N.

**Example 9.5.1.2 — the integral gain for a time constant.** For $k_e=2000$ N/m, find the integral gain that gives a force time constant of $0.1$ s.

*Solution.* $K_i=1/(k_e\tau)=1/(2000\times0.1)=0.005$ m/(N s).

**Summary.**

| Item | Value or rule |
|:--|:--|
| Contact force of a position command | $K_pk_e(x_d-x_w)/(K_p+k_e)$ |
| Force sensitivity to command | $K_pk_e/(K_p+k_e)$ N/m |
| Force loop time constant | $\tau=1/(k_eK_i)$ |
| Time to 95 % | $3\tau$ |

**Common mistakes.**

* Using a position controller alone to set a contact force on a stiff surface.
* Forgetting that the force loop depends on the environment stiffness: a stiffer contact makes the same integral gain faster.
* Assuming the inner position loop is ideal in practice. Its bandwidth limits the force bandwidth.

**Exercises.** Answers are in the blocks below.

**9.5.1.1** For $K_p=5000$ N/m and $k_e=10^4$ N/m, find the command needed for a contact force of $20$ N, when the surface is at $x_w=0.5$ m.

<details><summary>Answer</summary>

$x_d-x_w=F(K_p+k_e)/(K_pk_e)=20\times15000/(5000\times10^4)=0.006$ m, so $x_d=0.506$ m.

</details>

**9.5.1.2** A tool meets a surface of stiffness $k_e=1000$ N/m. What integral gain gives a force time constant of $0.05$ s, and how long does the force take to reach $95\,\%$?

<details><summary>Answer</summary>

$K_i=1/(1000\times0.05)=0.02$ m/(N s), and the $95\,\%$ time is $3\times0.05=0.15$ s.

</details>

**9.5.1.3** Explain the difference between a natural and an artificial constraint, with an example of each.

<details><summary>Answer</summary>

A natural constraint is imposed by the geometry: the tool cannot penetrate the wall. An artificial constraint is imposed by the controller: the force normal to the wall is set to a value.

</details>
"""),

code(r'''
# ---- Verification of the worked examples and exercises ------------------------------------------
F521 = 2000.0 * 4000.0 * 0.02 / (2000.0 + 4000.0); print(f"Example 9.5.1.1: F = {F521:.2f} N"); assert abs(F521 - 26.67) < 0.01
Ki512 = 1.0 / (2000.0 * 0.1); print(f"Example 9.5.1.2: K_i = {Ki512:.4f}"); assert abs(Ki512 - 0.005) < 1e-12
dx511 = 20.0 * (5000.0 + 1.0e4) / (5000.0 * 1.0e4); print(f"9.5.1.1: x_d = {0.5 + dx511:.4f} m"); assert abs(0.5 + dx511 - 0.506) < 1e-9
'''),

md(r"""
## Further reading and lectures

* Craig, *Introduction to Robotics*, Ch. 11 — constrained motion, natural and artificial constraints, and the force control of a mass–spring system.
* Raibert, M. H., & Craig, J. J. (1981), *Hybrid position/force control of manipulators*, ASME Journal of Dynamic Systems, Measurement and Control.
* Spong, Hutchinson & Vidyasagar, Ch. 8 — force control and impedance.
* Lectures: """ + f"{NANDI2}." + r"""
"""),

nav_for("9.5.1"),
]

if __name__ == "__main__":
    build(cells, f"{CH_DIR}/{FN}")
