import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))   # repository root
from tools.nbbuild import md, code, SETUP, header, nav, build
from tools.nbbuild import nav_for

COURSE = "Robot Motion and Force Control"
CHAPTER = "Chapter 9.3 — Operational-space control"
CH_DIR = "02-mechanics-and-control/09-motion-and-force-control/03-operational-space-control"
FN = "9.3.1-operational-space-control.ipynb"

PRIMARY = "Craig, *Introduction to Robotics*, Ch. 10 — Cartesian-based control systems"
PARALLEL = ("Khatib (1987), *A unified approach for motion and force control of robot manipulators: the operational space formulation* · "
            "Spong, Hutchinson & Vidyasagar, Ch. 8 · Siciliano et al., Ch. 9")
NANDI2 = "Prof. G. C. Nandi, *Mathematical Foundation of Robotics — Execution Level …* (second playlist; by title)"
M5 = "[Maths primer M5 — calculus and differential equations](../../../01-foundations/01-mathematics-for-robotics/primer/M5-calculus-and-differential-equations.md)"
M2 = "[Maths primer M2 — matrices and linear maps](../../../01-foundations/01-mathematics-for-robotics/primer/M2-matrices-and-linear-maps.md)"

cells = [
header(COURSE, CHAPTER, "9.3.1", "Operational-Space (Cartesian-Based) Control",
       f"{CH_DIR}/{FN}", [
    ("Primary reading", PRIMARY),
    ("Parallel reading", PARALLEL),
    ("Lectures", NANDI2),
    ("Prerequisites", f"{M2} · {M5} · Notebook 9.2.1 (computed torque) · Chapter 6.5 (the manipulator Jacobian)"),
    ("Study time", "about 2 hours"),
], """\
Most tasks are specified in Cartesian space: the tool must move along a path, hold an orientation, or press with a given
force. A joint-space law then needs the inverse kinematics of the task at every instant. Operational-space control avoids this by
writing the dynamics in the task coordinates and designing the control there. It is the Cartesian counterpart of computed torque,
and it has the same structure: a feedback-linearising part that is exact for an exact model, and a task-space servo. We derive the
law, show that it reduces to computed torque when the task is the joint vector, and compare it with a task-space PD law on a circular
path followed by a two-link arm."""),

md(r"""
## Learning objectives

1. Derive the task-space dynamics of a manipulator, with the operational-space inertia $\Lambda(q)$ and the dynamic terms $\mu$ and $p$.
2. Write the operational-space control law $\tau=J^{\mathsf T}\big(\Lambda\ddot x_{\rm cmd}+\mu+p\big)$ and show that it linearises the task-space error dynamics.
3. Explain why the law needs the Jacobian inverse only through $\Lambda$, and why it is safe near a singularity only when $\Lambda$ is well conditioned.
4. Compare operational-space control with a task-space PD law with gravity compensation on a simulated task.

## Contents

1. [Task-space dynamics](#1.-Task-space-dynamics)
2. [The operational-space control law](#2.-The-operational-space-control-law)
3. [Error dynamics](#3.-Error-dynamics)
4. [A circular task on a two-link arm](#4.-A-circular-task-on-a-two-link-arm)
5. [Worked examples, summary and exercises](#5.-Worked-examples,-summary-and-exercises)
"""),

code(SETUP + r'''
from rgkit import robust_adaptive as ra
PHYS = dict(m1=4.0, m2=2.0, l1=1.0, l2=0.8, lc1=0.5, lc2=0.4, I1=4.0 / 12, I2=2.0 * 0.8**2 / 12)
arm = ra.Arm2R.from_physical(**PHYS)                 # planar two-link arm in a vertical plane
'''),

md(r"""
## 1. Task-space dynamics

Let the task be described by $x=f(q)$ with Jacobian $J(q)=\partial f/\partial q$, so that $\dot x=J\dot q$ and $\ddot x=J\ddot q+\dot J\dot q$. Write the joint
dynamics as $M(q)\ddot q+c(q,\dot q)+g(q)=\tau$, where $c$ collects the Coriolis terms. Solving for $\ddot q$ and substituting gives

$$
\Lambda(q)\,\ddot x+\mu(q,\dot q)+p(q)=F,\qquad\text{with}\qquad \tau=J^{\mathsf T}F ,
$$

where

$$
\Lambda=(JM^{-1}J^{\mathsf T})^{-1},\qquad
\mu=\Lambda\big(JM^{-1}c-\dot J\dot q\big),\qquad
p=\Lambda JM^{-1}g .
$$

$\Lambda$ is the **operational-space inertia**: the mass that the task feels in the direction of the force $F$. The vector $\mu$ holds the Coriolis and
centrifugal effects as seen in the task, and $p$ is the gravity seen in the task. The relation $\tau=J^{\mathsf T}F$ maps a task force to joint torques, as the
principle of virtual work requires. The inverse of $J$ does not appear, only the inverse of $M$ and the matrix $\Lambda$, so the law is defined through the
dynamics and not through the kinematic inverse.
"""),

md(r"""
## 2. The operational-space control law

Choose the task-space command

$$
\ddot x_{\rm cmd}=\ddot x_d-K_d\dot e-K_pe,\qquad e=x-x_d,
$$

and the force

$$
F=\Lambda\,\ddot x_{\rm cmd}+\mu+p,\qquad \tau=J^{\mathsf T}F .
$$

Because $\Lambda\ddot x+\mu+p=F$, the task-space acceleration is exactly $\ddot x=\ddot x_{\rm cmd}$ when the model is exact. This is the feedback linearisation of
Notebook 9.2.1, carried out in the task coordinates. For a task with fewer coordinates than joints the law still works with $\Lambda$ defined on the task
space, and the extra joint freedom remains available for secondary objectives, which this notebook does not treat.
"""),

md(r"""
## 3. Error dynamics

With $\ddot x=\ddot x_{\rm cmd}$ the task-space error obeys

$$
\ddot e+K_d\dot e+K_pe=0 ,
$$

a linear and decoupled system in the task coordinates, whatever the posture of the arm. The gains are chosen as in Notebook 8.1.5, from the desired natural
frequency and damping. If $J$ loses rank (a singular posture), $\Lambda$ becomes unbounded and the law demands very large joint torques: the
approach is safe only away from singularities, which is a practical limit of the method.
"""),

md(r"""
## 4. A circular task on a two-link arm

The tool must follow a circle of radius $0.3$ m, centred $0.3$ m from its start point, at $1.5$ rad/s. The arm is the two-link arm of
`rgkit.robust_adaptive` with masses $4$ and $2$ kg and links $1.0$ and $0.8$ m. Two laws are compared: operational-space control, with the exact model and
the gains $K_p=100$ and $K_d=20$ N/m, and a task-space PD law with gravity compensation, $\tau=J^{\mathsf T}(-K_pe-K_d\dot e)+g(q)$, with the same gains.
"""),

code(r'''
q0 = np.array([0.5, 1.0])
c0 = arm.fk(q0)
r_c, w_c = 0.3, 1.5
def x_d(t):   return c0 + r_c * np.array([np.cos(w_c * t) - 1.0, np.sin(w_c * t)])
def dx_d(t):  return r_c * w_c * np.array([-np.sin(w_c * t), np.cos(w_c * t)])
def ddx_d(t): return -r_c * w_c**2 * np.array([np.cos(w_c * t), np.sin(w_c * t)])
Kp_x = np.diag([100.0, 100.0]); Kd_x = np.diag([20.0, 20.0])

def ctrl_osc(t, q, qd, z=None):
    J = arm.jac(q); Jd = arm.jac_dot(q, qd); M = arm.M(q)
    g = arm.gravity(q); c = arm.bias(q, qd) - g
    Lam, mu, p = ra.task_dynamics(M, c, g, J, Jd @ qd)
    e, ed = arm.fk(q) - x_d(t), J @ qd - dx_d(t)
    F = Lam @ (ddx_d(t) - Kd_x @ ed - Kp_x @ e) + mu + p
    return J.T @ F, None

def ctrl_pd(t, q, qd, z=None):
    J = arm.jac(q)
    e, ed = arm.fk(q) - x_d(t), J @ qd - dx_d(t)
    return J.T @ (-(Kp_x @ e) - Kd_x @ ed) + arm.gravity(q), None

errs = {}
for name, ctrl in [("operational space (exact model)", ctrl_osc), ("task-space PD + gravity", ctrl_pd)]:
    sim = ra.simulate(arm.accel, ctrl, q0, np.zeros(2), 6.0, dt=1e-3)
    e_t = np.array([arm.fk(q) - x_d(t) for q, t in zip(sim.q, sim.t)])
    sel = sim.t > 2.0
    errs[name] = (sim, e_t, float(np.max(np.linalg.norm(e_t[sel], axis=1))))
    print(f"{name:32s} largest task error after 2 s = {errs[name][2]:.6f} m")
assert errs["operational space (exact model)"][2] < 1e-3 and errs["task-space PD + gravity"][2] > 0.02

fig, ax = plt.subplots(1, 2, figsize=(10.6, 3.9))
t_grid = np.linspace(0, 2 * np.pi / w_c, 200)
xd_path = np.array([x_d(t) for t in t_grid])
ax[0].plot(xd_path[:, 0], xd_path[:, 1], "k:", lw=1.2, label="desired path")
for (name, (sim, e_t, _)), c in zip(errs.items(), ["C0", "C3"]):
    xs = np.array([arm.fk(q) for q in sim.q[sim.t > 2.0]])
    ax[0].plot(xs[:, 0], xs[:, 1], c, lw=1.6, label=name)
ax[0].set_aspect("equal"); ax[0].set(xlabel="x (m)", ylabel="y (m)", title="Tool path after 2 s"); ax[0].legend(fontsize=7)
for (name, (sim, e_t, _)), c in zip(errs.items(), ["C0", "C3"]):
    ax[1].plot(sim.t, np.linalg.norm(e_t, axis=1), c, lw=1.6, label=name)
ax[1].set(xlabel="time (s)", ylabel="task error (m)", title="Task-space error"); ax[1].set_yscale("log"); ax[1].legend(fontsize=7)
plt.tight_layout(); plt.show()
'''),

md(r"""
With the exact model the operational-space law holds the tool on the path to within $6\times10^{-5}$ m after the first two seconds. The task-space PD
law, with the same gains and gravity compensation, lags the path by up to $0.063$ m. The difference is the missing inertia and Coriolis terms of the task: the
PD law treats the arm as having a unit inertia in the task, which it does not. Operational-space control supplies those terms through $\Lambda$, $\mu$ and $p$.

## 5. Worked examples, summary and exercises

**Example 9.3.1.1 — the operational-space inertia of a point mass.** A planar arm has $J$ of full row rank at a posture where $JM^{-1}J^{\mathsf T}=0.5$ m/kg in both
directions. Find $\Lambda$.

*Solution.* $\Lambda=(JM^{-1}J^{\mathsf T})^{-1}=(0.5)^{-1}\,I=2\,I$ kg in each task direction.

**Example 9.3.1.2 — why the law is exact.** Show that with the exact model and $\ddot x_{\rm cmd}=\ddot x_d-K_d\dot e-K_pe$ the task-space error obeys
$\ddot e+K_d\dot e+K_pe=0$.

*Solution.* The exact dynamics give $\ddot x=\ddot x_{\rm cmd}$, so $\ddot e=\ddot x-\ddot x_d=-K_d\dot e-K_pe$.

**Summary.**

| Item | Operational-space control | Task-space PD + gravity |
|:--|:--|:--|
| Model needed | full $M$, $c$, $g$ and $J$ | $J$ and $g$ |
| Task-space error | linear, decoupled, exact | lag from missing inertia |
| Singularities | large torques near $\det(JM^{-1}J^{\mathsf T})\to0$ | the PD law is less sensitive |

**Common mistakes.**

* Using the Jacobian inverse where the law needs $\Lambda$. $\Lambda$ is defined from the dynamics and is well defined only where the task is non-singular.
* Forgetting the $\dot J\dot q$ term in $\mu$. It is part of the task acceleration.
* Treating the law as robust: like computed torque, it inherits the error of an inaccurate model.

**Exercises.** Answers are in the blocks below.

**9.3.1.1** For a one-joint task (a single revolute joint with inertia $M=0.5$ kg m² and a Jacobian $J=1$ m/rad at radius $r$), find $\Lambda$ for the task coordinate $x$.

<details><summary>Answer</summary>

$\Lambda=(JM^{-1}J^{\mathsf T})^{-1}=(1\times2\times1)^{-1}=0.5$ kg m² per m², that is $\Lambda=0.5$ kg, the inertia felt at the tip.

</details>

**9.3.1.2** Why is task-space PD with gravity compensation not enough for a circular path at $1.5$ rad/s?

<details><summary>Answer</summary>

It has no model of the task inertia or the Coriolis terms, so the acceleration of the path is not compensated, and the tool lags the circle.

</details>

**9.3.1.3** At what kind of posture does operational-space control demand very large joint torques?

<details><summary>Answer</summary>

At a singular posture, where $J$ loses rank and $\Lambda$ becomes unbounded.

</details>
"""),

code(r'''
# ---- Verification of the worked examples and exercises ------------------------------------------
Lam_ex = 1.0 / 0.5; print(f"Example 9.3.1.1: Lambda = {Lam_ex:.1f} kg in each task direction"); assert abs(Lam_ex - 2.0) < 1e-12
lam_411 = 1.0 / (1.0 * (1.0 / 0.5) * 1.0); print(f"9.3.1.1: Lambda = {lam_411:.2f} kg"); assert abs(lam_411 - 0.5) < 1e-12
'''),

md(r"""
## Further reading and lectures

* Craig, *Introduction to Robotics*, Ch. 10 — Cartesian-based control systems.
* Khatib, O. (1987), *A unified approach for motion and force control of robot manipulators: the operational space formulation*, IEEE Journal of Robotics and Automation.
* Spong, Hutchinson & Vidyasagar, Ch. 8 — task-space control and its relation to computed torque.
* Lectures: """ + f"{NANDI2}." + r"""
"""),

nav_for("9.3.1"),
]

if __name__ == "__main__":
    build(cells, f"{CH_DIR}/{FN}")
