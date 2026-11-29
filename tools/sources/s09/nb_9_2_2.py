import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))   # repository root
from tools.nbbuild import md, code, SETUP, header, nav, build
from tools.nbbuild import nav_for

COURSE = "Robot Motion and Force Control"
CHAPTER = "Chapter 9.2 — Model-based motion control"
CH_DIR = "02-mechanics-and-control/09-motion-and-force-control/02-model-based-motion-control"
FN = "9.2.2-coupling-and-practical-considerations.ipynb"

PRIMARY = "Craig, *Introduction to Robotics*, Ch. 10 — multi-input, multi-output control and the practical considerations of manipulator control"
PARALLEL = "Spong, Hutchinson & Vidyasagar, Ch. 8 · Siciliano et al., Ch. 8 · Lynch & Park, Ch. 11 (robot control)"
NANDI2 = "Prof. G. C. Nandi, *Mathematical Foundation of Robotics — Execution Level …* (second playlist; by title)"
M5 = "[Maths primer M5 — calculus and differential equations](../../../01-foundations/01-mathematics-for-robotics/primer/M5-calculus-and-differential-equations.md)"

cells = [
header(COURSE, CHAPTER, "9.2.2", "Coupling and Practical Considerations in Manipulator Control",
       f"{CH_DIR}/{FN}", [
    ("Primary reading", PRIMARY),
    ("Parallel reading", PARALLEL),
    ("Lectures", NANDI2),
    ("Prerequisites", f"{M5} · Notebooks 9.1.2–9.1.4 (joint control and digital implementation) · Notebook 9.2.1 of this chapter"),
    ("Study time", "about 2 hours"),
], """\
The joints of a manipulator are coupled: the motion of one joint changes the inertia and the gravity that the others see.
A controller that treats each joint as an independent servo, as Chapter 9.1 did, can therefore be accurate only when the arm is
slow or nearly constant in posture. This notebook quantifies that coupling on the planar two-link arm, by comparing decentralised
control with the model-based law of Notebook 9.2.1 at slow and fast motion. It then lists the practical issues that a real manipulator adds:
friction, actuator limits, sampling and measurement noise, and how each one enters the design."""),

md(r"""
## Learning objectives

1. Explain how the configuration-dependent inertia and the Coriolis and gravity terms couple the joints of a manipulator.
2. Write decentralised control with a constant inertia, and identify the coupling terms it leaves to the feedback.
3. Compare decentralised control with computed torque at slow and fast motion, and explain the difference.
4. List the practical considerations of manipulator control and state how each enters the design.

## Contents

1. [Coupling in the manipulator equations](#1.-Coupling-in-the-manipulator-equations)
2. [Decentralised control of a coupled arm](#2.-Decentralised-control-of-a-coupled-arm)
3. [A comparison at slow and fast motion](#3.-A-comparison-at-slow-and-fast-motion)
4. [Practical considerations](#4.-Practical-considerations)
5. [Worked examples, summary and exercises](#5.-Worked-examples,-summary-and-exercises)
"""),

code(SETUP + r'''
from rgkit import model_based_control as mbc
arm = mbc.Planar2R.from_links(1.3, 0.7, 0.9, 0.6)   # the planar 2R arm of Notebook 9.2.1
q_home = np.array([0.2, 0.4])
'''),

md(r"""
## 1. Coupling in the manipulator equations

Write the dynamic equations of the planar two-link arm as

$$
\begin{bmatrix}M_{11}&M_{12}\\ M_{12}&M_{22}\end{bmatrix}\ddot q
+\begin{bmatrix}C_{11}&C_{12}\\ C_{21}&C_{22}\end{bmatrix}\dot q
+\begin{bmatrix}g_1\\ g_2\end{bmatrix}=\tau .
$$

Three kinds of coupling appear. The off-diagonal inertia $M_{12}$ means that the acceleration of one joint produces a torque on the other. The
configuration dependence of $M_{11}$ and $M_{22}$ means that the apparent inertia of a joint changes as the elbow moves. And the Coriolis and
centrifugal terms $C\dot q$ make the torque of one joint depend on the velocity of the other. At the home posture of this notebook the diagonal inertia
of the first joint is about $1.35$ kg m² and that of the second joint about $0.084$ kg m², a factor of sixteen. A controller that assumes one inertia for
both joints is therefore badly mismatched to one of them.
"""),

md(r"""
## 2. Decentralised control of a coupled arm

The decentralised, or independent-joint, law uses a constant inertia $\bar J_i$ for each joint and gravity compensation:

$$
\tau_i=\bar J_i\big(\ddot q_{d,i}+K_{v,i}\dot e_i+K_{p,i}e_i\big)+g_i(q).
$$

It is the partition of Notebook 9.1.3 extended to $n$ joints, with the model reduced to a diagonal constant. The coupling terms $M_{12}\ddot q$, the
configuration dependence and the Coriolis terms are not compensated. They enter the error as disturbances, which the feedback must reject. The
feedback gains of the joints are set from the constant inertia, so the closed loop is correct only where the true inertia equals $\bar J_i$.
"""),

md(r"""
## 3. A comparison at slow and fast motion

The two arms are compared at two frequencies of the same sinusoidal reference, $0.3$ rad about the home posture. The decentralised law uses the diagonal of $M$ at the home posture as
$\bar J$, and the gains are $K_p=60$ and $K_v=15$. The computed-torque law uses the exact model with the gains of Notebook 9.2.1. Both are simulated for $10$ s, and the error is
measured after $3$ s.
"""),

code(r'''
Jbar = np.diag(arm.mass(q_home)).copy()                       # constant inertia per joint, the diagonal of M at home
print("Jbar (diagonal of M at the home posture):", np.round(Jbar, 4))
Kp_ct, Kv_ct = mbc.gains_from_wn_zeta(8.0, 1.0)
rows = []
for w in [1.5, 4.0]:
    ref = mbc.sine_reference(q_home, np.array([0.3, 0.3]), np.array([w, w]))
    qd0 = np.array([0.3 * w, 0.3 * w])
    errs = {}
    for name, ctrl in [("decentralised + gravity", mbc.independent_joint_control(Jbar, [60, 60], [15, 15], ref, arm)),
                       ("computed torque (exact)", mbc.ComputedTorque(arm, [Kp_ct] * 2, [Kv_ct] * 2, ref))]:
        res = mbc.simulate(arm, ctrl, q0=q_home, T=10.0, dt=0.001, qd0=qd0, ref=ref)
        sel = res.t > 3.0
        errs[name] = float(np.max(np.abs(res.q_ref[sel] - res.q[sel])))
    rows.append((w, errs))
    print(f"omega = {w:3.1f} rad/s:  decentralised {errs['decentralised + gravity']:.5f} rad,   computed torque {errs['computed torque (exact)']:.5f} rad")
assert rows[1][1]["decentralised + gravity"] > 5 * rows[0][1]["decentralised + gravity"]           # error grows with speed
assert all(r[1]["computed torque (exact)"] < 1e-3 for r in rows)

fig, ax = plt.subplots(figsize=(7.2, 3.8))
w_arr = np.array([r[0] for r in rows])
ax.semilogy(w_arr, [r[1]["decentralised + gravity"] for r in rows], "o-", color="C3", lw=2, label="decentralised + gravity")
ax.semilogy(w_arr, [r[1]["computed torque (exact)"] for r in rows], "s-", color="C0", lw=2, label="computed torque (exact model)")
ax.set(xlabel=r"reference frequency $\omega$ (rad/s)", ylabel="largest tracking error after 3 s (rad)", title="Coupling and speed")
ax.legend(fontsize=9); plt.tight_layout(); plt.show()
'''),

md(r"""
At $1.5$ rad/s the decentralised law leaves an error of $0.036$ rad, and at $4$ rad/s the error is $0.21$ rad. Computed torque with the exact model stays below
$10^{-3}$ rad at both speeds. The decentralised error grows with speed because the neglected terms, the coupling and the Coriolis torques, grow with the
velocity and the acceleration, and the constant inertia does not match the arm across the workspace. Decentralised control is adequate for slow,
nearly static work, and model-based control is needed for fast motion.

## 4. Practical considerations

A real manipulator differs from the model in ways that the notebook can only describe. Each item below is a design consideration, and each affects the
choice between the laws of this chapter.

* **Friction.** Viscous and Coulomb friction are part of the joint torque. Viscous friction adds damping; Coulomb friction produces a stick–slip
  error at low speed and calls for integral action or a friction model. The arm of Notebook 9.2.1 has no friction at all, so the comparison is free of this effect.
* **Actuator limits.** Each joint has a maximum torque. Computed torque commands the torque that the model demands, which may exceed the limit when
  the arm accelerates. Saturation then breaks the cancellation, and the anti-windup of Notebook 8.1.4 applies to any integral action.
* **Sampling and noise.** The control law is computed at a finite rate and uses measured positions and velocities. The sample-time limit of
  Notebook 9.1.4 applies, and a derivative computed from a noisy encoder needs filtering.
* **Model accuracy.** The computed-torque error of Section 4 of Notebook 9.2.1 is the cost of an inaccurate mass or length. Identification of the
  parameters, and robustness to their error, are outside the scope of this guide; adaptive control (Notebook 9.4.1) treats unknown parameters.

## 5. Worked examples, summary and exercises

**Example 9.2.2.1 — the coupling ratio.** At the home posture the diagonal inertias are $M_{11}=1.35$ and $M_{22}=0.084$ kg m². Find the ratio between them, and say what a
single constant $\bar J$ for both joints implies.

*Solution.* The ratio is $1.35/0.084=16.1$. A single constant $\bar J$ can match at most one of the joints; the other is badly mismatched, and its feedback gains are
too stiff or too soft by a factor of about four in natural frequency.

**Example 9.2.2.2 — the residual of decentralised control.** The inertia of the second joint is $0.084$ kg m² and the controller uses $\bar J_2=0.084$. Explain why the
decentralised error still grows with speed.

*Solution.* At $\bar J_2$ the second joint is correct only at the home posture. Away from it, $M_{22}$ changes with the elbow, and the coupling and Coriolis torques
grow with the velocity and acceleration. These are the disturbances that the feedback must reject, and they grow with $\omega^2$.

**Summary.**

| Issue | Decentralised law | Computed torque |
|:--|:--|:--|
| Inertia variation with posture | not compensated | compensated (exact model) |
| Coupling and Coriolis | not compensated | compensated |
| Speed | error grows with $\omega^2$ | error stays small |
| Model accuracy | needs $\bar J$ only | needs the full model |

**Common mistakes.**

* Judging a decentralised law at one posture and one speed. The error depends on both.
* Forgetting that computed torque inherits the model error, and that the error grows with acceleration.
* Ignoring actuator limits when designing a computed-torque law for fast motion.

**Exercises.** Answers are in the blocks below.

**9.2.2.1** For the arm of this notebook, what is the constant inertia $\bar J_1$ at the home posture, and by how much does it differ from $M_{11}$ at the fully folded elbow ($q_2=\pi$)?

<details><summary>Answer</summary>

$\bar J_1=M_{11}(q_{\rm home})=1.350$ kg m². At the folded elbow $q_2=\pi$ the value falls to $0.624$ kg m², a reduction of about $54\,\%$.

</details>

**9.2.2.2** Explain why a larger $K_p$ does not remove the decentralised error at $4$ rad/s.

<details><summary>Answer</summary>

The error comes from the unmodelled coupling and Coriolis torques, which are disturbances that scale with the velocity and acceleration. A larger $K_p$ reduces the error only in proportion to the disturbance, and it reduces the damping of the joints if $K_v$ is not raised too.

</details>

**9.2.2.3** Name two practical effects that make computed torque less accurate on a real arm than in the simulation.

<details><summary>Answer</summary>

Friction (the simulation has a viscous term only) and parameter errors in the mass and inertia, along with sampling and actuator saturation.

</details>
"""),

code(r'''
# ---- Verification of the worked examples and exercises ------------------------------------------
ratio331 = 1.35 / 0.084; print(f"Example 9.2.2.1: ratio of diagonal inertias = {ratio331:.2f}"); assert abs(ratio331 - 16.07) < 0.05
M_folded = arm.mass(np.array([0.2, np.pi]))[0, 0]
print(f"9.2.2.1: M11 at q2 = pi (folded elbow) = {M_folded:.4f} kg m^2  (home: {Jbar[0]:.4f})")
assert M_folded < Jbar[0]
'''),

md(r"""
## Further reading and lectures

* Craig, *Introduction to Robotics*, Ch. 10 — the multi-joint control problem, coupling and the practical issues.
* Spong, Hutchinson & Vidyasagar, Ch. 8 — decentralised control of manipulators and its limits.
* Lynch & Park, *Modern Robotics*, Ch. 11 — robot control with the full dynamic model.
* Lectures: """ + f"{NANDI2}." + r"""
"""),

nav_for("9.2.2"),
]

if __name__ == "__main__":
    build(cells, f"{CH_DIR}/{FN}")
