import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))   # repository root
from tools.nbbuild import md, code, SETUP, header, nav, build
from tools.nbbuild import nav_for

COURSE = "Robot Motion and Force Control"
CHAPTER = "Chapter 9.2 — Model-based motion control"
CH_DIR = "02-mechanics-and-control/09-motion-and-force-control/02-model-based-motion-control"
FN = "9.2.1-computed-torque-control.ipynb"

PRIMARY = "Craig, *Introduction to Robotics*, Ch. 10 — the control problem for manipulators and its model-based solution"
PARALLEL = ("Spong, Hutchinson & Vidyasagar, Ch. 8 (computed torque) · Siciliano et al., Ch. 8 (motion control) · "
            "Slotine & Li, *Applied Nonlinear Control*, Ch. 6 (robot control)")
NANDI2 = "Prof. G. C. Nandi, *Mathematical Foundation of Robotics — Execution Level …* (second playlist; by title)"
M5 = "[Maths primer M5 — calculus and differential equations](../../../01-foundations/01-mathematics-for-robotics/primer/M5-calculus-and-differential-equations.md)"
M3 = "[Maths primer M3 — eigenvalues, SVD and least squares](../../../01-foundations/01-mathematics-for-robotics/primer/M3-eigen-svd-least-squares.md)"

cells = [
header(COURSE, CHAPTER, "9.2.1", "Computed-Torque Control of a Manipulator",
       f"{CH_DIR}/{FN}", [
    ("Primary reading", PRIMARY),
    ("Parallel reading", PARALLEL),
    ("Lectures", NANDI2),
    ("Prerequisites", f"{M5} · {M3} · Notebook 10.2.1 (Lyapunov stability) · Chapter 7.1 (the dynamic equations of a manipulator)"),
    ("Study time", "about 2 hours"),
], """\
A manipulator is a coupled, nonlinear system, so the single-joint designs of Chapter 9.1 are not enough. Its equations contain
inertia that changes with posture, Coriolis and centrifugal terms, and gravity. Two laws are the standard answer. The
first is PD control with gravity compensation, whose stability Notebook 10.2.1 proved with a Lyapunov function. The second is
computed torque, which uses the full model to cancel the nonlinearities and so makes the closed loop behave like a set of
independent linear systems. This notebook derives both laws, shows what a model error does to computed torque, and compares them
on a planar two-link arm."""),

md(r"""
## Learning objectives

1. Write the dynamic equations of an $n$-joint manipulator as $M(q)\ddot q+C(q,\dot q)\dot q+g(q)=\tau$, and state the properties used in control.
2. Derive the PD law with gravity compensation and state the Lyapunov argument that makes it stable for set-points.
3. Derive computed torque (inverse dynamics) and show that the closed loop is linear and decoupled when the model is exact.
4. Derive the residual error caused by a model error, and explain why it grows with the acceleration.
5. Compare the laws on a simulated two-link arm, including a payload that the controller does not know about.

## Contents

1. [The control problem for a manipulator](#1.-The-control-problem-for-a-manipulator)
2. [PD control with gravity compensation](#2.-PD-control-with-gravity-compensation)
3. [Computed torque](#3.-Computed-torque)
4. [The effect of a model error](#4.-The-effect-of-a-model-error)
5. [A simulated comparison](#5.-A-simulated-comparison)
6. [Worked examples, summary and exercises](#6.-Worked-examples,-summary-and-exercises)
"""),

code(SETUP + r'''
from rgkit import model_based_control as mbc
arm = mbc.Planar2R.from_links(1.3, 0.7, 0.9, 0.6)      # planar 2R arm in a vertical plane: masses 1.3 and 0.7 kg, lengths 0.9 and 0.6 m
q_home = np.array([0.2, 0.4])
'''),

md(r"""
## 1. The control problem for a manipulator

For an arm with $n$ joints the dynamic equations are

$$
M(q)\ddot q+C(q,\dot q)\dot q+g(q)=\tau ,
$$

where $M(q)$ is the symmetric positive-definite inertia matrix, $C(q,\dot q)\dot q$ collects the Coriolis and centrifugal terms, and
$g(q)$ is the gravity vector. The control problem is to choose $\tau$ so that $q(t)$ follows a desired trajectory $q_d(t)$. Two properties
of the model are used in the derivations that follow:

* $M(q)$ is symmetric and positive definite, so its inverse exists everywhere the arm is non-singular.
* $\dot M-2C$ is skew-symmetric, which means that the Coriolis terms do no work on the motion.

The tracking error is $e=q_d-q$, and the error dynamics are the quantities to be made stable.
"""),

md(r"""
## 2. PD control with gravity compensation

Choose the torque

$$
\tau=K_p e+K_d\dot e+g(q),
$$

with positive-definite $K_p$ and $K_d$ and the gravity term compensated. The closed loop is $M\ddot q+C\dot q=K_p e+K_d\dot e$, and with
the set-point $q_d=$ const it is stable. Take the energy-like function

$$
V=\tfrac12\dot q^{\mathsf T}M(q)\dot q+\tfrac12 e^{\mathsf T}K_p e .
$$

It is positive definite, and its derivative along the closed loop is $\dot V=-\dot q^{\mathsf T}K_d\dot q\le0$, because the Coriolis terms cancel by the
skew-symmetry property. The derivative vanishes only when $\dot q=0$, and then the closed-loop dynamics force $e=0$; LaSalle's principle (Notebook 10.2.1)
gives asymptotic stability. The law needs no inertia model, only the gravity term, and it is the workhorse of set-point control. It does
not, however, track a moving reference with small error: the reference acceleration is missing from the law.
"""),

md(r"""
## 3. Computed torque

The computed-torque law uses the full model. Choose

$$
\tau=M(q)\,a+C(q,\dot q)\dot q+g(q),\qquad a=\ddot q_d+K_v\dot e+K_p e .
$$

Substituting into the dynamic equations, the term $M\ddot q+C\dot q+g$ equals $\tau$, so

$$
M(q)\,\ddot q=M(q)\,a\quad\Longrightarrow\quad \ddot q=a ,
$$

and the closed loop is $\ddot e+K_v\dot e+K_pe=0$ for each joint. The nonlinear dynamics have been cancelled exactly, leaving $n$ independent linear systems with
the poles of Notebook 8.1.5. This is **feedback linearisation** applied to the manipulator, and it is why computed torque is the standard model-based law. Its
stability for the exact model follows from the linear error dynamics: with $K_p$ and $K_v$ positive, the error decays exponentially for every trajectory.
"""),

md(r"""
## 4. The effect of a model error

In practice the controller uses an estimate $\hat M$, $\hat C$, $\hat g$. The torque is $\tau=\hat M a+\hat C\dot q+\hat g$, and the plant obeys
$M\ddot q+C\dot q+g=\tau$. Substituting, and writing $\tilde M=M-\hat M$ and so on, gives

$$
M\ddot q=M a+\tilde M a+\tilde C\dot q+\tilde g\qquad\Longrightarrow\qquad \ddot e+K_v\dot e+K_pe=M^{-1}\big(\tilde M a+\tilde C\dot q+\tilde g\big).
$$

The error is driven by the model error multiplied by the commanded acceleration. A model that is wrong by a fixed fraction therefore produces an error that is
largest when the arm accelerates, and a payload that the controller does not know about is exactly such an error. The feedback $K_p$, $K_v$ attenuates the
residual but cannot remove it. Integral action, which adds a term $K_i\int e\,dt$ to $a$, reduces a constant residual; the example below shows that its effect is
modest for a moving reference.
"""),

md(r"""
## 5. A simulated comparison

The arm is simulated with a sinusoidal reference of amplitude $0.3$ rad about the home posture, at $1.5$ rad/s, and it starts with a velocity that matches the reference.
Four controllers are compared: PD alone, PD with gravity compensation, computed torque with the exact model, and computed torque with the link-2 mass in the
controller's model $20\,\%$ too low. The gains of computed torque are chosen for a natural frequency of $8$ rad/s and critical damping, from
`gains_from_wn_zeta`.
"""),

code(r'''
ref = mbc.sine_reference(q_home, np.array([0.3, 0.3]), np.array([1.5, 1.5]))
qd0 = np.array([0.3 * 1.5, 0.3 * 1.5])
Kp_ct, Kv_ct = mbc.gains_from_wn_zeta(8.0, 1.0)
arm_est = mbc.Planar2R.from_links(1.3, 0.7 * 0.8, 0.9, 0.6)       # controller's model with link-2 mass 20 % low

cases = {
    "PD (Kp=60, Kd=15)":             mbc.pd_control([60, 60], [15, 15], ref),
    "PD + gravity compensation":     mbc.pd_gravity_control(arm, [60, 60], [15, 15], ref),
    "computed torque, exact model":  mbc.ComputedTorque(arm, [Kp_ct] * 2, [Kv_ct] * 2, ref),
    "computed torque, mass 20 % low": mbc.ComputedTorque(arm_est, [Kp_ct] * 2, [Kv_ct] * 2, ref),
}
results = {}
for name, ctrl in cases.items():
    res = mbc.simulate(arm, ctrl, q0=q_home, T=8.0, dt=0.001, qd0=qd0, ref=ref)
    sel = res.t > 2.0                                              # after the start-up transient
    e = res.q_ref[sel] - res.q[sel]
    results[name] = res
    print(f"{name:32s} max |e| after 2 s = {np.max(np.abs(e)):.5f} rad")
assert np.max(np.abs(results["computed torque, exact model"].q_ref[results["computed torque, exact model"].t > 2] -
                     results["computed torque, exact model"].q[results["computed torque, exact model"].t > 2])) < 1e-3
assert np.max(np.abs(results["PD (Kp=60, Kd=15)"].q_ref - results["PD (Kp=60, Kd=15)"].q)) > 0.1

fig, ax = plt.subplots(1, 2, figsize=(10.6, 3.8))
for (name, res), c in zip(results.items(), ["C3", "C1", "C0", "C2"]):
    ax[0].plot(res.t, res.q_ref[:, 0] - res.q[:, 0], c, lw=1.4, label=name)
ax[0].set(xlabel="time (s)", ylabel="joint 1 error (rad)", title="Tracking error, joint 1")
ax[0].set_ylim(-0.3, 0.3); ax[0].legend(fontsize=7)
ax[1].plot(results["computed torque, exact model"].t, results["computed torque, exact model"].q_ref[:, 0] -
           results["computed torque, exact model"].q[:, 0], "C0", lw=1.4, label="exact")
ax[1].plot(results["computed torque, mass 20 % low"].t, results["computed torque, mass 20 % low"].q_ref[:, 0] -
           results["computed torque, mass 20 % low"].q[:, 0], "C2", lw=1.4, label="mass 20 % low")
ax[1].set(xlabel="time (s)", ylabel="joint 1 error (rad)", title="Computed torque: effect of a model error"); ax[1].legend(fontsize=8)
plt.tight_layout(); plt.show()
'''),

md(r"""
The four laws differ by orders of magnitude. PD alone lags the reference by up to $0.24$ rad, because it has no model of the motion or of the gravity
torque. Gravity compensation reduces the error to about $0.018$ rad, which is the error that remains from the reference acceleration and the Coriolis
terms. Computed torque with the exact model drives the error to about $10^{-4}$ rad, as the linear error dynamics predict. With a $20\,\%$ error in the
mass of the second link the error rises to about $0.07$ rad, and it is largest where the arm accelerates. The model error is the main limit of
computed torque. Unknown parameters are the subject of adaptive control (Notebook 9.4.1); neither law removes the error of a fixed model.

## 6. Worked examples, summary and exercises

**Example 9.2.1.1 — the residual from a model error.** A joint has an acceleration command $a=2$ rad/s². The model underestimates the inertia by $\tilde M=0.1$ kg m².
Find the acceleration error the model error causes.

*Solution.* The residual term is $M^{-1}\tilde M a$. For a plant inertia $M=0.5$ kg m², this gives $0.1\times2/0.5=0.4$ rad/s², which the feedback must reject.

**Example 9.2.1.2 — the closed-loop poles of computed torque.** With $K_v=2\omega_n$ and $K_p=\omega_n^2$ and exact cancellation, find the closed-loop poles for $\omega_n=8$ rad/s.

*Solution.* The error equation is $\ddot e+16\dot e+64e=0$, with the double pole at $-8$ rad/s for every joint.

**Summary.**

| Law | Needs | Error for a set-point | Error for a moving reference |
|:--|:--|:--|:--|
| PD | nothing | offset-free only with gravity compensation | large lag |
| PD + gravity | gravity model | small | lag from the missing acceleration |
| Computed torque | full model $M, C, g$ | decoupled linear error | $\approx0$ with exact model |

**Common mistakes.**

* Using computed torque without checking that the model is accurate. The residual grows with the acceleration.
* Forgetting that the Coriolis term is needed: its omission is a model error in the same sense.
* Treating PD with gravity compensation as tracking. It is a set-point law; for trajectories it lags.

**Exercises.** Answers are in the blocks below.

**9.2.1.1** For a single joint with inertia $M=0.2$ kg m² and gains $K_p=36$, $K_v=12$ (so $\omega_n=6$ rad/s and critical damping), find the closed-loop poles of computed torque with exact cancellation.

<details><summary>Answer</summary>

$\ddot e+12\dot e+36e=0$, so the poles are $-6$ and $-6$ rad/s.

</details>

**9.2.1.2** The same joint has an inertia error of $+20\,\%$ in the model. For a constant commanded acceleration of $1$ rad/s², find the residual acceleration error.

<details><summary>Answer</summary>

the magnitude of $M^{-1}\tilde Ma$ is $(0.04/0.2)\times1=0.2$ rad/s², with $|\tilde M|=0.2\times0.2=0.04$ kg m² and the sign of $\tilde M$ negative.

</details>

**9.2.1.3** Explain why the PD law with gravity compensation is stable for a set-point but not sufficient for a moving reference.

<details><summary>Answer</summary>

For a set-point the reference acceleration is zero, so the error dynamics are the stable PD loop. For a moving reference the term $\ddot q_d$ is required in the control law to cancel the inertia; without it, the error contains a lag that grows with the acceleration.

</details>

**9.2.1.4** Which property of the manipulator model makes the energy function of Section 2 non-increasing?

<details><summary>Answer</summary>

The skew-symmetry of $\dot M-2C$, which makes the Coriolis terms do no work, so $\dot V=-\dot q^{\mathsf T}K_d\dot q$.

</details>
"""),

code(r'''
# ---- Verification of the worked examples and exercises ------------------------------------------
res_ex321 = 0.1 * 2.0 / 0.5; print(f"Example 9.2.1.1: acceleration residual {res_ex321:.3f} rad/s^2"); assert abs(res_ex321 - 0.4) < 1e-9
Kp_ex, Kv_ex = 8.0 ** 2, 2 * 8.0
poles_ex = np.roots([1.0, Kv_ex, Kp_ex]); print(f"Example 9.2.1.2: poles {np.round(poles_ex, 6)}"); assert np.allclose(poles_ex, -8.0)
poles_321 = np.roots([1.0, 12.0, 36.0]); print(f"9.2.1.1: poles {np.round(poles_321, 6)}"); assert np.allclose(poles_321, -6.0)
res_322 = 0.04 * 1.0 / 0.2; print(f"9.2.1.2: residual {res_322:.3f} rad/s^2"); assert abs(res_322 - 0.2) < 1e-9
'''),

md(r"""
## Further reading and lectures

* Craig, *Introduction to Robotics*, Ch. 10 — the control problem for manipulators, computed torque and its practical limits.
* Spong, Hutchinson & Vidyasagar, Ch. 8 — computed torque and feedback linearisation of the manipulator equations.
* Slotine & Li, *Applied Nonlinear Control*, Ch. 6 — the Lyapunov proofs of PD and computed-torque control.
* Lectures: """ + f"{NANDI2}." + r"""
"""),

nav_for("9.2.1"),
]

if __name__ == "__main__":
    build(cells, f"{CH_DIR}/{FN}")
