import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))   # repository root
from tools.nbbuild import md, code, SETUP, header, nav, build
from tools.nbbuild import nav_for

COURSE = "Robot Motion and Force Control"
CHAPTER = "Chapter 9.4 — Adaptive and robust manipulator control"
CH_DIR = "02-mechanics-and-control/09-motion-and-force-control/04-adaptive-and-robust-manipulator-control"
FN = "9.4.1-adaptive-control.ipynb"

PRIMARY = "Craig, *Introduction to Robotics*, Ch. 10 — adaptive control of manipulators"
PARALLEL = ("Slotine & Li (1987), *On the adaptive control of robot manipulators* · Slotine & Li, *Applied Nonlinear Control*, Ch. 6 · "
            "Spong, Hutchinson & Vidyasagar, Ch. 8")
NANDI2 = "Prof. G. C. Nandi, *Mathematical Foundation of Robotics — Execution Level …* (second playlist; by title)"
M5 = "[Maths primer M5 — calculus and differential equations](../../../01-foundations/01-mathematics-for-robotics/primer/M5-calculus-and-differential-equations.md)"
M2 = "[Maths primer M2 — matrices and linear maps](../../../01-foundations/01-mathematics-for-robotics/primer/M2-matrices-and-linear-maps.md)"

cells = [
header(COURSE, CHAPTER, "9.4.1", "Adaptive Control of a Manipulator",
       f"{CH_DIR}/{FN}", [
    ("Primary reading", PRIMARY),
    ("Parallel reading", PARALLEL),
    ("Lectures", NANDI2),
    ("Prerequisites", f"{M2} · {M5} · Notebooks 9.2.1 and 9.3.1 (computed torque, operational space)"),
    ("Study time", "about 2 hours"),
], """\
Computed torque needs an accurate model, and Notebook 9.2.1 showed that an error in the mass of a link leaves a residual that
grows with the acceleration. The model of a manipulator is linear in a set of physical parameters, though: masses, inertias and
centres of mass enter the dynamics linearly. Adaptive control exploits this. It estimates the parameters while the arm moves and
uses the estimate in computed torque. We derive the Slotine–Li adaptive law for the two-link arm, simulate its tracking, and show
the condition that the parameters converge only when the motion is rich enough."""),

md(r"""
## Learning objectives

1. Show that the manipulator dynamics are linear in a set of lumped physical parameters, and write them as $Y(q,\dot q,\ddot q)\,\theta$.
2. Derive the Slotine–Li adaptive control law and the parameter-update law that makes the tracking error converge.
3. Explain the role of persistent excitation: why tracking can converge while the parameters do not.
4. Simulate the adaptive controller on a two-link arm with an unknown payload, and compare the tracking and the parameter error.

## Contents

1. [Linearity in the parameters](#1.-Linearity-in-the-parameters)
2. [The Slotine–Li adaptive law](#2.-The-Slotine–Li-adaptive-law)
3. [Persistent excitation](#3.-Persistent-excitation)
4. [A payload the controller does not know about](#4.-A-payload-the-controller-does-not-know-about)
5. [Worked examples, summary and exercises](#5.-Worked-examples,-summary-and-exercises)
"""),

code(SETUP + r'''
from rgkit import robust_adaptive as ra
PHYS = dict(m1=4.0, m2=2.0, l1=1.0, l2=0.8, lc1=0.5, lc2=0.4, I1=4.0 / 12, I2=2.0 * 0.8**2 / 12)
arm_nom = ra.Arm2R.from_physical(**PHYS)            # the controller's nominal model: no payload
arm_true = arm_nom.with_payload(1.5)                # the real arm carries a 1.5 kg payload at the tool
'''),

md(r"""
## 1. Linearity in the parameters

Write the dynamics of the two-link arm of Notebook 9.2.1 with its five lumped parameters $\theta=(\theta_1,\dots,\theta_5)$, which combine the masses,
inertias and centres of mass of the links. The equations are linear in $\theta$:

$$
M(q)\ddot q+C(q,\dot q)\dot q+g(q)=Y(q,\dot q,\ddot q)\,\theta .
$$

The matrix $Y$, the **regressor**, is a known function of the state, so the unknown parameters enter as a linear combination. A payload at the tool changes
$\theta$ only, because it adds mass and inertia to the second link. The adaptive controller exploits this: it replaces the unknown $\theta$ by an estimate
$\hat\theta$ and computes the torque from $Y\hat\theta$.
"""),

md(r"""
## 2. The Slotine–Li adaptive law

Let $e=q_d-q$ and let $s=\dot e+\Lambda e$ be a filtered error, with a positive-definite $\Lambda$. Define the reference velocity and acceleration

$$
\dot q_r=\dot q_d+\Lambda e,\qquad \ddot q_r=\ddot q_d+\Lambda\dot e .
$$

The Slotine–Li controller and parameter law are

$$
\tau=Y(q,\dot q,\dot q_r,\ddot q_r)\,\hat\theta-K_d\,s,\qquad
\dot{\hat\theta}=-\Gamma\,Y^{\mathsf T}s .
$$

Take the Lyapunov function $V=\tfrac12 s^{\mathsf T}M s+\tfrac12\tilde\theta^{\mathsf T}\Gamma^{-1}\tilde\theta$, with $\tilde\theta=\hat\theta-\theta$. Using the
skew-symmetry of $\dot M-2C$ and the linearity in $\theta$, its derivative is $\dot V=-s^{\mathsf T}K_ds\le0$. The filtered error $s$ therefore stays bounded and tends
to zero, and so do $e$ and $\dot e$. The parameter error need not vanish: the law only guarantees that the tracking error does. This distinction is the subject of
Section 3.
"""),

md(r"""
## 3. Persistent excitation

The tracking error converges for any trajectory. The parameter estimate converges to the true value only if the regressor $Y$ is **persistently exciting**:
the motion must be rich enough to reveal every parameter. A constant set-point excites only the gravity-related combinations, so the estimate of the inertias
does not improve; a sinusoidal trajectory with several frequencies excites them. The numbers below make this visible.
"""),

md(r"""
## 4. A payload the controller does not know about

The reference is a sum of two sinusoids of frequencies $1.2$ and $1.6$ rad/s, and the adaptive controller starts with the nominal parameters, without the payload.
The payload of $1.5$ kg changes the second link's mass and inertia, and the parameter error at the start is $\lVert\hat\theta_0-\theta\rVert=3.48$. The simulation runs for
$30$ s, and it is compared with a constant set-point under the same plant.
"""),

code(r'''
ref = ra.sinusoids([0.4, 1.0], [0.5, 0.4], [1.2, 1.6])
q_d0, dq_d0, _ = ref(0.0)
q0 = q_d0 + np.array([0.15, -0.1])
ctrl = ra.adaptive_controller(arm_nom, ref, 8 * np.ones(2), 20 * np.eye(2), 5.0 * np.eye(5))
sim = ra.simulate(arm_true.accel, ctrl, q0, dq_d0, 30.0, dt=2e-3, z0=arm_nom.theta)
e_tr = np.array([sim.q[k] - ref(sim.t[k])[0] for k in range(len(sim.t))])
pe0 = float(np.linalg.norm(arm_nom.theta - arm_true.theta))
pe1 = float(np.linalg.norm(sim.z[-1] - arm_true.theta))
print("true parameters:", np.round(arm_true.theta, 3))
print(f"tracking error: largest in the first second {np.abs(e_tr[:500]).max():.4f} rad,  in the last second {np.abs(e_tr[-500:]).max():.5f} rad")
print(f"parameter error norm: start {pe0:.3f},  end {pe1:.3f}")
assert np.abs(e_tr[-500:]).max() < 5e-3 and pe1 < pe0

hold = lambda t: (q_d0, np.zeros(2), np.zeros(2))
ctrl_h = ra.adaptive_controller(arm_nom, hold, 5 * np.ones(2), 20 * np.eye(2), 5.0 * np.eye(5))
sim_h = ra.simulate(arm_true.accel, ctrl_h, q_d0 + 0.2, np.zeros(2), 30.0, dt=2e-3, z0=arm_nom.theta)
pe_h = float(np.linalg.norm(sim_h.z[-1] - arm_true.theta))
print(f"constant set-point: tracking error in the last second {np.abs(sim_h.q[-500:] - q_d0).max():.6f} rad,"
      f"  parameter error end {pe_h:.3f}")
assert pe_h > 0.5 * pe0                              # the parameters barely move without excitation

fig, ax = plt.subplots(1, 2, figsize=(10.6, 3.8))
ax[0].semilogy(sim.t, np.linalg.norm(e_tr, axis=1) + 1e-9, "C0", lw=1.2, label="tracking error")
ax[0].set(xlabel="time (s)", ylabel=r"$\|q-q_d\|$ (rad)", title="Tracking converges"); ax[0].legend(fontsize=8)
ax[1].plot(sim.t, np.linalg.norm(sim.z - arm_true.theta, axis=1), "C2", lw=1.6, label="sinusoidal reference")
ax[1].plot(sim_h.t, np.linalg.norm(sim_h.z - arm_true.theta, axis=1), "C3", lw=1.6, label="constant set-point")
ax[1].set(xlabel="time (s)", ylabel=r"$\|\hat\theta-\theta\|$", title="Parameters need excitation"); ax[1].legend(fontsize=8)
plt.tight_layout(); plt.show()
'''),

md(r"""
With the sinusoidal reference the tracking error falls from $0.15$ rad in the first second to $0.002$ rad in the last, and the parameter error falls
from $3.48$ to $0.51$. With the constant set-point the tracking is perfect, but the parameter error hardly moves, from $3.48$ to $3.15$. The
controller is working in both cases; only the sinusoidal motion lets the estimate learn the payload. This is the practical content of persistent excitation: a
controller that is correct for the set-point may still be wrong about the arm, and the mismatch appears as soon as the motion changes.

The parameter error of $0.51$ at the end of the sinusoidal run is not zero, because the reference excites the parameters only partly. Richer motion, such
as a sum of more frequencies, would reduce it further.

## 5. Worked examples, summary and exercises

**Example 9.4.1.1 — the regressor is linear.** A joint has inertia $M=\theta_1+\theta_2\cos q$. Write $M\ddot q$ as $Y\theta$.

*Solution.* $M\ddot q=\ddot q\,\theta_1+\cos q\,\ddot q\,\theta_2$, so $Y=[\ddot q,\ \cos q\,\ddot q]$ and $\theta=(\theta_1,\theta_2)$.

**Example 9.4.1.2 — the derivative of the Lyapunov function.** Show that $\dot V=-s^{\mathsf T}K_ds$ for the Slotine–Li law.

*Solution.* $\tfrac{d}{dt}(\tfrac12 s^{\mathsf T}Ms)=s^{\mathsf T}M\dot s+\tfrac12 s^{\mathsf T}\dot Ms$. The control makes $M\dot s=-C s-K_ds+Y\tilde\theta$, and the
skew-symmetry removes $Cs$, leaving $\dot V=-s^{\mathsf T}K_ds+s^{\mathsf T}Y\tilde\theta+\tilde\theta^{\mathsf T}\Gamma^{-1}\dot{\tilde\theta}$; the update law cancels the last two terms.

**Summary.**

| Item | Computed torque with a fixed model | Slotine–Li adaptive |
|:--|:--|:--|
| Model | fixed estimate | estimate updated online |
| Tracking | good only if the model is close | converges for any trajectory |
| Parameter error | not estimated | converges only with persistent excitation |

**Common mistakes.**

* Believing that tracking convergence implies parameter convergence. They are separate results.
* Using a constant set-point to identify the parameters.
* Choosing a large adaptation gain $\Gamma$, which makes the estimate noisy in the presence of measurement error.

**Exercises.** Answers are in the blocks below.

**9.4.1.1** For $M=\theta_1+\theta_2\cos q$, which combination of the parameters does a constant posture $q=0$ excite?

<details><summary>Answer</summary>

At $q=0$, $\cos q=1$, so only $\theta_1+\theta_2$ enters $M$. The two parameters are not separately excited by a constant posture.

</details>

**9.4.1.2** Why does the Slotine–Li law not require the derivative of the regressor to be computed numerically?

<details><summary>Answer</summary>

The regressor is evaluated at the reference velocity and acceleration $\dot q_r$, $\ddot q_r$, which are known analytically from the trajectory, so no numerical differentiation is needed.

</details>

**9.4.1.3** A payload changes only the parameters, not the regressor. What does this imply for the controller?

<details><summary>Answer</summary>

The same structure of the controller works for the payload; the adaptive law only has to learn new values of $\theta$, so no change of the controller is needed.

</details>
"""),

code(r'''
# ---- Verification of the worked examples and exercises ------------------------------------------
# Example 9.4.1.1: M = theta1 + theta2 cos q  ->  Y = [qdd, cos(q) qdd]
qq, qdd_ = 0.7, 1.3
Y_ex = np.array([qdd_, np.cos(qq) * qdd_]); th_ex = np.array([2.0, 0.5])
M_ex = th_ex[0] + th_ex[1] * np.cos(qq)
print(f"Example 9.4.1.1: Y.theta = {Y_ex @ th_ex:.4f},  M qdd = {M_ex * qdd_:.4f}"); assert abs(Y_ex @ th_ex - M_ex * qdd_) < 1e-12
'''),

md(r"""
## Further reading and lectures

* Craig, *Introduction to Robotics*, Ch. 10 — adaptive control of manipulators.
* Slotine, J.-J. E., & Li, W. (1987), *On the adaptive control of robot manipulators*, International Journal of Robotics Research.
* Slotine & Li, *Applied Nonlinear Control*, Ch. 6 — the Lyapunov proof, the regressor and persistent excitation.
* Lectures: """ + f"{NANDI2}." + r"""
"""),

nav_for("9.4.1"),
]

if __name__ == "__main__":
    build(cells, f"{CH_DIR}/{FN}")
