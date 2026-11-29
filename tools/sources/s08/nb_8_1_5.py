import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))
from tools.sources.common.rmc01_common import *
from tools.nbbuild import nav_for

K = 5
FN = "8.1.5-state-space-design.ipynb"
M2 = "[Maths primer M2 — matrices and linear maps](../../../01-foundations/01-mathematics-for-robotics/primer/M2-matrices-and-linear-maps.md)"
M3 = "[Maths primer M3 — eigenvalues, SVD and least squares](../../../01-foundations/01-mathematics-for-robotics/primer/M3-eigen-svd-least-squares.md)"
cells = [
header(COURSE, CHAPTER, "8.1.5", "State-Space Design: Pole Placement, LQR and Observers",
       f"{CH_DIR}/{FN}", [
    ("Primary reading", "Ogata, *Modern Control Engineering* — the chapters on state-space models, pole placement and observers · Åström & Murray, *Feedback Systems*, the chapters on state feedback and output feedback · Craig, *Introduction to Robotics*, Ch. 9"),
    ("Parallel reading", "Franklin, Powell & Emami-Naeini, *Feedback Control of Dynamic Systems* (state feedback, observers, the linear-quadratic regulator) · Spong, Hutchinson & Vidyasagar, Ch. 8"),
    ("Lectures", f"{NANDI2} · {BRUNTON}"),
    ("Prerequisites", f"{M2} · {M3} · Notebooks 8.1.1 to 8.1.4 of this chapter"),
    ("Study time", "about 3 hours"),
], """\
A transfer function describes a loop by its input–output behaviour; a state-space model describes what is happening inside
the system, and that is what a controller needs when several quantities matter at once. For a motor-driven joint the state
contains the angle, the angular speed and the armature current, and the current responds much faster than the joint. This
notebook uses the state-space model of the joint of Notebook 8.1.1 to ask three design questions: can the poles be placed
anywhere (controllability), how should the feedback gains be chosen (pole placement and the linear-quadratic regulator), and
how can states that cannot be measured be estimated (observers). The designs are checked on the simulated joint in MuJoCo."""),

md(r"""
## Learning objectives

1. Write a linear time-invariant system in state-space form $\dot x=Ax+Bu$, $y=Cx$ and derive the state equations of a motor-driven joint.
2. Test controllability and observability with the rank of the Kalman matrices, and explain what a loss of rank means physically.
3. Place the closed-loop poles of a state-feedback law with the Ackermann formula and verify the placement numerically.
4. Choose state-feedback gains with the linear-quadratic regulator, and explain how the weights $Q$ and $R$ trade response speed against control effort.
5. Design an observer by the duality of pole placement, and simulate the estimation error.
6. Apply state feedback to the MuJoCo joint and compare the measured response with the linear prediction.

## Contents

1. [From the joint to a state-space model](#1.-From-the-joint-to-a-state-space-model)
2. [Controllability and observability](#2.-Controllability-and-observability)
3. [Pole placement by state feedback](#3.-Pole-placement-by-state-feedback)
4. [The placed controller on the MuJoCo joint](#4.-The-placed-controller-on-the-MuJoCo-joint)
5. [The linear-quadratic regulator](#5.-The-linear-quadratic-regulator)
6. [Observers: estimating the current](#6.-Observers:-estimating-the-current)
7. [Worked examples](#7.-Worked-examples)
8. [Summary, common mistakes and exercises](#8.-Summary,-common-mistakes-and-exercises)
"""),

code(SETUP + r'''
from scipy.linalg import expm
from rgkit import linear_control as lc, joint_sim as js
import mujoco
p = js.dc_joint_params()
'''),

md(r"""
## 1. From the joint to a state-space model

Choose the state $x=[\theta,\ \omega,\ i]^{\mathsf T}$, the joint angle, the joint speed and the armature current, with the armature
voltage $u=V$ as input and the joint angle as output. The equations of Notebook 8.1.1 give

$$
\dot\theta=\omega,\qquad
\dot\omega=\frac{1}{J}\big(NK_t\,i-b\,\omega-k_g\,\theta\big),\qquad
\dot i=\frac{1}{L}\big(u-Ri-NK_e\,\omega\big),\qquad y=\theta .
$$

The term $-k_g\theta$ is the linearised gravity torque about the hanging position, with $k_g=mg\ell/2$. In matrix form,

$$
A=\begin{bmatrix}0&1&0\\ -k_g/J&-b/J&NK_t/J\\ 0&-NK_e/L&-R/L\end{bmatrix},\qquad
B=\begin{bmatrix}0\\0\\1/L\end{bmatrix},\qquad C=\begin{bmatrix}1&0&0\end{bmatrix}.
$$

The function `lc.dc_motor_ss` builds these matrices from the physical parameters. The eigenvalues of $A$ are the open-loop poles:
one slow mode near the origin, which is the joint's mechanical dynamics, and two modes at $-15.5$ and $-984$ rad/s, which belong to
the mechanics and to the electrical circuit (the time constant $L/R$ is $1$ ms).
"""),

code(r'''
A, B, C, D = lc.dc_motor_ss(p["Kt"], p["Ke"], p["R"], p["L"], p["J"], p["b"], p["N"], kg=p["mgd"])
np.set_printoptions(precision=4, suppress=True)
print("A =\n", A)
print("B =", B.ravel(), "   C =", C.ravel())
ev_open = np.linalg.eigvals(A)
print("open-loop poles:", np.round(np.sort(ev_open.real), 4))
assert np.allclose(np.sort(ev_open.real), [-983.8, -15.495, -0.875], atol=5e-3)
assert np.isclose(B[2, 0], 1 / p["L"])
'''),

md(r"""
## 2. Controllability and observability

A state is **controllable** if some input steers it to any other state in finite time, and **observable** if its value can be
inferred from the output over a finite interval. For linear systems the tests are the ranks of the Kalman matrices

$$
\mathcal C=\begin{bmatrix}B & AB & A^2B\end{bmatrix},\qquad
\mathcal O=\begin{bmatrix}C\\ CA\\ CA^2\end{bmatrix}.
$$

The system is controllable if $\operatorname{rank}\mathcal C=n$ and observable if $\operatorname{rank}\mathcal O=n$. Controllability means that every
pole can be moved by state feedback; observability means that every pole of an observer can be chosen freely.

The joint is both controllable and observable, so both designs below are possible. A rank deficiency would be a real limitation: if the
voltage did not reach the current, for example, the electrical pole could not be changed at all.
"""),

code(r'''
print("rank of controllability matrix:", lc.rank_controllable(A, B), "  (n = 3)")
print("rank of observability matrix:  ", lc.rank_observable(A, C), "  (n = 3)")
assert lc.rank_controllable(A, B) == 3 and lc.rank_observable(A, C) == 3
# a deliberately uncontrollable pair: the second mode is not driven by the input
A_bad = np.diag([1.0, 2.0]); B_bad = np.array([[1.0], [0.0]])
print("uncontrollable example rank:", lc.rank_controllable(A_bad, B_bad), "(n = 2)")
assert lc.rank_controllable(A_bad, B_bad) == 1
'''),

md(r"""
## 3. Pole placement by state feedback

With the control law $u=-Kx$ the closed loop is $\dot x=(A-BK)x$. If the pair $(A,B)$ is controllable, the gain $K$ can be chosen so that
the eigenvalues of $A-BK$ take any prescribed set of values. The Ackermann formula gives the gain directly from the desired characteristic
polynomial. We want the mechanical poles of the joint to be faster and better damped. Choose the desired poles $-6$, $-8$ and $-40$: the
two slow ones are moved, and the fast electrical pole is left to the right of the mechanical ones so that it stays fast.
"""),

code(r'''
poles_des = [-6.0, -8.0, -40.0]
K_pl = np.asarray(lc.place(A, B, poles_des)).reshape(1, 3)
ev_cl = np.linalg.eigvals(A - B @ K_pl)
print("placed gain K =", np.round(K_pl.ravel(), 4))
print("closed-loop poles:", np.round(np.sort(ev_cl.real), 4))
assert np.allclose(np.sort(ev_cl.real), sorted(poles_des), atol=1e-6)
# Ackermann's formula gives the same result
K_ack = np.asarray(lc.acker(A, B, poles_des)).reshape(1, 3)
assert np.allclose(K_ack, K_pl, atol=1e-6)
'''),

md(r"""
The placed gain is $K=[0.1131,\ -1.4449,\ -1.1354]$, and the closed-loop poles are exactly $-6$, $-8$ and $-40$. The angle feedback has a small
gain of $0.11$ V/rad, because the gravity stiffness already provides most of the restoring action near the hanging position. The current
feedback, with the negative sign, opposes the fast electrical dynamics.

## 4. The placed controller on the MuJoCo joint

A state-feedback law needs all three states. In MuJoCo the angle and the speed are available from `qpos` and `qvel`, and the current from
`act`, the actuator state of the `dcmotor`. The loop below regulates the joint from an initial angle of $0.3$ rad to the hanging
position, with the command clipped at the $24$ V limit. Because the set-point is the hanging position, where the gravity torque is zero,
the regulation involves no steady-state offset. The linear prediction, computed with the exact discretisation, is plotted beside the
simulation.
"""),

code(r'''
model = mujoco.MjModel.from_xml_string(js.dc_joint_xml(p, gravity=True, timestep=2e-4, with_scene=False))
data = mujoco.MjData(model)
mujoco.mj_resetData(model, data)
data.qpos[0] = 0.3
mujoco.mj_forward(model, data)

dt, sub, T_end = 1e-3, 5, 3.0
n_s = int(round(T_end / dt))
th_mj = np.zeros(n_s); u_mj = np.zeros(n_s)
for k in range(n_s):
    x_k = np.array([data.qpos[0], data.qvel[0], data.act[0]])
    u_k = float(np.clip(-(K_pl @ x_k).item(), -p["vmax"], p["vmax"]))
    data.ctrl[0] = u_k
    th_mj[k], u_mj[k] = data.qpos[0], u_k
    for _ in range(sub):
        mujoco.mj_step(model, data)

Ad = expm((A - B @ K_pl) * dt)
x_l = np.array([0.3, 0.0, 0.0]); th_lin = np.zeros(n_s)
for k in range(n_s):
    th_lin[k] = x_l[0]
    x_l = Ad @ x_l
t_s = np.arange(n_s) * dt
for t_chk in [0.5, 1.0, 2.0]:
    k_ = int(round(t_chk / dt))
    print(f"t = {t_chk:3.1f} s:  MuJoCo {th_mj[k_]:+.5f} rad,  linear {th_lin[k_]:+.5f} rad")
print(f"largest command {np.max(np.abs(u_mj)):.3f} V (limit {p['vmax']:g} V)")
assert np.max(np.abs(th_mj[int(1.0/dt):] - th_lin[int(1.0/dt):])) < 0.002
assert abs(th_mj[-1]) < 1e-4 and np.max(np.abs(u_mj)) < p["vmax"]

fig, ax = plt.subplots(1, 2, figsize=(10.4, 3.7))
ax[0].plot(t_s, th_mj, "C0", lw=2, label="MuJoCo (nonlinear)"); ax[0].plot(t_s, th_lin, "C1--", lw=1.6, label="linear, exact discretisation")
ax[0].set(xlabel="time (s)", ylabel=r"$\theta$ (rad)", title="State feedback with poles $-6,-8,-40$"); ax[0].legend(fontsize=8)
ax[1].plot(t_s, u_mj, "C2", lw=1.4); ax[1].axhline(p["vmax"], color="grey", ls=":"); ax[1].axhline(-p["vmax"], color="grey", ls=":")
ax[1].set(xlabel="time (s)", ylabel="voltage (V)", title="Command")
plt.tight_layout(); plt.show()
'''),

md(r"""
The simulated joint follows the linear prediction to within $0.002$ rad after the first second, which is the size of the nonlinear
difference. The command never exceeds $1$ V, far inside the $24$ V limit, so the design is not constrained by the actuator. The slow
pole at $-6$ rad/s gives the characteristic tail that the plot shows.

## 5. The linear-quadratic regulator

Pole placement chooses the poles directly, but it says nothing about the effort the controller spends. The **linear-quadratic
regulator** (LQR) chooses $u=-Kx$ to minimise

$$
J=\int_0^\infty\big(x^{\mathsf T}Qx+u^{\mathsf T}Ru\big)\,dt,
$$

with symmetric positive semi-definite $Q$ and positive definite $R$. The solution is $K=R^{-1}B^{\mathsf T}P$, where $P$ solves the algebraic
Riccati equation. The weights set the trade-off: a large $Q$ penalises the error, and a large $R$ penalises the effort. With $Q$ weighting
the angle heavily and $R=1$, the LQR gain for the joint is computed below and compared with the placed gain.
"""),

code(r'''
Q_lqr = np.diag([100.0, 1.0, 0.01]); R_lqr = np.array([[1.0]])
K_lqr, P_lqr, poles_lqr = lc.lqr(A, B, Q_lqr, R_lqr)
K_lqr = np.asarray(K_lqr).reshape(1, 3)
print("LQR gain K =", np.round(K_lqr.ravel(), 4))
print("LQR closed-loop poles:", np.round(np.sort(np.real(poles_lqr)), 3))
assert np.all(np.real(poles_lqr) < 0)

print("\nEffect of the control weight R (Q fixed):")
for R_ in [0.1, 1.0, 10.0, 100.0]:
    K_, _, poles_ = lc.lqr(A, B, Q_lqr, np.array([[R_]]))
    K_ = np.asarray(K_).ravel()
    slow = np.sort(np.real(poles_))[-1]
    print(f"  R = {R_:6.1f}:  K = {np.round(K_, 3)},  slowest pole {slow:8.3f} rad/s")
# more control weight gives a slower, gentler closed loop
slow_lo = np.sort(np.real(lc.lqr(A, B, Q_lqr, np.array([[0.1]]))[2]))[-1]
slow_hi = np.sort(np.real(lc.lqr(A, B, Q_lqr, np.array([[100.0]]))[2]))[-1]
assert slow_hi > slow_lo
'''),

md(r"""
With $R=1$ the LQR gain is $K=[8.81,\ 0.71,\ 0.013]$ and the closed-loop poles are $-987$, $-6.1$ and $-17.8$ rad/s. The LQR gain on the
angle is much larger than the placed gain, and it places the slow mode at $-6.1$ rad/s. The table shows the trade-off: increasing $R$
reduces the gain and slows the closed loop. The LQR gain is guaranteed to stabilise the joint, whatever the weights, provided the pair
$(A,B)$ is controllable and $Q$ detects the unstable modes. That guarantee is the main practical advantage of LQR over hand-chosen poles.

## 6. Observers: estimating the current

State feedback needs every state. The current is not measured in most joints, but it can be estimated from the angle with an **observer**:

$$
\dot{\hat x}=A\hat x+Bu+L\,(y-C\hat x).
$$

The estimation error $e=x-\hat x$ obeys $\dot e=(A-LC)e$, so the observer poles are the eigenvalues of $A-LC$. Because $\det(sI-(A-LC))=\det(sI-(A-LC)^{\mathsf T})$,
the gain $L$ is designed exactly as a state-feedback gain for the pair $(A^{\mathsf T},C^{\mathsf T})$: this is the **duality** of estimation and control.

The observer below is designed for poles $-30$, $-40$ and $-50$ rad/s. The gain is large, because the angle carries only indirect
information about the current. The cell simulates the error from a wrong starting estimate and compares the design with a faster one.
"""),

code(r'''
from scipy.integrate import solve_ivp
designs = {"slow: poles -30, -40, -50": [-30.0, -40.0, -50.0],
           "moderate: poles -200, -250, -300": [-200.0, -250.0, -300.0]}
e0 = np.array([-0.3, 0.0, 0.0])                    # true angle 0.3 rad, estimate starts at zero
t_o = np.linspace(0, 0.4, 401)
fig, ax = plt.subplots(1, 2, figsize=(10.4, 3.6))
res_obs = {}
for (name, poles_), c in zip(designs.items(), ["C3", "C0"]):
    L_ = np.asarray(lc.observer_gain(A, C, poles_)).reshape(3, 1)
    M_ = A - L_ @ C
    sol_ = solve_ivp(lambda t_, e_: M_ @ e_, [0.0, 0.4], e0, t_eval=t_o, rtol=1e-10, atol=1e-12)
    th_err = sol_.y[0]
    res_obs[name] = th_err
    print(f"{name:34s} |L| = {np.linalg.norm(L_):.3e},  peak |error| = {np.abs(th_err).max():.3f} rad,"
          f"  error at 0.1 s = {th_err[100]:+.2e} rad")
    ax[0].plot(t_o, th_err, c, lw=2, label=name)
    ax[1].plot(t_o, th_err, c, lw=2, label=name)
ax[0].axhline(0, color="grey", lw=0.8)
ax[0].set(xlabel="time (s)", ylabel="angle estimation error (rad)", title="Observer error, zero initial estimate")
ax[0].legend(fontsize=8)
ax[1].set_xlim(0, 0.15); ax[1].set_ylim(-0.15, 0.15); ax[1].axhline(0, color="grey", lw=0.8)
ax[1].set(xlabel="time (s)", title="Early part, enlarged"); ax[1].legend(fontsize=8)
plt.tight_layout(); plt.show()
assert np.abs(res_obs["slow: poles -30, -40, -50"]).max() > 1.0          # the slow design overshoots badly
assert abs(res_obs["moderate: poles -200, -250, -300"][100]) < 1e-5        # the moderate design has converged by 0.1 s
assert abs(res_obs["moderate: poles -200, -250, -300"][-1]) < 1e-9
'''),

md(r"""
The observer error decays with the chosen poles, but the transient depends strongly on how they are chosen. The slow design,
with poles at $-30$ to $-50$ rad/s, needs a very large gain: the angle carries only indirect information about the current, so the
observer must weight the angle measurement heavily. The resulting error transient is enormous, peaking above $2$ rad, which is
larger than the initial error of $0.3$ rad. The moderate design, with poles at $-200$ to $-300$ rad/s, has a peak error of about
$0.33$ rad and has converged to within $10^{-5}$ rad by $0.1$ s. The lesson is that observer speed is not the only criterion: the
transient, the gain size and the sensitivity to measurement noise all have to be judged together. The balance between them is the
subject of the Kalman filter, which chooses $L$ by minimising the estimation error under a noise model; that is outside the scope
of this notebook.

The error curves above are integrated with an accurate ODE solver. A matrix-exponential evaluation of the same error would be unreliable
here, because the observer matrix has entries of order $10^7$.

## 7. Worked examples

**Example 8.1.5.1 — placing the poles of a second-order plant.** For $\dot x=\begin{bmatrix}0&1\\-20&-10\end{bmatrix}x+\begin{bmatrix}0\\1\end{bmatrix}u$, find the
gain $K$ that gives the closed loop $\omega_n=10$ rad/s, $\zeta=0.7$.

*Solution.* The desired characteristic polynomial is $s^2+2\cdot0.7\cdot10\,s+100=s^2+14s+100$. The closed-loop matrix $A-BK$ has the
polynomial $s^2+(10+k_2)s+(20+k_1)$. Equating coefficients gives $k_2=4$ and $k_1=80$, so $K=[80,\ 4]$.

**Example 8.1.5.2 — observability of a single measurement.** For $A=\begin{bmatrix}0&1\\-2&-3\end{bmatrix}$ and $C=[1,\ 1]$, is the system observable?

*Solution.* $CA=[-2,\ -2]$, so $\mathcal O=\begin{bmatrix}1&1\\-2&-2\end{bmatrix}$ has rank $1$. The system is not observable: the two states
enter the output in the same combination, and the difference between them cannot be recovered from $y$.

**Example 8.1.5.3 — the scalar LQR.** For $\dot x=-x+2u$ with cost $\int(4x^2+u^2)\,dt$, find the optimal gain.

*Solution.* With $a=-1$, $b=2$, $q=4$ and $r=1$ the Riccati solution gives $K=(a+\sqrt{a^2+b^2q/r})/b=(-1+\sqrt{17})/2=1.5616$, and the closed-loop
pole is $a-bK=-\sqrt{17}=-4.123$. The `lc.lqr` function reproduces this value.

## 8. Summary, common mistakes and exercises

| Question | Test or tool | Result for the joint |
|:--|:--|:--|
| Can the poles be placed? | rank of $\mathcal C$ | rank $3$: yes |
| Can an observer be built from $\theta$? | rank of $\mathcal O$ | rank $3$: yes |
| Placed gain | `lc.place` / `lc.acker` | $K=[0.113,\ -1.445,\ -1.135]$ for poles $-6,-8,-40$ |
| Optimal gain | `lc.lqr` with $Q$, $R$ | $K=[8.81,\ 0.71,\ 0.013]$ for $R=1$ |
| Observer | `lc.observer_gain` | speed traded against gain size |

**Common mistakes.**

* Placing poles on a model that ignores a state that the controller then cannot see.
* Assigning the poles of a controllable pair with very large gains, which saturates the actuator.
* Forgetting that the observer poles are eigenvalues of $A-LC$, not of $A-BK$.
* Choosing $Q$ and $R$ with inconsistent units, so that the trade-off has no physical meaning.
* Using a continuous-time gain on a sampled controller without checking the discrete poles, which are $e^{pT_s}$ for each continuous pole $p$.

**Exercises.** Answers are in the blocks below; the verification cell checks them.

**8.1.5.1** For $\dot x=\begin{bmatrix}0&1\\-2&-3\end{bmatrix}x+\begin{bmatrix}0\\1\end{bmatrix}u$, find $K$ that places both closed-loop poles at $-4$.

<details><summary>Answer</summary>

$K=[14,\ 5]$, since $s^2+(3+k_2)s+(2+k_1)=s^2+8s+16$.

</details>

**8.1.5.2** Is the system of Exercise 8.1.5.1 observable from the output $C=[1,\ 1]$?

<details><summary>Answer</summary>

No: $\mathcal O$ has rank 1 (as in Example 8.1.5.2 with the same $A$).

</details>

**8.1.5.3** For $\dot x=-x+2u$ with cost $\int(4x^2+u^2)\,dt$, find the closed-loop pole.

<details><summary>Answer</summary>

$-\sqrt{17}=-4.123$ (Example 8.1.5.3).

</details>

**8.1.5.4** For the joint with LQR weights $Q=\mathrm{diag}(100,1,0.01)$ and $R=100$, what is the slowest closed-loop pole?

<details><summary>Answer</summary>

About $-1.12$ rad/s: a large control weight makes the controller gentle and the closed loop slow. The code above prints the exact value for $R=100$.

</details>

**8.1.5.5** A continuous closed-loop pole is at $-40$ rad/s. What is the corresponding discrete pole for a sample time of $1$ ms?

<details><summary>Answer</summary>

$z=e^{-40\cdot0.001}=0.9608$, which lies inside the unit circle, so the discrete loop is stable.

</details>
"""),

code(r'''
# ---- Verification of the exercise answers ----------------------------------------------------------
K151 = np.asarray(lc.acker(np.array([[0.0, 1.0], [-2.0, -3.0]]), np.array([[0.0], [1.0]]), [-4.0, -4.0])).ravel()
print("8.1.5.1: K =", np.round(K151, 4)); assert np.allclose(K151, [14.0, 5.0], atol=1e-6)
O151 = np.vstack([np.array([[1.0, 1.0]]), np.array([[1.0, 1.0]]) @ np.array([[0.0, 1.0], [-2.0, -3.0]])])
print("8.1.5.2: rank of O =", np.linalg.matrix_rank(O151)); assert np.linalg.matrix_rank(O151) == 1
K153, _, poles153 = lc.lqr(np.array([[-1.0]]), np.array([[2.0]]), np.array([[4.0]]), np.array([[1.0]]))
print("8.1.5.3: K =", np.round(np.asarray(K153).ravel(), 4), " pole =", np.round(np.real(poles153), 4))
assert abs(float(np.asarray(K153).ravel()[0]) - 1.5616) < 1e-3 and abs(np.real(poles153)[0] + np.sqrt(17)) < 1e-6
slow100 = np.sort(np.real(lc.lqr(A, B, Q_lqr, np.array([[100.0]]))[2]))[-1]
print("8.1.5.4: slowest pole for R = 100:", round(slow100, 3)); assert slow100 > -1.2
print("8.1.5.5: discrete pole =", round(np.exp(-40 * 1e-3), 4)); assert abs(np.exp(-0.04) - 0.9608) < 1e-4
'''),

md(r"""
## Further reading and lectures

* Ogata, *Modern Control Engineering* — state-space models, pole placement, observers and the state-feedback design procedure.
* Åström & Murray, *Feedback Systems* — state feedback, output feedback and the Kalman filter.
* Franklin, Powell & Emami-Naeini, *Feedback Control of Dynamic Systems* — the linear-quadratic regulator and its tuning.
* Craig, *Introduction to Robotics*, Ch. 9 — linear control of manipulator joints.
* Lectures: """ + f"{NANDI2}; {BRUNTON}." + r"""
"""),

# INTERACTIVE-BLOCK (animation and explorer, added to follow the style guide)

md(r"""
## Explorer: choosing the closed-loop poles

The explorer places the three closed-loop poles of the joint model at the values you choose and simulates the linear closed loop from an
initial angle of $0.3$ rad. Each set of poles gives a gain $K$ by the Ackermann formula. Move one pole and see how the response and the
command change. In the published notebook the explorer appears at its default setting.
"""),

code(r'''
def explore_poles(p1=6.0, p2=8.0, p3=40.0):
    K_e = np.asarray(lc.acker(A, B, [-p1, -p2, -p3])).reshape(1, 3)
    Acl_e = A - B @ K_e
    dt_e, T_e = 1e-3, 2.0
    x_e = np.array([0.3, 0.0, 0.0]); th_e = []
    Ad_e = expm(Acl_e * dt_e)
    for _ in range(int(T_e / dt_e)):
        th_e.append(x_e[0]); x_e = Ad_e @ x_e
    t_e = np.arange(len(th_e)) * dt_e
    fig_e, ax_e = plt.subplots(1, 2, figsize=(10.4, 3.7))
    ax_e[0].plot(t_e, th_e, "C0", lw=2); ax_e[0].axhline(0, color="grey", lw=0.8)
    ax_e[0].set(xlabel="time (s)", ylabel=r"$\theta$ (rad)", title="Linear closed loop from 0.3 rad")
    ev_e = np.linalg.eigvals(Acl_e)
    ax_e[1].plot(ev_e.real, ev_e.imag, "x", color="C3", ms=9, mew=2)
    ax_e[1].set(xlabel=r"Re $s$", ylabel=r"Im $s$", title="Closed-loop poles", xlim=(-1100, 20), ylim=(-5, 5))
    plt.tight_layout(); plt.show()
interact(explore_poles,
         p1=widgets.FloatSlider(value=6.0, min=2.0, max=20.0, step=0.5, description=r"$p_1$"),
         p2=widgets.FloatSlider(value=8.0, min=2.0, max=20.0, step=0.5, description=r"$p_2$"),
         p3=widgets.FloatSlider(value=40.0, min=20.0, max=200.0, step=1.0, description=r"$p_3$"))
'''),

md(r"""
## Animation: scaling the closed-loop poles

The pole locations of Section 4 are scaled by a factor $\alpha$ from $0.4$ to $2.5$. The animation shows the joint response becoming faster
and, once the poles are pushed far out, the command grows: the cost of speed that the design must weigh.
"""),

code(r'''
alphas = np.linspace(0.4, 2.5, 36)
t_al = np.linspace(0, 2.0, 400)
fig_al, ax_al = plt.subplots(figsize=(6.4, 3.6))
(line_al,) = ax_al.plot([], [], "C0", lw=2)
ax_al.axhline(0, color="grey", lw=0.8)
ax_al.set(xlim=(0, 2.0), ylim=(-0.1, 0.35), xlabel="time (s)", ylabel=r"$\theta$ (rad)", title="Scaling the closed-loop poles")
label_al = ax_al.text(1.1, 0.27, "", fontsize=11)
def update_alpha(al_):
    K_a = np.asarray(lc.acker(A, B, [-6.0 * al_, -8.0 * al_, -40.0 * al_])).reshape(1, 3)
    Ad_a = expm((A - B @ K_a) * (t_al[1] - t_al[0]))      # one step per plotted point
    x_a = np.array([0.3, 0.0, 0.0]); th_a = np.zeros(len(t_al))
    for k in range(len(t_al)):
        th_a[k] = x_a[0]
        x_a = Ad_a @ x_a
    line_al.set_data(t_al, th_a)
    label_al.set_text(fr"$\alpha={al_:.2f}$")
    return line_al, label_al
animate(fig_al, update_alpha, alphas, interval=120, gif="assets/8.1.5-pole-scaling.gif", n_keyframes=4,
        keyframe_titles=[fr"$\alpha={alphas[k]:.2f}$" for k in [0, 12, 24, 35]])
'''),

nav_for("8.1.5"),
]

if __name__ == "__main__":
    build(cells, f"{CH_DIR}/{FN}")
