import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))   # repository root
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from tools.nbbuild import md, code, SETUP, header, nav, build
from tools.sources.common.rmc02_common import *
from tools.nbbuild import nav_for

FN = "9.1.2-set-point-control.ipynb"
M5 = "[Maths primer M5 — calculus and differential equations](../../../01-foundations/01-mathematics-for-robotics/primer/M5-calculus-and-differential-equations.md)"
M6 = "[Maths primer M6 — Laplace transforms and linear systems](../../../01-foundations/01-mathematics-for-robotics/primer/M6-laplace-and-linear-systems.md)"

cells = [
header(COURSE, CHAPTER, "9.1.2", "Set-Point Control: P, PD and PID Action on a Joint",
       f"{CH_DIR}/{FN}", [
    ("Primary reading", PRIMARY + " — the sections on feedback, second-order systems and disturbance rejection"),
    ("Parallel reading", PARALLEL),
    ("Lectures", f"{NANDI2} · {BRUNTON}"),
    ("Prerequisites", f"{M5} · {M6} · Chapter 8.1 (second-order systems, PID) · Notebook 9.1.1 of this chapter"),
    ("Study time", "about 2 hours"),
], """\
A joint must hold a commanded angle while gravity and loads act on it. This notebook takes the single-joint model of Notebook
9.1.1, with its gravity stiffness, and works through the three set-point controllers a student meets first: proportional,
proportional–derivative and proportional–integral–derivative action. We derive how each term changes the closed loop,
compute the steady-state error that gravity and a constant load leave behind, and show that integral action removes it.
The results are checked against a simulated joint driven by an ideal torque."""),

md(r"""
## Learning objectives

1. Write the closed-loop equation of a joint under P, PD and PID torque control, and read the natural frequency and damping ratio from the gains.
2. Compute the critical derivative gain, and explain how viscous friction reduces the derivative action needed.
3. Derive the steady-state error caused by gravity and by a constant load under P and PD control.
4. Explain why integral action removes the steady-state error, and state the stability limit on the integral gain.
5. Check the closed-loop prediction on a simulated joint.

## Contents

1. [The joint under torque control](#1.-The-joint-under-torque-control)
2. [Proportional control and its offset](#2.-Proportional-control-and-its-offset)
3. [Proportional–derivative control and critical damping](#3.-Proportional–derivative-control-and-critical-damping)
4. [Disturbances and integral action](#4.-Disturbances-and-integral-action)
5. [A check on a simulated joint](#5.-A-check-on-a-simulated-joint)
6. [Worked examples, summary and exercises](#6.-Worked-examples,-summary-and-exercises)
"""),

code(SETUP + r'''
from rgkit import linear_control as lc, joint_sim as js
from rgkit.linear_control import TF
import mujoco
p = js.dc_joint_params()
J_, b_, kg_ = p["J"], p["b"], p["mgd"]      # reflected inertia, viscous friction, gravity stiffness
'''),

md(r"""
## 1. The joint under torque control

Notebook 9.1.1 reduced the motor-driven joint to one equation in the angle $\theta$. Its gravity term, linearised about the hanging
position, is a stiffness $k_g=mg\ell/2$:

$$
J\ddot\theta+b\dot\theta+k_g\theta=\tau+\tau_L(t).
$$

Here $\tau$ is the control torque, supplied by an inner current loop that we treat as ideal, and $\tau_L$ is a load torque from outside
the joint. For the reference joint $J=0.1177$ kg m², $b=0.02$ N m s/rad and $k_g=1.570$ N m/rad. The open-loop transfer function from
torque to angle is $G(s)=1/(Js^2+bs+k_g)$. It is stable, because gravity restores the joint to the hanging position, but it is
slow and lightly damped, and its steady gain is $1/k_g$.
"""),

code(r'''
G_j = TF([1.0], [J_, b_, kg_])
print(f"J = {J_:.4f} kg m^2,  b = {b_:.3f} N m s/rad,  k_g = {kg_:.4f} N m/rad")
print("open-loop poles:", np.round(np.sort(G_j.poles().real), 4))
print(f"open loop: omega_n = {np.sqrt(kg_ / J_):.3f} rad/s,  zeta = {b_ / (2 * np.sqrt(kg_ * J_)):.4f}")
'''),

md(r"""
## 2. Proportional control and its offset

With $\tau=K_p(\theta_d-\theta)$ the closed loop is

$$
J\ddot\theta+b\dot\theta+(k_g+K_p)\theta=K_p\theta_d .
$$

The controller stiffness adds to the gravity stiffness. The natural frequency is $\omega_n=\sqrt{(k_g+K_p)/J}$ and the damping ratio
is $\zeta=b/[2\sqrt{(k_g+K_p)J}]$, which falls as $K_p$ rises. A stiff proportional controller is therefore lightly damped.

The steady state is $\theta_{\rm ss}=K_p\theta_d/(k_g+K_p)$, so the error is

$$
e_{\rm ss}=\frac{k_g}{k_g+K_p}\,\theta_d .
$$

The error is not a defect of the controller. The proportional torque must balance the gravity torque $k_g\theta$, and it can do so only if
$\theta$ differs from $\theta_d$. The figure shows how slowly the offset falls as $K_p$ grows.
"""),

code(r'''
Kps = np.logspace(0, 2, 200)
fig, ax = plt.subplots(1, 2, figsize=(10.4, 3.8))
for Kp_ in [2.0, 5.0, 10.0]:
    e_ = kg_ / (kg_ + Kp_)
    wn_ = np.sqrt((kg_ + Kp_) / J_); z_ = b_ / (2 * np.sqrt((kg_ + Kp_) * J_))
    print(f"K_p = {Kp_:4.1f}:  e_ss = {e_:.4f} of the set-point,  omega_n = {wn_:.3f} rad/s,  zeta = {z_:.4f}")
    T_p = lc.feedback(TF([Kp_], [1.0]) * G_j)
    assert abs((1 - T_p.dcgain()) - e_) < 1e-9
    tt = np.linspace(0, 12, 6001)
    ax[0].plot(tt, T_p.step(tt), lw=2, label=f"$K_p={Kp_:g}$")
ax[0].axhline(1.0, color="grey", lw=1, ls=":")
ax[0].set(xlabel="time (s)", ylabel=r"$\theta/\theta_d$", title="P control: set-point step"); ax[0].legend(fontsize=9)
ax[1].semilogx(Kps, 100 * kg_ / (kg_ + Kps), "C2", lw=2)
ax[1].set(xlabel=r"$K_p$ (N m/rad)", ylabel=r"steady-state error (% of $\theta_d$)", title="Offset falls only as $1/K_p$")
plt.tight_layout(); plt.show()
'''),

md(r"""
A gain of $K_p=2$ N m/rad leaves an error of $44\,\%$ of the set-point, and $K_p=10$ still leaves $14\,\%$. A proportional
controller cannot give a joint an accurate position without a very high gain, and that gain makes the loop lightly damped. The
derivative and integral terms are introduced for these two reasons.

## 3. Proportional–derivative control and critical damping

Adding derivative action, $\tau=K_p(\theta_d-\theta)-K_d\dot\theta$, gives

$$
J\ddot\theta+(b+K_d)\dot\theta+(k_g+K_p)\theta=K_p\theta_d .
$$

The derivative gain adds to the friction, so $\zeta=(b+K_d)/[2\sqrt{(k_g+K_p)J}]$. The response is critically damped when $\zeta=1$, which
gives the **critical derivative gain**

$$
K_d^{\rm crit}=2\sqrt{(k_g+K_p)J}-b .
$$

At critical damping the two poles coincide at $-\omega_n$, and the response is the fastest one that does not overshoot. The steady-state
error does not change, because the derivative term is zero at rest. The friction $b$ already contributes to the critical value, so a joint
with less friction needs more derivative action.
"""),

code(r'''
Kp_pd = 5.0
Kd_crit = 2 * np.sqrt((kg_ + Kp_pd) * J_) - b_
print(f"critical derivative gain for K_p = {Kp_pd:g}:  K_d = {Kd_crit:.4f} N m s/rad")
poles_pd = np.sort(TF([Kp_pd], [J_, b_ + Kd_crit, kg_ + Kp_pd]).poles().real)
print("closed-loop poles:", np.round(poles_pd, 4), "  expected double pole at", round(-np.sqrt((kg_ + Kp_pd) / J_), 4))
assert abs(poles_pd[0] - poles_pd[1]) < 1e-3 and abs(poles_pd[0] + np.sqrt((kg_ + Kp_pd) / J_)) < 1e-3

fig, ax = plt.subplots(figsize=(7.2, 3.8))
tt = np.linspace(0, 3.0, 3001)
for Kd_, lab, c in [(0.0, "P only", "C3"), (0.5 * Kd_crit, "half critical", "C1"),
                    (Kd_crit, "critical", "C0"), (3 * Kd_crit, "3 x critical", "C2")]:
    T_ = TF([Kp_pd], [J_, b_ + Kd_, kg_ + Kp_pd])          # set-point response with derivative on the measurement
    ax.plot(tt, T_.step(tt) / T_.dcgain(), c, lw=2, label=f"{lab}  ($K_d={Kd_:.3f}$)")
ax.axhline(1.0, color="grey", lw=1, ls=":")
ax.set(xlabel="time (s)", ylabel=r"$\theta/\theta_{\rm final}$", title=f"PD damping at $K_p={Kp_pd:g}$")
ax.legend(fontsize=8); plt.tight_layout(); plt.show()
'''),

md(r"""
Without derivative action the response rings. Half the critical gain leaves a small overshoot. The critical gain gives the fastest
response without overshoot, and three times the critical gain is over-damped: one pole moves towards the origin and the approach
becomes slow.

## 4. Disturbances and integral action

A constant load torque $\tau_L$ acts like the gravity torque: it must be balanced by the controller. Under PD control its effect at
steady state is

$$
\theta_{\rm ss}=\frac{K_p\theta_d+\tau_L}{k_g+K_p}\qquad\Longrightarrow\qquad \theta_d-\theta_{\rm ss}=\frac{k_g\theta_d-\tau_L}{k_g+K_p}.
$$

The load is rejected only in part: the offset is $\tau_L/(k_g+K_p)$ and falls only as the gain rises. Integral action,
$\tau=K_p e+K_i\int e\,dt-K_d\dot\theta$, removes both offsets. At steady state the integral holds whatever torque balances the gravity and the load,
so the error must vanish. The closed loop is third order,

$$
Js^3+(b+K_d)s^2+(k_g+K_p)s+K_i=0,
$$

and it is stable if and only if $(b+K_d)(k_g+K_p)>JK_i$. The integral gain therefore has an upper limit, and a practical choice lies well below it,
because the integrator adds a slow pole close to the origin.
"""),

code(r'''
Ki_max = (b_ + Kd_crit) * (kg_ + Kp_pd) / J_
print(f"stability limit: K_i < {Ki_max:.2f} N m/(rad s)  for K_p = {Kp_pd:g}, K_d = {Kd_crit:.4f}")
tau_L = 0.5                                      # load torque, N m
print(f"PD offset under a {tau_L} N m load: {tau_L / (kg_ + Kp_pd):.4f} rad")
for Ki_ in [0.5, 2.0, 5.0]:
    T_i = TF([Kp_pd, Ki_], [J_, b_ + Kd_crit, kg_ + Kp_pd, Ki_])   # PID with derivative on the measurement
    tt = np.linspace(0, 60, 6001)
    y60 = T_i.step(tt)[-1]                                # value after 60 s (the slow tail is still decaying for small K_i)
    print(f"K_i = {Ki_:4.1f}: stable {T_i.is_stable()},  slowest pole {np.max(T_i.poles().real):+.4f} rad/s,"
          f"  DC gain {T_i.dcgain():.6f},  value at 60 s {y60:.5f}")
    assert T_i.is_stable() and abs(T_i.dcgain() - 1.0) < 1e-9
assert Ki_max > 5.0
'''),

md(r"""
With $K_i$ between $0.5$ and $5$ N m/(rad s) the loop is stable, and its DC gain is exactly $1$, so the final value is the set-point. The
slowest pole moves towards the origin as $K_i$ falls, so with a small integral gain the approach takes much longer than the transient. This is the trade-off of integral action: it removes the
offset, and its speed is set by the tail it leaves behind.

## 5. A check on a simulated joint

The joint of Notebook 9.1.1 can be simulated with the motor removed and the torque applied directly. This is an ideal torque source with
the same inertia, friction and gravity as the linear model. The check below runs the PD controller of Section 3 on the simulated joint and
compares the step response with the linear prediction.
"""),

code(r'''
xml_full = js.dc_joint_xml(p, gravity=True, timestep=2e-4, with_scene=False)
model_t = mujoco.MjModel.from_xml_string(xml_full.split("<actuator>")[0] + "</mujoco>")   # no motor: torque applied directly
data_t = mujoco.MjData(model_t)
thd = 0.3
dt_s, T_s, n_sub = 1e-3, 4.0, 5                       # controller sample time 1 ms, simulator step 0.2 ms
n_s = int(round(T_s / dt_s))
mujoco.mj_resetData(model_t, data_t)
th_sim = np.zeros(n_s + 1)
for k in range(n_s):
    th_sim[k] = data_t.qpos[0]
    # PD torque, held constant over one sample (zero-order hold), from the measured angle and speed
    data_t.qfrc_applied[0] = Kp_pd * (thd - data_t.qpos[0]) - Kd_crit * data_t.qvel[0]
    for _ in range(n_sub):
        mujoco.mj_step(model_t, data_t)
th_sim[n_s] = data_t.qpos[0]
data_t.qfrc_applied[:] = 0.0
T_lin = TF([Kp_pd], [J_, b_ + Kd_crit, kg_ + Kp_pd])     # closed loop from set-point to angle, offset included
tt_s = np.arange(n_s + 1) * dt_s
th_lin = thd * T_lin.step(tt_s)
err_ = np.max(np.abs(th_sim - th_lin))
print(f"largest difference between simulation and linear model: {err_:.5f} rad (set-point {thd} rad)")
assert err_ < 0.01
fig, ax = plt.subplots(figsize=(7.2, 3.6))
ax.plot(tt_s, th_lin, "C1--", lw=2, label="linear model")
ax.plot(tt_s, th_sim, "C0", lw=1.4, label="simulated joint")
ax.set(xlabel="time (s)", ylabel=r"$\theta$ (rad)", title="PD set-point step, $K_p=5$, critical $K_d$"); ax.legend(fontsize=9)
plt.tight_layout(); plt.show()
'''),

md(r"""
The simulated joint and the linear model agree closely; the small difference comes from the nonlinear gravity term and the discretisation
of the simulator. The check confirms the single-joint model of Notebook 9.1.1 for the purpose of this notebook.

## 6. Worked examples, summary and exercises

**Example 9.1.2.1 — the offset of a proportional controller.** A joint has $k_g=1.57$ N m/rad and is controlled with $K_p=8$ N m/rad. Find the
steady-state error for a set-point of $0.2$ rad.

*Solution.* $e_{\rm ss}=k_g\theta_d/(k_g+K_p)=1.57\times0.2/9.57=0.0328$ rad, which is $16\,\%$ of the set-point.

**Example 9.1.2.2 — the critical derivative gain.** For $J=0.12$ kg m², $b=0.02$ N m s/rad, $k_g=1.57$ N m/rad and $K_p=5$ N m/rad, find $K_d^{\rm crit}$.

*Solution.* $K_d^{\rm crit}=2\sqrt{(1.57+5)\times0.12}-0.02=2\times0.8879-0.02=1.756$ N m s/rad.

**Example 9.1.2.3 — the load offset.** With the PD gains of Example 9.1.2.2 a constant load of $0.5$ N m acts on the joint. Find the offset and say
what integral action does to it.

*Solution.* The offset is $0.5/(1.57+5)=0.076$ rad. Integral action makes the steady torque balance the load, so the offset is removed; the
integral gain must stay below the stability limit $(b+K_d)(k_g+K_p)/J$.

**Summary.**

| Controller | Steady-state error to a set-point | Load offset | Damping |
|:--|:--|:--|:--|
| P | $k_g/(k_g+K_p)$ | $\tau_L/(k_g+K_p)$ | falls as $K_p$ rises |
| PD | $k_g/(k_g+K_p)$ | $\tau_L/(k_g+K_p)$ | set by $K_d$; critical at $K_d^{\rm crit}$ |
| PID | zero | zero | set by $K_d$ and $K_i$ |

**Common mistakes.**

* Reading the proportional offset as a fault in the sensor or the model. It is the gravity torque that the controller must balance.
* Forgetting that the viscous friction is part of the damping, so the critical derivative gain is smaller than $2\sqrt{(k_g+K_p)J}$.
* Choosing a large integral gain for a fast response. The integral gain speeds the response only up to the point where the slow tail dominates.

**Exercises.** Answers are in the blocks below.

**9.1.2.1** A joint has $k_g=2$ N m/rad, $J=0.1$ kg m², $b=0.05$ N m s/rad. Find the proportional gain that gives an offset of $5\,\%$ of the set-point.

<details><summary>Answer</summary>

$k_g/(k_g+K_p)=0.05$ gives $K_p=38$ N m/rad.

</details>

**9.1.2.2** For the same joint and $K_p=10$ N m/rad, find the critical derivative gain.

<details><summary>Answer</summary>

$K_d^{\rm crit}=2\sqrt{12\times0.1}-0.05=2\times1.0954-0.05=2.14$ N m s/rad.

</details>

**9.1.2.3** Explain, with the closed-loop equation, why a PD controller cannot remove a constant load torque.

<details><summary>Answer</summary>

At steady state the derivative term vanishes, so the balance is $(k_g+K_p)\theta=K_p\theta_d+\tau_L$. The load changes the offset but not the form of the
equation, so a finite offset remains for any finite $K_p$.

</details>

**9.1.2.4** For the PID loop, what is the largest integral gain for which the loop is stable, with $K_p=10$, $K_d=2$, $J=0.1$, $b=0.05$, $k_g=2$?

<details><summary>Answer</summary>

$K_i<(b+K_d)(k_g+K_p)/J=2.05\times12/0.1=246$ N m/(rad s).

</details>
"""),

code(r'''
# ---- Verification of the worked examples and exercises ------------------------------------------
e221 = 1.57 * 0.2 / (1.57 + 8.0); print(f"Example 9.1.2.1: e_ss = {e221:.4f} rad"); assert abs(e221 - 0.0328) < 1e-4
kd222 = 2 * np.sqrt((1.57 + 5.0) * 0.12) - 0.02; print(f"Example 9.1.2.2: K_d_crit = {kd222:.4f}"); assert abs(kd222 - 1.756) < 1e-3
print(f"Example 9.1.2.3: offset = {0.5 / (1.57 + 5.0):.4f} rad")
print(f"9.1.2.1: K_p = {2.0 / 0.05 - 2.0:.2f}"); assert abs((2.0 / 0.05 - 2.0) - 38.0) < 1e-9
kd_22 = 2 * np.sqrt((2.0 + 10.0) * 0.1) - 0.05; print(f"9.1.2.2: K_d_crit = {kd_22:.3f}"); assert abs(kd_22 - 2.14) < 0.01
ki_22 = (0.05 + 2.0) * (2.0 + 10.0) / 0.1; print(f"9.1.2.4: K_i < {ki_22:.1f}"); assert abs(ki_22 - 246.0) < 0.5
'''),

md(r"""
## Further reading and lectures

* Craig, *Introduction to Robotics*, Ch. 9 — linear control of a manipulator joint, its second-order behaviour and disturbance rejection.
* Spong, Hutchinson & Vidyasagar, Ch. 8 — independent-joint control, with the PD and PID laws for a robot joint.
* Ogata, *Modern Control Engineering* — PID control and the closed-loop response of second-order systems.
* Lectures: """ + f"{SAPIENZA}; {NANDI2}; {BRUNTON}." + r"""
"""),

nav_for("9.1.2"),
]

if __name__ == "__main__":
    build(cells, f"{CH_DIR}/{FN}")
