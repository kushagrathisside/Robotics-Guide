import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))
from tools.sources.common.rmc01_common import *
from tools.nbbuild import nav_for

K = 4
FN = "8.1.4-pid-control.ipynb"
cells = [
header(COURSE, CHAPTER, "8.1.4", "PID Control: Design, Tuning and Implementation",
       f"{CH_DIR}/{FN}", [
    ("Primary reading", "Ogata, *Modern Control Engineering* — the chapters on PID control and its tuning · Craig, *Introduction to Robotics*, Ch. 9 (linear control of a manipulator joint)"),
    ("Parallel reading", "Åström & Murray, *Feedback Systems*, the chapter on PID control · Franklin, Powell & Emami-Naeini, *Feedback Control of Dynamic Systems* (tuning and implementation)"),
    ("Lectures", f"{NANDI2} · {BRUNTON} · {TECHTALKS}"),
    ("Prerequisites", f"{M5} · {M6} · Notebooks 8.1.2 and 8.1.3 of this chapter"),
    ("Study time", "about 3 hours"),
], """\
The proportional–integral–derivative (PID) controller is the most widely used feedback law in industrial robots. Each
term has a clear job: the proportional term reacts to the present error, the integral term removes the error that remains,
and the derivative term anticipates where the error is heading. This notebook explains what each term does to a second-order
loop, works a design example from the first term to the full controller, compares two classical tuning rules with the
numbers they give, shows the two practical details that make PID work on a real machine (a filtered derivative and anti-windup),
and removes the gravity offset of the motor-driven joint of Notebook 8.1.2."""),

md(r"""
## Learning objectives

1. Write the PID law in its parallel form and explain the role of each term in the closed loop.
2. Predict, from the effect of each gain, how the rise time, overshoot, settling time and steady-state error change.
3. Design a controller for a second-order plant by adding the terms in turn, and verify each step.
4. Apply the Ziegler–Nichols rules, using either the ultimate-gain test or a step-response identification, and judge the response they give.
5. Explain why a derivative action must be filtered and why an integrator must be protected from actuator saturation.
6. Show that integral action removes the gravity offset of a motor-driven joint, and check the result in MuJoCo.

## Contents

1. [The PID law](#1.-The-PID-law)
2. [What each term does](#2.-What-each-term-does)
3. [A design example: from P to PID](#3.-A-design-example:-from-P-to-PID)
4. [Ziegler–Nichols tuning](#4.-Ziegler–Nichols-tuning)
5. [Implementation: filtered derivative and anti-windup](#5.-Implementation:-filtered-derivative-and-anti-windup)
6. [A real joint: integral action in MuJoCo](#6.-A-real-joint:-integral-action-in-MuJoCo)
7. [Worked examples](#7.-Worked-examples)
8. [Summary, common mistakes and exercises](#8.-Summary,-common-mistakes-and-exercises)
"""),

code(SETUP + r'''
from rgkit import linear_control as lc, control_plots as cp, joint_sim as js
from rgkit.linear_control import TF, PID
import mujoco
'''),

md(r"""
## 1. The PID law

The PID controller forms its command from the error $e(t)=r(t)-y(t)$ between the set-point $r$ and the measured output $y$:

$$
u(t)=K_p\,e(t)+K_i\int_0^t e(\tau)\,d\tau+K_d\,\frac{de(t)}{dt}
=K_p\Big(e+\frac1{T_i}\int_0^t e\,d\tau+T_d\,\dot e\Big),
\qquad
C(s)=K_p+\frac{K_i}{s}+K_ds=\frac{K_ds^2+K_ps+K_i}{s}.
$$

The second form uses the integral time $T_i=K_p/K_i$ and the derivative time $T_d=K_d/K_p$, which are often easier to read.
The transfer function $C(s)$ has one pole at the origin, which is the integrator, and two zeros, which are the roots of
$K_ds^2+K_ps+K_i$. The controller is attached in series with the plant as in Notebook 8.1.3, and the closed loop is
$T(s)=C(s)G(s)/[1+C(s)G(s)]$.

The derivative term is an approximation to an ideal differentiator, and in practice it is always filtered, as Section 5 explains.
For the analysis in this notebook we use the ideal form.
"""),

md(r"""
## 2. What each term does

The table below summarises the qualitative effect of increasing each gain on the closed-loop step response. It is a guide to
the direction of adjustment, not an exact law, because the gains interact through the closed-loop poles.

| Gain increased | Rise time | Overshoot | Settling time | Steady-state error |
|:--|:--|:--|:--|:--|
| $K_p$ | decreases | increases | little change | decreases, not removed |
| $K_i$ | decreases | increases | increases | removed (for a step) |
| $K_d$ | little change | decreases | decreases | little change |

The reasons are these. The proportional term adds stiffness: it makes the loop faster, but it also reduces the damping relative to
the stiffness, so the overshoot grows. The integral term removes the steady-state error because the integrator makes the open loop
type 1 (Section 6 of Notebook 8.1.2), but it adds a pole near the origin that slows the response and adds phase lag. The derivative term adds
damping, because the closed-loop damping term picks up a contribution proportional to $K_d$, and that reduces overshoot.

## 3. A design example: from P to PID

The lecture example is the mass–spring–damper $G(s)=1/(s^2+10s+20)$ with unit DC gain of the closed loop as the target. Its open
loop has a DC gain of only $0.05$, so an uncontrolled step response reaches a fifth of the commanded value with an error of
$0.95$. The design follows the order in which the terms are added: first a proportional gain to speed up the response, then a
derivative gain to damp it, then an integral gain to remove the error that remains. The code computes each controller and its
step response, and the measurements are compared with the table of Section 2.
"""),

code(r'''
G = TF([1.0], [1.0, 10.0, 20.0])
t = np.linspace(0, 8, 16001)
cases = {
    "open loop":      G,
    "P: Kp=300":      lc.feedback(TF([300.0], [1.0]) * G),
    "PD: Kp=300, Kd=10": lc.feedback(TF([10.0, 300.0], [1.0]) * G),
    "PI: Kp=30, Ki=70": lc.feedback(TF([30.0, 70.0], [1.0, 0.0]) * G),
    "PID: Kp=350, Ki=300, Kd=50": lc.feedback(TF([50.0, 350.0, 300.0], [1.0, 0.0]) * G),
}
rows = []
fig, ax = plt.subplots(figsize=(7.4, 4.0))
for (name, T_), c in zip(cases.items(), ["0.6", "C0", "C1", "C2", "C3"]):
    y = T_.step(t)
    fin = 1.0 if name.startswith(("PI", "PID")) else (G.dcgain() if name == "open loop" else T_.dcgain())
    m = lc.step_metrics(t, y, final=fin)
    rows.append((name, fin, m))
    ax.plot(t, y, color=c if c.startswith("C") else "grey", lw=2, label=name)
ax.axhline(1.0, color="k", lw=0.8, ls=":")
ax.set(xlabel="time (s)", ylabel="output", title="Lecture plant $1/(s^2+10s+20)$ under P, PD, PI and PID")
ax.set_ylim(-0.05, 1.5); ax.legend(fontsize=8, loc="lower right")
plt.tight_layout(); plt.show()

print(f"{'controller':28s} {'final':>7s} {'Mp %':>7s} {'t_r (s)':>8s} {'t_s (s)':>8s}")
for name, fin, m in rows:
    print(f"{name:28s} {fin:7.4f} {100*m['Mp']:7.2f} {m['tr']:8.3f} {m['ts']:8.3f}")
# assertions for the controller table
mP = rows[1][2]; mPD = rows[2][2]; mPI = rows[3][2]; mPID = rows[4][2]
assert abs(mP["Mp"] - 0.4007) < 1e-3 and abs(rows[1][1] - 300 / 320) < 1e-9
assert abs(mPD["Mp"] - 0.1535) < 1e-3 and abs(mPI["Mp"] - 0.0126) < 1e-3 and mPID["Mp"] < 1e-6
assert abs(rows[3][1] - 1.0) < 1e-9 and abs(rows[4][1] - 1.0) < 1e-9
'''),

md(r"""
The results make the design logic concrete.

* **P only** ($K_p=300$) speeds the response to a rise time of $0.07$ s, but it leaves a steady-state error of $0.0625$ (the final value is $300/320$) and an overshoot of $40\,\%$. The poles at $-5\pm j17.2$ show a lightly damped loop.
* **PD** ($K_d=10$) adds damping. The poles move to $-10\pm j14.8$, the overshoot falls to $15\,\%$ and the settling time to $0.29$ s. The steady-state error is unchanged, as the table predicts.
* **PI** ($K_p=30$, $K_i=70$) removes the error: the final value is exactly $1$. The proportional gain was reduced because the integrator also increases the overshoot, and keeping $K_p=300$ would double the effect. The response has an overshoot of $1.3\,\%$ and a rise time of $0.41$ s.
* **PID** ($K_p=350$, $K_i=300$, $K_d=50$) has no overshoot and a rise time of $0.055$ s. Its slowest closed-loop pole, at $-0.96$, has a small residue, so the output approaches $1$ with a slow final creep. The settling time of $0.83$ s is set by that pole, not by the fast transient.

The lesson is the standard procedure: first raise the speed with $K_p$, then add $K_d$ to reduce the overshoot, then add $K_i$ to remove the error, and adjust each gain using the table of Section 2 until the response is right. Keep the controller as simple as the specification allows, because each extra term adds tuning effort and sensitivity to noise.

## 4. Ziegler–Nichols tuning

Hand tuning is slow, and classical rules give a starting point. The Ziegler–Nichols methods come in two forms.

**The ultimate-gain method** uses the loop with proportional control only. The gain is raised until the closed loop oscillates steadily, at the **ultimate gain** $K_u$ with oscillation period $P_u$. The rules for a PID controller are $K_p=0.6K_u$, $T_i=P_u/2$ and $T_d=P_u/8$.

**The reaction-curve method** uses the open-loop step response, which is approximated by a first-order plus dead-time model $K e^{-Ls}/(Ts+1)$. The rules for PID are $K_p=1.2T/(KL)$, $T_i=2L$ and $T_d=L/2$.

For the ultimate-gain test we use $G=10/[s(s+1)(s+5)]$. Its stability limit is $K_u=3$ at $\omega=\sqrt5$, so $P_u=2\pi/\sqrt5=2.81$ s.
"""),

code(r'''
Gz = TF([10.0], [1.0, 6.0, 5.0, 0.0])
Ku, Pu = lc.ultimate_gain_period(Gz)
zn = lc.zn_ultimate(Ku, Pu)
print(f"Ku = {Ku:.4f},  Pu = {Pu:.4f} s")
print({k: round(float(v), 4) for k, v in zn.items()})
assert abs(Ku - 3.0) < 1e-6 and abs(Pu - 2 * np.pi / np.sqrt(5)) < 1e-4

C_zn = TF([zn["kd"], zn["kp"], zn["ki"]], [1.0, 0.0])
T_zn = lc.feedback(C_zn * Gz)
t2 = np.linspace(0, 30, 30001)
y_zn = T_zn.step(t2)
m_zn = lc.step_metrics(t2, y_zn, final=1.0)
print(f"ZN PID: overshoot {100*m_zn['Mp']:.1f} %,  settling (2 %) {m_zn['ts']:.2f} s,  closed loop stable: {T_zn.is_stable()}")
assert T_zn.is_stable() and abs(m_zn["Mp"] - 0.6182) < 2e-3
fig, ax = plt.subplots(figsize=(6.8, 3.6))
ax.plot(t2[:3000], y_zn[:3000], "C3", lw=2); ax.axhline(1, color="grey", lw=1)
ax.set(xlabel="time (s)", ylabel="output", title="Ziegler–Nichols PID on $10/[s(s+1)(s+5)]$")
plt.tight_layout(); plt.show()
'''),

md(r"""
The ultimate-gain rules give a PID controller with $K_p=1.80$, $K_i=1.28$ and $K_d=0.63$, and the closed loop is stable. The
response, however, overshoots by $62\,\%$ and takes $10$ s to settle. This is the well-known character of the Ziegler–Nichols rules:
they aim at a quarter-amplitude decay ratio, which is an aggressive target for a robot joint that must not overshoot. The rules give
a sensible starting point, which the designer then refines, usually by reducing the integral gain first, since the integrator causes most of the overshoot.

The reaction-curve method is the one used in practice on a robot joint, because it needs only a step response. The next cell
identifies a first-order plus dead-time model from a measured step using the tangent method, and then computes the controller. The
measured response is generated analytically here, so the identification can be checked against the true parameters $K=2$, $L=0.5$ and $T=3$.
"""),

code(r'''
K0, L0, T0 = 2.0, 0.5, 3.0
t3 = np.linspace(0, 30, 30001)
y_meas = np.where(t3 >= L0, K0 * (1 - np.exp(-(t3 - L0) / T0)), 0.0)     # measured step response of K e^{-Ls}/(Ts+1)
fit = lc.fit_foptd(t3, y_meas, u_step=1.0)
print("identified model:", {k: round(float(v), 4) for k, v in fit.items()})
assert abs(fit["K"] - K0) < 1e-3 and abs(fit["L"] - L0) < 5e-3 and abs(fit["T"] - T0) < 5e-3

rc = lc.zn_step(fit["K"], fit["L"], fit["T"])
print("reaction-curve PID:", {k: round(float(v), 4) for k, v in rc.items()})
Gd = TF([K0], [T0, 1.0]) * lc.pade_delay(L0, order=4)
C_rc = TF([rc["kd"], rc["kp"], rc["ki"]], [1.0, 0.0])
T_rc = lc.feedback(C_rc * Gd)
y_rc = T_rc.step(t3)
m_rc = lc.step_metrics(t3, y_rc, final=1.0)
print(f"reaction-curve PID: overshoot {100*m_rc['Mp']:.1f} %,  settling {m_rc['ts']:.2f} s,  stable {T_rc.is_stable()}")
assert T_rc.is_stable()
'''),

md(r"""
The tangent method recovers $K=2.000$, $L=0.500$ and $T=3.000$ from the measured response, and the rules then give $K_p=3.6$,
$T_i=1.0$ s and $T_d=0.25$ s. Like the ultimate-gain rules, this controller overshoots (by about $66\,\%$ in the simulation) and settles in
about $4.5$ s, so the designer should expect to refine it. Both methods are best regarded as the first step of a design, after
which the adjustments of Section 3 are made against the closed-loop response.

## 5. Implementation: filtered derivative and anti-windup

Two details decide whether a PID controller works on a real machine.

**The derivative must be filtered.** An ideal derivative amplifies high-frequency measurement noise without limit, and a
quantised encoder produces exactly such noise. The practical derivative is filtered with time constant $T_f$, so that its
transfer function is $K_d s/(T_f s+1)$, and $T_f$ is usually chosen as $T_d/N$ with $N$ between $5$ and $20$. With $K_d=K_pT_d$ and $T_f=T_d/N$ the
high-frequency gain is $K_d/T_f=NK_p$, a finite multiple of $K_p$.

**The integrator must not wind up.** When the actuator saturates, the control signal $u$ no longer follows the controller's
calculated value $u_{\rm unsat}$. If the integrator keeps accumulating the error, it winds up: it holds a large value that the
loop must then unwind, and the response overshoots badly. Anti-windup stops the accumulation while the output is saturated.
The `PID` class of `rgkit.linear_control` provides the filtered derivative, the set-point weighting and two anti-windup schemes,
*clamping* (conditional integration) and *back-calculation*.

The next cell demonstrates windup on a plant with a voltage limit: a second-order plant, a step set-point that exceeds what the
actuator can deliver for a while, and three controllers: no anti-windup, clamping, and back-calculation.
"""),

code(r'''
def run_saturated(aw, r_step=1.0, umax=1.2, T_end=15.0, dt=1e-3):
    """Simulate PI control of 1.5/(s^2+1.5 s+1.5) with an actuator limit |u| <= umax; returns t, y, u."""
    pid_ = PID(kp=2.0, ki=2.0, kd=0.0, Ts=dt, umin=-umax, umax=umax, antiwindup=aw)
    A_ = np.array([[0.0, 1.0], [-1.5, -1.5]]); B_ = np.array([[0.0], [1.5]]); C_ = np.array([[1.0, 0.0]])
    x_ = np.zeros(2); n_ = int(round(T_end / dt))
    ts_, ys_, us_ = np.zeros(n_), np.zeros(n_), np.zeros(n_)
    for k in range(n_):
        y_ = float((C_ @ x_).item())
        u_ = pid_(r_step, y_)
        ts_[k], ys_[k], us_[k] = k * dt, y_, u_
        x_ = x_ + dt * (A_ @ x_ + B_[:, 0] * np.clip(u_, -umax, umax))
    return ts_, ys_, us_

fig, ax = plt.subplots(1, 2, figsize=(10.6, 3.8))
summary = {}
for aw, c in [("none", "C3"), ("clamp", "C0"), ("backcalc", "C2")]:
    tt, yy, uu = run_saturated(aw)
    summary[aw] = lc.step_metrics(tt, yy, final=1.0)["Mp"]
    ax[0].plot(tt, yy, c, lw=2, label=f"anti-windup: {aw}")
    ax[1].plot(tt, uu, c, lw=1.6, label=aw)
ax[0].axhline(1.0, color="grey", lw=1); ax[0].set(xlabel="time (s)", ylabel="output", title="Set-point 1, actuator limit 1.2")
ax[0].legend(fontsize=8)
ax[1].axhline(1.2, color="grey", ls=":"); ax[1].axhline(-1.2, color="grey", ls=":")
ax[1].set(xlabel="time (s)", ylabel="control signal $u$", title="Command and saturation")
plt.tight_layout(); plt.show()
print({k: round(100 * v, 2) for k, v in summary.items()}, "overshoot (%)")
assert summary["clamp"] < summary["none"] - 0.05 and summary["backcalc"] < summary["none"] - 0.05
'''),

md(r"""
Without anti-windup the saturated integrator accumulates the error for as long as the actuator is at its limit, so the
response overshoots by $29\,\%$ before the integrator unwinds. Clamping holds the integrator still while the output is saturated,
and in this example it reduces the overshoot to $3\,\%$. Back-calculation feeds the difference between the saturated and the
calculated command back into the integrator with a tracking time constant, and with its default value it reduces the overshoot to
$12\,\%$, because it releases the integrator more slowly. Back-calculation is preferred when the limit is soft or the controller has
a derivative term, since its tracking time constant then sets how quickly the integrator is pulled back; for a hard voltage
limit, such as a motor's rating, clamping is the simpler and here the more effective choice.

## 6. A real joint: integral action in MuJoCo

In Notebook 8.1.2 a proportional voltage controller left a permanent gravity offset in the motor-driven joint. The offset was
$e_{ss}=\theta_d/(1+a)$ with $a=NK_tK_p/(Rk_g)$, which for $K_p=4$ V/rad is $0.0717$ rad at a set-point of $0.3$ rad. Integral action
is the cure: the integrator keeps accumulating while the error is non-zero, so it does not stop until the error is zero.

Before simulating, we check the linear closed loop. Augmenting the state of the joint model with the integral of the error, the
closed loop is stable for each integral gain tried below. As $K_i$ grows from $1$ to $5$ the slowest pole moves away from the
origin, from $-0.20$ to $-1.69$; at $K_i=10$ the two slow poles merge at $-1.92$, so we choose $K_i=5$, which gives two separated real poles.
"""),

code(r'''
p = js.dc_joint_params()
A_j, B_j, C_j, D_j = lc.dc_motor_ss(p["Kt"], p["Ke"], p["R"], p["L"], p["J"], p["b"], p["N"], kg=p["mgd"])
Kp_j = 4.0
for Ki_ in [1.0, 2.0, 5.0, 10.0]:
    Aa = np.block([[A_j - Kp_j * B_j @ C_j, Ki_ * B_j], [-C_j, np.zeros((1, 1))]])
    ev = np.linalg.eigvals(Aa)
    print(f"Ki = {Ki_:5.1f}: stable = {bool(np.all(ev.real < 0))},  slowest poles {np.round(np.sort(ev.real)[-2:], 3)}")
Ki_j = 5.0
Aa = np.block([[A_j - Kp_j * B_j @ C_j, Ki_j * B_j], [-C_j, np.zeros((1, 1))]])
assert np.all(np.linalg.eigvals(Aa).real < 0)
Ba = np.vstack([Kp_j * B_j, np.ones((1, 1))]); Ca = np.hstack([C_j, np.zeros((1, 1))])
print("linear steady state theta/theta_d =", round((Ca @ np.linalg.solve(-Aa, Ba)).item(), 6))
'''),

code(r'''
model = mujoco.MjModel.from_xml_string(js.dc_joint_xml(p, gravity=True, timestep=2e-4, with_scene=False))
thd = 0.3
pid_j = PID(kp=Kp_j, ki=Ki_j, kd=0.0, Ts=1e-3, umin=-p["vmax"], umax=p["vmax"], antiwindup="clamp")
pid_j.reset()
res_pi = js.simulate(model, mujoco.MjData(model), lambda tt, y: pid_j(thd, y), T=8.0, Ts=1e-3, q0=0.0)
th_pi = res_pi["q"]
err_pi = thd - th_pi[-1000:].mean()
print(f"MuJoCo with PI: steady-state error {err_pi:.6f} rad  (proportional alone: 0.0717 rad)")
assert abs(err_pi) < 2e-3 and np.max(np.abs(res_pi["u"])) <= p["vmax"] + 1e-9

fig, ax = plt.subplots(1, 2, figsize=(10.4, 3.7))
ax[0].plot(res_pi["t"], th_pi, "C0", lw=2, label=f"PI: $K_p={Kp_j:g}$, $K_i={Ki_j:g}$")
ax[0].axhline(thd, color="grey", ls=":", lw=1); ax[0].axhline(thd - 0.0717, color="C3", ls="--", lw=1, label="proportional offset")
ax[0].set(xlabel="time (s)", ylabel=r"joint angle $\theta$ (rad)", title="Set-point 0.3 rad"); ax[0].legend(fontsize=8)
ax[1].plot(res_pi["t"], res_pi["u"], "C2", lw=1.4); ax[1].axhline(p["vmax"], color="grey", ls=":")
ax[1].set(xlabel="time (s)", ylabel="voltage (V)", title="Command")
plt.tight_layout(); plt.show()
'''),

md(r"""
The PI controller brings the joint to the set-point to within about $10^{-6}$ rad of the target after 8 s. The proportional offset of
$0.0717$ rad from Notebook 8.1.2 has disappeared, because the integrator keeps building the voltage until the gravity torque is balanced.
The command stays inside the $24$ V limit throughout, so the saturation logic of Section 5 is not triggered. This is the standard
arrangement in a robot joint: a proportional–integral loop on position, with the motor's own current loop inside it.

## 7. Worked examples

**Example 8.1.4.1 — the closed-loop effect of $K_d$.** For the plant $1/(s^2+10s+20)$ with $K_p=300$, find the damping ratio of the
closed loop with and without $K_d=10$.

*Solution.* Without $K_d$ the characteristic equation is $s^2+10s+320=0$, so $\omega_n=\sqrt{320}$ and $\zeta=10/(2\sqrt{320})=0.280$.
With $K_d=10$ it is $s^2+20s+320=0$, so $\zeta=20/(2\sqrt{320})=0.559$. The derivative term doubles the damping coefficient and raises $\zeta$ to $0.56$.

**Example 8.1.4.2 — the integral gain that gives a stated settling time.** The PI controller of the lecture example with $K_p=30$ has a
closed-loop characteristic equation $s^3+10s^2+50s+70=0$. Check the claim that its dominant pole pair has real part about $-4$.

*Solution.* The complex pair is $-3.95\pm4.22j$, so its real part is $-3.95$, consistent with the estimate. The remaining real pole is $-2.09$, which is
the slowest mode and sets the tail of the response.

**Example 8.1.4.3 — the gravity offset and the integral gain.** For the MuJoCo joint with $K_p=4$ V/rad and a set-point of $0.3$ rad, how large must
$K_i$ be for the offset to decay within $2$ s?

*Solution.* The slow pole of the augmented system must have a real part of at least $-2$ to decay within $2$ s to within a few per cent. The
linear model with $K_i=2$ has its slowest pole at $-0.43$ and with $K_i=5$ at $-1.69$, so $K_i$ of about $5$ is needed for the faster decay.

## 8. Summary, common mistakes and exercises

| Term | Effect on the loop | Cost |
|:--|:--|:--|
| $K_p$ | faster, stiffer, less damped | overshoot, sensitivity to noise |
| $K_i$ | removes steady-state error | slower tail, overshoot, windup |
| $K_d$ | adds damping, reduces overshoot | amplifies noise (needs a filter) |

**Common mistakes.**

* Adding integral action without protecting it from actuator saturation.
* Using an ideal derivative on a noisy measurement.
* Applying the Ziegler–Nichols rules and accepting the response without refinement.
* Confusing the integral gain $K_i$ with the integral time $T_i$; the two are related by $K_i=K_p/T_i$.
* Concluding that a PI controller cures a disturbance in the transient: it removes the error only in the limit.

**Exercises.** Answers are in the blocks below; the verification cell checks them.

**8.1.4.1** For $G=1/(s^2+10s+20)$ with $K_p=300$ and $K_d=10$, find the overshoot of the closed loop.

<details><summary>Answer</summary>

$15.4\,\%$ (the step response is measured against its final value $0.9375$).

</details>

**8.1.4.2** Find the Ziegler–Nichols PID gains for a plant whose ultimate gain is $K_u=6$ with period $P_u=4$ s.

<details><summary>Answer</summary>

$K_p=3.6$, $T_i=2$ s, $T_d=0.5$ s, so $K_i=K_p/T_i=1.8$ and $K_d=K_pT_d=1.8$.

</details>

**8.1.4.3** For the reaction-curve model $K=1$, $L=2$ s, $T=5$ s, find the PID gains.

<details><summary>Answer</summary>

$K_p=1.2\cdot5/(1\cdot2)=3.0$, $T_i=4$ s, $T_d=1$ s, so $K_i=0.75$ and $K_d=3.0$.

</details>

**8.1.4.4** For the MuJoCo joint with PI gains $K_p=4$, $K_i=5$, compute the steady-state error for a set-point of $0.1$ rad.

<details><summary>Answer</summary>

Zero (to within the simulation tolerance), because integral action removes the error for any set-point inside the voltage limit.

</details>

**8.1.4.5** A PI controller has $K_p=2$ and $K_i=4$. Find the integral time $T_i$ and the zero of the controller.

<details><summary>Answer</summary>

$T_i=K_p/K_i=0.5$ s, and the controller $K_p(1+1/(T_is))$ has its zero at $s=-1/T_i=-2$ rad/s.

</details>
"""),

code(r'''
# ---- Verification of the exercise answers ----------------------------------------------------------
# 8.1.4.1
Gx = TF([1.0], [1.0, 10.0, 20.0])
Tx = lc.feedback(TF([10.0, 300.0], [1.0]) * Gx)
yx = Tx.step(t); mx = lc.step_metrics(t, yx, final=Tx.dcgain())
print(f"8.1.4.1: overshoot {100*mx['Mp']:.2f} %"); assert abs(mx["Mp"] - 0.154) < 1e-3
# 8.1.4.2
zn2 = lc.zn_ultimate(6.0, 4.0); print("8.1.4.2:", {k: round(float(v), 4) for k, v in zn2.items()})
assert abs(zn2["kp"] - 3.6) < 1e-9 and abs(zn2["Ti"] - 2.0) < 1e-9 and abs(zn2["Td"] - 0.5) < 1e-9
# 8.1.4.3
zn3 = lc.zn_step(1.0, 2.0, 5.0); print("8.1.4.3:", {k: round(float(v), 4) for k, v in zn3.items()})
assert abs(zn3["kp"] - 3.0) < 1e-9 and abs(zn3["Ti"] - 4.0) < 1e-9 and abs(zn3["Td"] - 1.0) < 1e-9
# 8.1.4.4 (linear check; the MuJoCo result was asserted above for 0.3 rad)
A4 = np.block([[A_j - Kp_j * B_j @ C_j, Ki_j * B_j], [-C_j, np.zeros((1, 1))]])
B4 = np.vstack([Kp_j * B_j, np.ones((1, 1))]); C4 = np.hstack([C_j, np.zeros((1, 1))])
print("8.1.4.4: linear steady state", round((C4 @ np.linalg.solve(-A4, B4)).item(), 6))
# 8.1.4.5
print("8.1.4.5: Ti =", 2.0 / 4.0, " zero at", -4.0 / 2.0)
assert abs(2.0 / 4.0 - 0.5) < 1e-12
'''),

md(r"""
## Further reading and lectures

* Ogata, *Modern Control Engineering* — PID control, the Ziegler–Nichols rules and their derivation.
* Åström & Murray, *Feedback Systems* — the PID controller, filtered derivatives and integrator windup.
* Craig, *Introduction to Robotics*, Ch. 9 — control of a manipulator joint with the PID structure.
* Lectures: """ + f"{NANDI2}; {BRUNTON}; {TECHTALKS}." + r"""
"""),

# INTERACTIVE-BLOCK (animation and explorer, added to follow the style guide)

md(r"""
## Explorer: the three PID gains

Move the gains and watch the closed-loop step response and its poles. The plant is the lecture example $1/(s^2+10s+20)$. The
controller is $K_p+K_i/s+K_ds$; the proportional gain speeds the response, the integral gain removes the offset, and the derivative
gain adds damping, as Section 2 described. In the published notebook the explorer appears at its default setting.
"""),

code(r'''
def explore_pid(Kp_=30.0, Ki_=70.0, Kd_=0.0):
    G_p = TF([1.0], [1.0, 10.0, 20.0])
    T_p = lc.feedback(TF([Kd_, Kp_, Ki_], [1.0, 0.0]) * G_p)
    t_p = np.linspace(0, 8, 1600)
    fig_p, ax_p = plt.subplots(1, 2, figsize=(10.4, 3.7))
    if T_p.is_stable():
        ax_p[0].plot(t_p, T_p.step(t_p), "C0", lw=2)
    ax_p[0].axhline(1.0, color="grey", lw=1, ls=":")
    ax_p[0].set(xlabel="time (s)", ylabel="output", title="Closed-loop step response", ylim=(-0.3, 2.0))
    cp.pz_map(ax_p[1], poles=T_p.poles(), color="C3")
    ax_p[1].set(xlabel=r"Re $s$", ylabel=r"Im $s$", title="Closed-loop poles", xlim=(-12, 1), ylim=(-8, 8))
    plt.tight_layout(); plt.show()
interact(explore_pid,
         Kp_=widgets.FloatSlider(value=30.0, min=1.0, max=200.0, step=1.0, description=r"$K_p$"),
         Ki_=widgets.FloatSlider(value=70.0, min=0.0, max=200.0, step=1.0, description=r"$K_i$"),
         Kd_=widgets.FloatSlider(value=0.0, min=0.0, max=60.0, step=0.5, description=r"$K_d$"))
'''),

md(r"""
## Animation: adding derivative action

With $K_p=30$ and $K_i=70$ held fixed, the derivative gain $K_d$ grows from $0$ to $60$. The overshoot of the proportional-integral
response falls as the derivative action adds damping, which is the effect of Section 2 seen as a motion.
"""),

code(r'''
Kd_frames = np.linspace(0.0, 60.0, 40)
t_kd = np.linspace(0, 4, 800)
fig_k, ax_k = plt.subplots(figsize=(6.4, 3.6))
(line_k,) = ax_k.plot([], [], "C0", lw=2)
ax_k.axhline(1.0, color="grey", lw=1, ls=":")
ax_k.set(xlim=(0, 4), ylim=(-0.2, 1.8), xlabel="time (s)", ylabel="output", title="PI plus derivative action")
label_k = ax_k.text(2.5, 1.5, "", fontsize=11)
def update_kd(kd_):
    T_k = lc.feedback(TF([kd_, 30.0, 70.0], [1.0, 0.0]) * TF([1.0], [1.0, 10.0, 20.0]))
    line_k.set_data(t_kd, T_k.step(t_kd))
    label_k.set_text(fr"$K_d={kd_:.1f}$")
    return line_k, label_k
animate(fig_k, update_kd, Kd_frames, interval=100, gif="assets/8.1.4-kd-sweep.gif", n_keyframes=4,
        keyframe_titles=[fr"$K_d={Kd_frames[k]:.0f}$" for k in [0, 13, 26, 39]])
'''),

nav_for("8.1.4"),
]

if __name__ == "__main__":
    build(cells, f"{CH_DIR}/{FN}")
