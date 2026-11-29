import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))
from tools.sources.common.rmc01_common import *
from tools.nbbuild import nav_for

K = 2
FN = "8.1.2-time-response-stability-and-steady-state-error.ipynb"
cells = [
header(COURSE, CHAPTER, "8.1.2", "Time Response, Stability and Steady-State Error",
       f"{CH_DIR}/{FN}", [
    ("Primary reading", "Ogata, *Modern Control Engineering* — the chapters on transient response, on stability and the Routh test, and on steady-state error · Craig, *Introduction to Robotics*, Ch. 9 (feedback and second-order systems)"),
    ("Parallel reading", "Franklin, Powell & Emami-Naeini, *Feedback Control of Dynamic Systems* (time response and error constants) · Spong, Hutchinson & Vidyasagar, Ch. 8 (independent-joint control)"),
    ("Lectures", f"{NANDI2} · {BRUNTON}"),
    ("Prerequisites", f"{M5} · {M6} · Notebook 8.1.1 of this chapter (transfer functions and the DC-motor joint)"),
    ("Study time", "about 3 hours"),
], """\
A robot joint is only useful if it reaches the angle that was asked for, quickly enough, without overshooting into the
link next to it, and without a permanent offset caused by gravity. The three questions that answer this are the subject of
this notebook: how a second-order system responds to a step, whether the closed loop is stable at all, and how large the
error is once the transient has died away. We build the answers from the poles of the closed loop, check the stability
test that avoids computing poles at all (the Routh–Hurwitz array), and then measure the steady-state offset that
gravity produces in a real motor-driven joint simulated in MuJoCo, comparing it with the prediction."""),

md(r"""
## Learning objectives

1. Derive the step response of a first-order system and state its time constant, rise time and settling time.
2. Derive the standard closed-form step-response figures of a second-order system (overshoot, peak time, rise time, settling time) in terms of $\omega_n$ and $\zeta$, and invert them to meet a specification.
3. Relate the location of closed-loop poles in the $s$-plane to stability and to the shape of the transient response.
4. Apply the Routh–Hurwitz criterion to a characteristic polynomial, including the special cases, and find the range of gain for which a loop is stable.
5. Classify a unity-feedback loop by its type and compute the static error constants and the step, ramp and parabolic steady-state errors.
6. Predict the steady-state offset that gravity causes under proportional voltage control of a motor-driven joint, and verify it in MuJoCo.

## Contents

1. [Why the time response matters](#1.-Why-the-time-response-matters)
2. [First-order systems](#2.-First-order-systems)
3. [Second-order systems](#3.-Second-order-systems)
4. [Poles, modes and stability](#4.-Poles,-modes-and-stability)
5. [The Routh–Hurwitz criterion](#5.-The-Routh–Hurwitz-criterion)
6. [Steady-state error and system type](#6.-Steady-state-error-and-system-type)
7. [A real joint under gravity in MuJoCo](#7.-A-real-joint-under-gravity-in-MuJoCo)
8. [Worked examples](#8.-Worked-examples)
9. [Summary, common mistakes and exercises](#9.-Summary,-common-mistakes-and-exercises)
"""),

code(SETUP + r'''
from rgkit import linear_control as lc, control_plots as cp, joint_sim as js
from rgkit.linear_control import TF
import mujoco
from scipy.linalg import expm
'''),

md(r"""
## 1. Why the time response matters

Take a joint that must move from $0$ to a set-point $\theta_d$. Its closed-loop response $\theta(t)$ is judged by four
quantities. The **rise time** says how fast the joint reaches the target for the first time; the **overshoot** says how far
it passes the target, which matters when a tool must not strike a workpiece; the **settling time** says when it has
finally stayed inside a tolerance band; and the **steady-state error** is what remains after an infinite time. Each of
these is a property of the transfer function from set-point to output, and each can be read from its poles and zeros.

The procedure of this notebook is always the same. Write the closed-loop transfer function $T(s)=Y(s)/R(s)$. Find its
poles. The poles fix the form of every term of the response, and the steady-state error follows from the value of $T$ at
$s=0$ or from the error constants of the open loop. We start with the simplest case.

## 2. First-order systems

A **first-order system** has the transfer function

$$
G(s)=\frac{K}{\tau s+1},
$$

with DC gain $K$ and time constant $\tau$. For a unit step, $Y(s)=K/[s(\tau s+1)]$; partial fractions give

$$
y(t)=K\big(1-e^{-t/\tau}\big),\qquad t\ge0 .
$$

The output rises with an initial slope $K/\tau$, and after one time constant it has covered $1-e^{-1}=63.2\,\%$ of its final value
$K$. The **10–90 % rise time** is $t_r=\tau\ln 9\approx2.20\,\tau$, and the time to stay within 2 % of the final value
(the **2 % settling time**) is $t_s=\tau\ln 50\approx3.91\,\tau$. The rule "settling time equals four time constants" is an
approximation of this value.

The next cell draws the step response for three time constants and measures the rise and settling times with
`rgkit.linear_control.step_metrics`, then checks them against the formulas.
"""),

code(r'''
tau_list = [0.05, 0.1, 0.2]
t = np.linspace(0, 1.2, 4801)
fig, ax = plt.subplots(figsize=(7.4, 3.8))
for tau_, c in zip(tau_list, ["C0", "C1", "C2"]):
    G1 = lc.first_order(2.0, tau_)                      # K = 2, so the final value is 2
    y = G1.step(t)
    met = lc.step_metrics(t, y, final=2.0)
    ax.plot(t, y, c, lw=2, label=fr"$\tau={tau_}$ s")
    assert abs(met["tr"] - np.log(9) * tau_) / (np.log(9) * tau_) < 2e-3
    assert abs(met["ts"] - np.log(50) * tau_) / (np.log(50) * tau_) < 2e-2
    print(f"tau = {tau_:4.2f} s:  rise {met['tr']:.4f} s (ln9 tau = {np.log(9) * tau_:.4f}),  "
          f"settling {met['ts']:.4f} s (ln50 tau = {np.log(50) * tau_:.4f})")
ax.axhline(2.0, color="grey", ls="--", lw=1); ax.axhline(2.0 * 0.98, color="grey", ls=":", lw=1)
ax.set(xlabel="time (s)", ylabel="output $y(t)$", title=r"First-order step response, $K=2$")
ax.legend(); plt.tight_layout(); plt.show()
'''),

md(r"""
## 3. Second-order systems

Most joints, once a loop is closed, behave like a second-order system with two poles. The standard form is

$$
G(s)=\frac{\omega_n^2}{s^2+2\zeta\omega_n s+\omega_n^2},
$$

where $\omega_n$ is the **natural frequency** and $\zeta$ the **damping ratio**. The poles are
$s=-\zeta\omega_n\pm j\,\omega_n\sqrt{1-\zeta^2}$ for $0\le\zeta<1$ (underdamped). The real part $\sigma=\zeta\omega_n$ sets how
fast the transient decays, and the imaginary part $\omega_d=\omega_n\sqrt{1-\zeta^2}$ sets the frequency of the ringing.

For $0<\zeta<1$ the unit-step response has the closed-form figures

$$
\begin{aligned}
M_p &= \exp\!\Big(-\frac{\pi\zeta}{\sqrt{1-\zeta^2}}\Big) &&\text{(fractional overshoot)},\\
t_p &= \frac{\pi}{\omega_d} &&\text{(peak time)},\\
t_r &\approx \frac{\pi-\arccos\zeta}{\omega_d} &&\text{(0–100 % rise time)},\\
t_s &= \frac{-\ln\!\big(0.02\sqrt{1-\zeta^2}\big)}{\zeta\omega_n} \approx \frac{4}{\zeta\omega_n} &&\text{(envelope estimate of the 2 % settling time)} .
\end{aligned}
$$

The settling formula comes from the envelope $e^{-\zeta\omega_n t}/\sqrt{1-\zeta^2}$ of the oscillation: it is the time at which
the envelope falls to the 2 % band edge. For lightly damped responses the envelope is almost reached at the last excursion,
and the formula matches the simulation to within about half a per cent (the cell below checks $\zeta=0.2$ and $0.5$). For a
well-damped response, such as $\zeta=0.8$, the envelope is far from the band when the response settles, so the formula is
conservative: the true settling time is about a third shorter. The formula is therefore an upper bound in the cases we
check. The simple rule $4/(\zeta\omega_n)$ drops the $\sqrt{1-\zeta^2}$ term and is slightly optimistic.

The overshoot depends on $\zeta$ alone, and it can be inverted: $\zeta=-\ln M_p/\sqrt{\pi^2+\ln^2M_p}$. The settling time
depends on the product $\zeta\omega_n$, so for a given overshoot the settling time is set by the natural frequency. The
first cell below confirms the formulas against a numerical simulation for a range of damping ratios.
"""),

code(r'''
zetas = [0.2, 0.5, 0.8]
t = np.linspace(0, 60, 120001)
fig, ax = plt.subplots(1, 2, figsize=(10.4, 3.8))
for z, c in zip(zetas, ["C3", "C0", "C2"]):
    G2 = lc.second_order(1.0, z)                                    # wn = 1 rad/s
    y = G2.step(t)
    met = lc.step_metrics(t, y, final=1.0)
    cf = lc.second_order_metrics(1.0, z)
    assert abs(met["Mp"] - cf["Mp"]) < 2e-3
    assert abs(met["tp"] - cf["tp"]) < 5e-3
    assert met["ts"] <= cf["ts"] + 0.02           # the envelope estimate is an upper bound on the settling time
    if z < 0.6:
        assert abs(met["ts"] - cf["ts"]) / cf["ts"] < 0.01   # and it is tight for lightly damped responses
    ax[0].plot(t, y, c, lw=2, label=fr"$\zeta={z}$  ($M_p={100 * cf['Mp']:.1f}\,\%$)")
    print(f"zeta={z}: Mp {100*met['Mp']:.2f}% (formula {100*cf['Mp']:.2f}%), tp {met['tp']:.3f} (formula {cf['tp']:.3f}), "
          f"ts {met['ts']:.3f} (formula {cf['ts']:.3f})")
ax[0].axhline(1, color="grey", lw=1); ax[0].set(xlabel=r"$\omega_n t$", ylabel="output", title=r"Step responses, $\omega_n=1$ rad/s")
ax[0].legend(fontsize=9)

z_grid = np.linspace(0.01, 0.99, 300)
ax[1].plot(z_grid, 100 * np.exp(-np.pi * z_grid / np.sqrt(1 - z_grid**2)), "C0", lw=2)
for z_ in [0.2, 0.5, 0.8]:
    ax[1].plot([z_], [100 * lc.second_order_metrics(1, z_)["Mp"]], "ko", ms=5)
ax[1].set(xlabel=r"damping ratio $\zeta$", ylabel="overshoot (%)", title="Overshoot depends only on $\\zeta$")
plt.tight_layout(); plt.show()

# Inverting the overshoot formula
z10 = lc.zeta_from_overshoot(0.10)
print(f"damping ratio for 10 % overshoot: {z10:.4f}; check: Mp = {100*lc.second_order_metrics(1, z10)['Mp']:.3f} %")
assert abs(lc.second_order_metrics(1, z10)["Mp"] - 0.10) < 1e-9
'''),

md(r"""
The interactive explorer below lets you change $\omega_n$ and $\zeta$ and watch the step response and the pole pair
move together. Set $\zeta$ near $1$ and the response loses its overshoot; set it below $0.3$ and the ringing becomes long.
In the published notebook the explorer appears at its default setting.
"""),

code(r'''
def explore(wn_=10.0, zeta_=0.5):
    t_ = np.linspace(0, 3.0, 1500)
    G_ = lc.second_order(wn_, zeta_)
    y_ = G_.step(t_)
    met_ = lc.second_order_metrics(wn_, zeta_)
    fig_, ax_ = plt.subplots(1, 2, figsize=(10.2, 3.6))
    ax_[0].plot(t_, y_, "C0", lw=2); ax_[0].axhline(1, color="grey", lw=1)
    ax_[0].set(xlabel="time (s)", ylabel="output", title=f"Overshoot {100*met_['Mp']:.1f} %, settling {met_['ts']:.2f} s")
    p_ = G_.poles()
    cp.pz_map(ax_[1], poles=p_, color="C3")
    ax_[1].set_xlim(-3.5 * wn_ / 2, 1); ax_[1].set_ylim(-1.2 * wn_, 1.2 * wn_)
    ax_[1].set(xlabel=r"Re $s$", ylabel=r"Im $s$", title="Closed-loop poles")
    plt.tight_layout(); plt.show()

interact(explore, wn_=widgets.FloatSlider(value=10.0, min=2.0, max=20.0, step=0.5, description=r"$\omega_n$"),
         zeta_=widgets.FloatSlider(value=0.5, min=0.05, max=1.2, step=0.05, description=r"$\zeta$"))
'''),

md(r"""
## 4. Poles, modes and stability

The response of a linear system is a sum of **modes**, one for each pole $p$ of the closed loop, of the form $e^{pt}$
(multiplied by a polynomial in $t$ if the pole is repeated). Consequently the location of the poles decides what the
response looks like.

* **Stable**: all poles have negative real parts. Every mode decays, so every bounded input produces a bounded output.
* **Marginally stable**: no pole with a positive real part, and at least one pole on the imaginary axis (a sustained oscillation).
* **Unstable**: at least one pole with a positive real part, or a repeated pole on the imaginary axis.

The region of stability is therefore the left half of the $s$-plane. A pole at real $-\sigma$ gives a non-oscillating mode
with time constant $1/\sigma$; a complex pair with real part $-\sigma$ and imaginary part $\omega_d$ gives an oscillation of
period $2\pi/\omega_d$ that decays with the same time constant.

The example below is the lecture case of a mass–spring–damper with transfer function $1/(s^2+10s+20)$. It is overdamped:
both poles are real. We then close the loop with a proportional gain $K_p=300$, which moves the poles into a complex pair
and makes the loop lightly damped.
"""),

code(r'''
G_ex = lc.TF([1.0], [1.0, 10.0, 20.0])
print("open-loop poles:", np.round(G_ex.poles(), 4), "  DC gain:", G_ex.dcgain())

Kp = 300.0
T_cl = lc.feedback(G_ex * Kp)                 # unity feedback: T = Kp G / (1 + Kp G)
print("closed-loop denominator:", T_cl.den, "  poles:", np.round(T_cl.poles(), 3))
print("stable:", T_cl.is_stable())
sig, wd = 5.0, np.sqrt(20 + Kp - 25)
assert np.allclose(np.sort_complex(T_cl.poles()), np.sort_complex(np.array([-5 + 1j * wd, -5 - 1j * wd])))
zeta_cl = 5.0 / np.sqrt(20 + Kp)
print(f"closed loop: sigma = {sig}, omega_d = {wd:.3f}, zeta = {zeta_cl:.3f}")

fig, ax = plt.subplots(1, 2, figsize=(10.4, 3.8))
cp.pz_map(ax[0], poles=G_ex.poles(), color="C0", label="open loop")
cp.pz_map(ax[0], poles=T_cl.poles(), color="C3", label=f"$K_p={Kp:.0f}$")
ax[0].axvline(0, color="k", lw=0.8); ax[0].set(xlabel=r"Re $s$", ylabel=r"Im $s$", title="Pole map"); ax[0].legend()
t = np.linspace(0, 2, 2001)
y = T_cl.step(t)
ax[1].plot(t, y, "C3", lw=2); ax[1].axhline(Kp / (Kp + 20), color="grey", ls=":", lw=1)
ax[1].set(xlabel="time (s)", ylabel="output", title="Step response with $K_p=300$")
plt.tight_layout(); plt.show()
'''),

md(r"""
The two poles at $-2.76$ and $-7.24$ of the open loop have moved to $-5\pm j17.2$ after the gain is applied. The damping
ratio is $\zeta=5/\sqrt{320}\approx0.28$, so the response overshoots and rings, as the figure shows. The final value is not $1$:
it is $300/320=0.94$, a steady-state error of $6\,\%$. Section 6 explains where that offset comes from.

## 5. The Routh–Hurwitz criterion

To find the poles of a polynomial of degree $n$ one must solve an equation of degree $n$. For stability one only needs
the signs of the roots, and the **Routh–Hurwitz** criterion provides them from the coefficients. Write the characteristic
polynomial $a_ns^n+a_{n-1}s^{n-1}+\dots+a_0$ and build the **Routh array**: the first two rows are the coefficients taken
alternately, and every later entry is

$$
b_k=-\frac{1}{c_1}\det\begin{bmatrix}c_1 & c_{k+1}\\ d_1 & d_{k+1}\end{bmatrix},
$$

where $c_1$ and $c_{k+1}$ are entries of the row above and $d_1$, $d_{k+1}$ are entries of the row two places above. The
criterion states that **the number of sign changes in the first column equals the number of roots in the right half-plane**.
Zero roots on the imaginary axis appear as zeros in the first column, and special cases arise when a zero appears in the
first column or a whole row vanishes. A necessary condition is that all coefficients are present and of the same sign. For a
cubic $s^3+a_2s^2+a_1s+a_0$ the criterion reduces to $a_2>0$, $a_0>0$ and $a_2a_1>a_0$.

The first example is the unity-feedback loop with $G(s)=1000/[(s+2)(s+3)(s+5)]$, whose characteristic polynomial is
$s^3+10s^2+31s+1030$. The array has first column $1,\ 10,\ -72,\ 103$. There are two sign changes, so two closed-loop poles
lie in the right half-plane and the loop is unstable.
"""),

code(r'''
coeffs = [1, 10, 31, 1030]
table, info = lc.routh_array(coeffs)
print("first column:", np.round(info["first_column"], 3), "  sign changes:", info["sign_changes"])
stable, nrhp = lc.routh_stability(coeffs)
roots = np.roots(coeffs)
print("roots:", np.round(roots, 3), "  right-half-plane roots:", int(np.sum(roots.real > 0)))
assert info["sign_changes"] == 2 and np.sum(roots.real > 0) == 2 and not stable
assert np.allclose(sorted(roots.real), sorted([-13.4143, 1.7071, 1.7071]), atol=1e-3)
'''),

md(r"""
### Using the Routh array to find a gain range

The more common use of the criterion is to find the gain for which a loop stays stable. Take $G(s)=K/[s(s+2)(s+4)]$ in
unity feedback. The characteristic polynomial is $s^3+6s^2+8s+K$, and the Routh array is

$$
\begin{array}{c|cc}
s^3 & 1 & 8\\
s^2 & 6 & K\\
s^1 & (48-K)/6 & 0\\
s^0 & K & \\
\end{array}
$$

All first-column entries are positive exactly when $0<K<48$. At $K=48$ the $s^1$ row vanishes. The auxiliary polynomial
$6s^2+48$ then gives the frequency of the sustained oscillation, $\omega=\sqrt8\approx2.83$ rad/s. The root locus below shows
the same boundary: the two branches that leave the imaginary axis do so at $K=48$.
"""),

code(r'''
G_rl = lc.TF([1.0], [1.0, 6.0, 8.0, 0.0])          # s(s+2)(s+4) = s^3+6s^2+8s
gains = np.linspace(0.01, 80, 2000)
fig, ax = plt.subplots(figsize=(6.4, 4.4))
cp.root_locus_plot(ax, G_rl, gains, mark_gains=(48,), xlim=(-7, 1.5), ylim=(-4, 4))
ax.set_title("Root locus of $K/[s(s+2)(s+4)]$: stable for $0<K<48$")
plt.tight_layout(); plt.show()

for K_, expect in [(10, True), (47, True), (48, False), (60, False)]:
    st, _ = lc.routh_stability([1, 6, 8, K_])
    r_ = np.roots([1, 6, 8, K_])
    print(f"K = {K_:3d}: Routh stable = {st},  max Re(pole) = {r_.real.max():+.4f}")
    if K_ < 48: assert st and r_.real.max() < 0
    if K_ > 48: assert not st and r_.real.max() > 0
assert np.isclose(np.sqrt(8), 2.8284, atol=1e-4)
'''),

md(r"""
## 6. Steady-state error and system type

Once the transient has died away, the error $e(t)=r(t)-y(t)$ of a stable unity-feedback loop approaches a limit
$e_{ss}$. Its value depends on the input and on the **open-loop** transfer function $L(s)=G_c(s)G(s)$. Let
$L(s)=K_L\,\dfrac{\prod(s+z_i)}{s^N\prod(s+p_j)}$, where $N$ is the number of poles at the origin. $N$ is the **system type**. The
**static error constants** are

$$
K_p=\lim_{s\to0}L(s),\qquad K_v=\lim_{s\to0}sL(s),\qquad K_a=\lim_{s\to0}s^2L(s),
$$

and the steady-state errors for the standard test inputs follow from them.

| type $N$ | $K_p$ | $K_v$ | $K_a$ | step error $1/(1+K_p)$ | ramp error $1/K_v$ | parabolic error $1/K_a$ |
|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| 0 | finite | $0$ | $0$ | finite | $\infty$ | $\infty$ |
| 1 | $\infty$ | finite | $0$ | $0$ | finite | $\infty$ |
| 2 | $\infty$ | $\infty$ | finite | $0$ | $0$ | finite |

The table explains why adding an integrator (a pole at the origin) removes an error that a proportional controller leaves
behind: it raises the type by one, and the step error becomes zero. The price is a pole that slows the approach to the
final value. The cell below computes the constants with `lc.steady_state_error_constants` for three open loops and checks
the errors against simulations of the closed loop.
"""),

code(r'''
loops = {
    "type 0: 2/(s+2)":            TF([2.0], [1.0, 2.0]),
    "type 1: 10/(s(s+1)(s+5))":   TF([10.0], [1.0, 6.0, 5.0, 0.0]),
    "type 2: 2/(s^2(s+4))":       TF([2.0], [1.0, 4.0, 0.0, 0.0]),
}
for name, L_ in loops.items():
    c = lc.steady_state_error_constants(L_)
    print(f"{name:28s} type {c['type']}  Kp={c['Kp']:8.3f}  Kv={c['Kv']:8.3f}  Ka={c['Ka']:8.3f}")
assert lc.steady_state_error_constants(loops["type 0: 2/(s+2)"])["type"] == 0
assert np.isclose(lc.steady_state_error_constants(loops["type 1: 10/(s(s+1)(s+5))"])["Kv"], 2.0)
assert np.isclose(lc.steady_state_error_constants(loops["type 2: 2/(s^2(s+4))"])["Ka"], 0.5)

# Simulated errors of the closed loops
t = np.linspace(0, 60, 60001)
def closed_error(L_, r_signal):
    T_ = lc.feedback(L_)                                  # T = L/(1+L)
    y_ = T_.lsim(r_signal, t)
    return r_signal - y_

e_step_0 = closed_error(loops["type 0: 2/(s+2)"], np.ones_like(t))
e_ramp_1 = closed_error(loops["type 1: 10/(s(s+1)(s+5))"], t)
print(f"type 0, step: e_ss simulated {e_step_0[-1]:.4f}, predicted {1 / (1 + 1):.4f}")
print(f"type 1, ramp: e_ss simulated {e_ramp_1[-1]:.4f}, predicted {1 / 2:.4f}")
assert abs(e_step_0[-1] - 0.5) < 1e-3
assert abs(e_ramp_1[-1] - 0.5) < 1e-2
'''),

md(r"""
The simulated errors agree with the formulas. The type-0 loop $2/(s+2)$ has $K_p=1$, so its step error is $1/(1+1)=0.5$, and
the type-1 loop has $K_v=2$, so its ramp error is $0.5$. The structure of the table is the important result: a type-0 loop
keeps a finite step error whatever the gain, and it cannot follow a ramp at all.

## 7. A real joint under gravity in MuJoCo

Now we return to the robot joint of Notebook 8.1.1: a rod of mass $m$ and length $\ell$ hanging from a hinge, driven by a
DC motor through a gear of ratio $N$ and supplied with a voltage. The model is built by `rgkit.joint_sim.dc_joint_xml` as a
MuJoCo MJCF file. Its parameters, read from `dc_joint_params`, are $N=50$, $K_t=0.030$, $R=1.2\,\Omega$ and $m=0.8$ kg,
$\ell=0.4$ m. The gravity stiffness at the hanging position is $k_g=mg\ell/2=1.5696$ N m/rad, and the voltage limit is $24$ V.

Use proportional voltage control, $V=K_p(\theta_d-\theta)$. At steady state the speed is zero, so the armature current is
$i=V/R$ and the motor torque is $NK_tV/R$. The gravity torque, linearised about the hanging position, is $k_g\theta$. Balancing
the two gives $\theta=a(\theta_d-\theta)$ with

$$
a=\frac{N K_t}{R}\,\frac{K_p}{k_g},\qquad
\boxed{\;e_{ss}=\theta_d-\theta=\frac{\theta_d}{1+a}\;}
$$

With $NK_t/R=1.25$ N m/V and $K_p=4$ V/rad, $a=3.185$, and a set-point of $0.3$ rad leaves an offset of $0.0717$ rad. This is
a **disturbance-induced** error, of the kind Section 6 says a type-0 loop cannot remove. We check the prediction first with the linear
state-space model, then with MuJoCo. Both use the same parameters.
"""),

code(r'''
p = js.dc_joint_params()
kmotor = p["N"] * p["Kt"] / p["R"]                    # N m per volt at standstill
kg = p["mgd"]                                         # gravity stiffness m g ell / 2
Kp_j, thd = 4.0, 0.3
a_pred = kmotor * Kp_j / kg
e_pred = thd / (1 + a_pred)
print(f"NKt/R = {kmotor:.3f} N m/V,  kg = {kg:.4f} N m/rad,  a = {a_pred:.4f}")
print(f"predicted steady-state error {e_pred:.5f} rad  (theta_ss = {thd - e_pred:.5f} rad)")

# Linear model: state [theta, omega, i], input V, output theta
A_, B_, C_, D_ = lc.dc_motor_ss(p["Kt"], p["Ke"], p["R"], p["L"], p["J"], p["b"], p["N"], kg=kg)
Acl = A_ - Kp_j * B_ @ C_
Bcl = Kp_j * B_
print("linear closed-loop eigenvalues:", np.round(np.linalg.eigvals(Acl), 3))
assert np.all(np.linalg.eigvals(Acl).real < 0)
ss_lin = (C_ @ np.linalg.solve(-Acl, Bcl)).item()     # steady state for a unit set-point
print(f"linear model: theta_ss / theta_d = {ss_lin:.5f}, predicted {a_pred / (1 + a_pred):.5f}")
assert abs(ss_lin - a_pred / (1 + a_pred)) < 1e-9
'''),

md(r"""
The linear model gives the steady-state ratio $a/(1+a)$ exactly, as the derivation predicts. The next cell simulates the
full MuJoCo model, with the same gains, with the nonlinear gravity term and the actuator's own current dynamics. We use
`rgkit.joint_sim.simulate`, which samples the controller every millisecond. Notice that the simulation uses the true
joint angle, not the linear model.
"""),

code(r'''
model = mujoco.MjModel.from_xml_string(js.dc_joint_xml(p, gravity=True, timestep=2e-4, with_scene=False))
data = mujoco.MjData(model)
ctrl_fn = lambda tt, y: Kp_j * (thd - y)              # voltage command in volts
res = js.simulate(model, data, ctrl_fn, T=4.0, Ts=1e-3, q0=0.0)

th = res["q"]
theta_ss_sim = th[-500:].mean()                       # average over the last 0.5 s
err_sim = thd - theta_ss_sim
print(f"MuJoCo steady state: theta = {theta_ss_sim:.5f} rad,  error = {err_sim:.5f} rad")
print(f"predicted error      {e_pred:.5f} rad;  relative difference {abs(err_sim - e_pred) / e_pred:.2%}")
assert abs(err_sim - e_pred) / e_pred < 0.02
assert np.max(np.abs(res["u"])) < p["vmax"]           # the voltage never exceeds its limit

# The same run with the linear model, for comparison of the transient
t_lin = res["t"]
x = np.zeros(3); th_lin = []
dt = 1e-3
Ad = expm(Acl * dt); Bd = np.linalg.solve(Acl, (Ad - np.eye(3))) @ Bcl
for _ in t_lin:
    th_lin.append(x[0])
    x = Ad @ x + Bd.ravel() * thd

fig, ax = plt.subplots(1, 2, figsize=(10.4, 3.7))
ax[0].plot(res["t"], th, "C0", lw=2, label="MuJoCo (nonlinear, with current loop)")
ax[0].plot(t_lin, th_lin, "C1--", lw=1.6, label="linear model")
ax[0].axhline(thd, color="grey", lw=1, ls=":"); ax[0].axhline(thd - e_pred, color="C3", lw=1, ls="--")
ax[0].set(xlabel="time (s)", ylabel=r"joint angle $\theta$ (rad)", title="Set-point 0.3 rad, $K_p=4$ V/rad")
ax[0].legend(fontsize=8)
ax[1].plot(res["t"], res["u"], "C2", lw=1.6)
ax[1].axhline(p["vmax"], color="grey", ls=":"); ax[1].set(xlabel="time (s)", ylabel="voltage (V)", title="Command")
plt.tight_layout(); plt.show()
'''),

md(r"""
The MuJoCo joint settles at the predicted offset to well within the 2 % tolerance used in the assertion. The linear model
lies on top of the simulation, so the nonlinearity of the gravity torque, which the linear model ignores, is negligible at
this amplitude. The offset is not an artefact of the simulator or of the model: it is the balance between the motor torque
$NK_tV/R$ and the gravity torque, and it shrinks only as $K_p$ grows. Section 8 works out how large $K_p$ would have to be,
and why the voltage limit prevents that route. Integral action, which removes the offset entirely, is the subject of
Notebook 9.1.2.

## 8. Worked examples

**Example 8.1.2.1 — second-order response from the poles.** A closed loop has $\omega_n=10$ rad/s and $\zeta=0.5$. Find the
overshoot, peak time, 2 % settling time, and the pole locations.

*Solution.* $\omega_d=10\sqrt{0.75}=8.660$ rad/s, so the poles are $-5\pm j8.660$. The overshoot is
$M_p=\exp(-\pi\cdot0.5/\sqrt{0.75})=0.1630$, or $16.3\,\%$. The peak time is $\pi/\omega_d=0.363$ s. The envelope estimate of the
2 % settling time is $-\ln(0.02\sqrt{0.75})/5=0.811$ s, and the simulated response settles at $0.808$ s.

**Example 8.1.2.2 — design to a specification.** Find $\omega_n$ and $\zeta$ so that the overshoot is at most $5\,\%$ and the 2 % settling
time is at most $0.5$ s.

*Solution.* Overshoot $5\,\%$ requires $\zeta\ge0.6901$. With the simple rule $t_s\approx4/(\zeta\omega_n)$ the condition
$t_s\le0.5$ s gives $\zeta\omega_n\ge8$, so $\omega_n\ge 8/0.6901=11.59$ rad/s. The envelope formula of Section 3 is larger, and
it requires $\zeta\omega_n\ge8.476$ and $\omega_n\ge12.28$ rad/s. Because the envelope formula is an upper bound, designing to it is
safe; the simple rule is a first estimate only. The code below computes the envelope-based boundary with
`second_order_from_specs`.

**Example 8.1.2.3 — gain range with the Routh test.** For $G(s)=K/[(s+1)(s+2)(s+3)]$ in unity feedback, find the range of $K$ for
stability and the frequency of oscillation at the boundary.

*Solution.* The characteristic polynomial is $s^3+6s^2+11s+(6+K)$. The $s^1$ entry is $(60-K)/6$ and the $s^0$ entry is $6+K$, so
the loop is stable for $-6<K<60$. At $K=60$ the auxiliary polynomial $6s^2+66$ gives $\omega=\sqrt{11}=3.317$ rad/s.

**Example 8.1.2.4 — steady-state error of a type-0 loop.** The plant $1/(s^2+10s+20)$ has $K_p=1/20$ before feedback. With
unity feedback and $K_p=300$ the open loop is $300/(s^2+10s+20)$, whose static gain is $K_p^{\rm loop}=15$. Find the step error.

*Solution.* $e_{ss}=1/(1+15)=0.0625$, which is the offset of the response in Section 4, where the final value was $0.9375$.

**Example 8.1.2.5 — the joint's gravity offset with a stronger gain.** How large must $K_p$ be for the offset of the MuJoCo joint to be
$1\,\%$ of a $0.3$ rad set-point, and is that possible with a $24$ V supply?

*Solution.* We need $1/(1+a)\le0.01$, so $a\ge99$ and $K_p\ge 99k_g/(NK_t/R)=124.3$ V/rad. The steady command would be
$124.3\times0.3\,\text{rad}\approx37$ V, which exceeds the $24$ V limit. The gain cannot remove the offset, and the proportional scheme
must be supplemented by integral action.

## 9. Summary, common mistakes and exercises

| Quantity | First-order $K/(\tau s+1)$ | Second-order $\omega_n^2/(s^2+2\zeta\omega_ns+\omega_n^2)$ |
|:--|:--|:--|
| Stability | pole $-1/\tau$ | poles $-\zeta\omega_n\pm j\omega_n\sqrt{1-\zeta^2}$ |
| Overshoot | none | $M_p=\exp(-\pi\zeta/\sqrt{1-\zeta^2})$ |
| Settling (2 %) | $\ln 50\,\tau\approx3.91\tau$ | $-\ln(0.02\sqrt{1-\zeta^2})/(\zeta\omega_n)$ |
| Steady-state error | $1/(1+K)$ for a step | from the system type (Section 6) |

**Common mistakes.**

* Reading the settling time from $\omega_n$ alone; it depends on the product $\zeta\omega_n$.
* Confusing the *order* of a system (its number of poles) with its *type* (the number of integrators in the open loop).
* Applying the Routh test to a polynomial that has not been written with its coefficients in full, or forgetting a missing power of $s$, which already proves instability.
* Concluding stability from the open-loop poles. The closed-loop poles are what matter.
* Ignoring the actuator limit when a steady-state error is "fixed" by raising the gain.

**Exercises.** Answers are given in the blocks below; each has been checked by the code above or in the cell that follows.

**8.1.2.1** A second-order loop has $\omega_n=8$ rad/s and $\zeta=0.6$. Compute $M_p$, $t_p$ and the 2 % settling time.

<details><summary>Answer</summary>

$\omega_d=6.4$ rad/s, $M_p=9.48\,\%$, $t_p=0.491$ s, $t_s=0.861$ s (from $-\ln(0.02\sqrt{0.64})/4.8$).

</details>

**8.1.2.2** A loop must have $M_p\le 20\,\%$ and $t_p=0.5$ s. Find $\omega_n$ and $\zeta$.

<details><summary>Answer</summary>

$\zeta=0.4559$, $\omega_d=2\pi$ rad/s, $\omega_n=\omega_d/\sqrt{1-\zeta^2}=7.060$ rad/s.

</details>

**8.1.2.3** For $G(s)=K/[s(s+1)(s+2)]$ in unity feedback, find the range of $K$ for stability and the oscillation frequency at the boundary.

<details><summary>Answer</summary>

The characteristic polynomial is $s^3+3s^2+2s+K$. Stability requires $0<K<6$. At $K=6$ the oscillation frequency is $\omega=\sqrt2=1.414$ rad/s.

</details>

**8.1.2.4** For $L(s)=10/[s(s+1)(s+5)]$ in unity feedback, find $K_v$ and the ramp error.

<details><summary>Answer</summary>

$K_v=10/5=2$, so the ramp error is $1/K_v=0.5$.

</details>

**8.1.2.5** For the MuJoCo joint with $K_p=4$ V/rad, compute the offset for a set-point of $0.1$ rad. Is the answer different from $0.3$ rad?

<details><summary>Answer</summary>

$e=0.1/4.185=0.0239$ rad. Under the linearised model the offset is proportional to $\theta_d$, so the fraction of the set-point stays $1/(1+a)=0.239$.

</details>

**8.1.2.6** Give the gain $K_p$ for which the joint's gravity offset is $2\,\%$ of the set-point, and say whether the supply allows it for a set-point of $0.1$ rad.

<details><summary>Answer</summary>

$1/(1+a)\le0.02$ gives $a\ge49$ and $K_p\ge 49\,k_g/(NK_t/R)=61.5$ V/rad. For $0.1$ rad the command is $6.2$ V, which is within the $24$ V limit.

</details>
"""),

code(r'''
# ---- Verification of the exercise answers ----------------------------------------------------------
# 8.1.2.1
m1 = lc.second_order_metrics(8, 0.6)
print(f"8.1.2.1: Mp {100*m1['Mp']:.2f} %, tp {m1['tp']:.3f} s, ts {m1['ts']:.3f} s")
assert abs(m1["Mp"] - 0.0948) < 5e-4 and abs(m1["tp"] - 0.4909) < 5e-4
# 8.1.2.2
z2 = lc.zeta_from_overshoot(0.20); wd2 = np.pi / 0.5; wn2 = wd2 / np.sqrt(1 - z2**2)
print(f"8.1.2.2: zeta {z2:.4f}, wn {wn2:.3f} rad/s")
assert abs(z2 - 0.4559) < 5e-4 and abs(wn2 - 7.060) < 1e-3
# 8.1.2.3
print("8.1.2.3: stable at K=5:", lc.routh_stability([1, 3, 2, 5])[0], " K=6 roots:", np.round(np.roots([1, 3, 2, 6]), 3))
assert lc.routh_stability([1, 3, 2, 5])[0] and not lc.routh_stability([1, 3, 2, 6])[0]
assert np.allclose(np.sort(np.abs(np.roots([1, 3, 2, 6]).imag)), [0.0, np.sqrt(2), np.sqrt(2)], atol=1e-8)
# 8.1.2.4
print("8.1.2.4: Kv =", lc.steady_state_error_constants(TF([10.0], [1, 6, 5, 0]))["Kv"], " ramp error =", 1 / 2.0)
# 8.1.2.5
e5 = 0.1 / (1 + a_pred); print(f"8.1.2.5: e = {e5:.5f} rad, fraction {e5/0.1:.4f}")
assert abs(e5 - 0.02391) < 1e-4
# 8.1.2.6
Kp6 = 49 * kg / kmotor; print(f"8.1.2.6: Kp >= {Kp6:.2f} V/rad, command for 0.1 rad = {Kp6*0.1:.2f} V")
assert abs(Kp6 - 61.53) < 0.01 and Kp6 * 0.1 < p["vmax"]
# worked example 8.1.2.2 check
wn_s, zeta_s = lc.second_order_from_specs(0.05, 0.5)
print(f"Example 8.1.2.2: wn {wn_s:.3f}, zeta {zeta_s:.4f} (boundary from the envelope settling formula)")
assert abs(wn_s - 12.275) < 1e-3 and abs(zeta_s - 0.6901) < 1e-4
assert abs(lc.zeta_from_overshoot(0.05) - 0.6901) < 1e-4 and abs(8 / 0.6901 - 11.59) < 0.01
'''),

md(r"""
## Further reading and lectures

* Ogata, *Modern Control Engineering* — transient response, the Routh–Hurwitz criterion and the error constants.
* Nise, *Control Systems Engineering* — the same topics with the second-order formulas derived in full.
* Craig, *Introduction to Robotics*, Ch. 9 — feedback control of a single joint and the second-order model.
* Franklin, Powell & Emami-Naeini, *Feedback Control of Dynamic Systems* — error constants and their use in design.
* Lectures: """ + f"{NANDI2}; {BRUNTON}." + r"""
* MuJoCo documentation, [actuators](https://mujoco.readthedocs.io/en/stable/modeling.html#actuators) (the `dcmotor` model used in Section 7).
"""),

# INTERACTIVE-BLOCK (animation and explorer, added to follow the style guide)

md(r"""
## Animation: the damping ratio sweep

Motion helps here: as $\zeta$ increases from $0.1$ to $1$, the overshoot disappears and the settling changes character. The
animation sweeps $\zeta$ for a fixed natural frequency. Its key frames are shown below; in a live session it plays.
"""),

code(r'''
zeta_frames = np.linspace(0.1, 1.0, 40)
t_anim = np.linspace(0, 12, 600)
fig_z, ax_z = plt.subplots(figsize=(6.4, 3.6))
(line_z,) = ax_z.plot([], [], "C0", lw=2)
ax_z.axhline(1.0, color="grey", lw=1, ls=":")
ax_z.set(xlim=(0, 12), ylim=(-0.2, 1.8), xlabel="time (s)", ylabel="output", title=r"Second-order step response, $\omega_n=1$ rad/s")
label_z = ax_z.text(7.4, 1.5, "", fontsize=11)
def update_zeta(z_):
    line_z.set_data(t_anim, lc.second_order(1.0, z_).step(t_anim))
    label_z.set_text(fr"$\zeta={z_:.2f}$")
    return line_z, label_z
animate(fig_z, update_zeta, zeta_frames, interval=120, gif="assets/8.1.2-zeta-sweep.gif", n_keyframes=4,
        keyframe_titles=[fr"$\zeta={zeta_frames[k]:.2f}$" for k in [0, 13, 26, 39]])
'''),

nav_for("8.1.2"),
]

if __name__ == "__main__":
    build(cells, f"{CH_DIR}/{FN}")
