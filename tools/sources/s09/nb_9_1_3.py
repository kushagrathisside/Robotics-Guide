import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))   # repository root
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from tools.nbbuild import md, code, SETUP, header, nav, build
from tools.sources.common.rmc02_common import *
from scipy.integrate import solve_ivp
from tools.nbbuild import nav_for

FN = "9.1.3-trajectory-following.ipynb"
M5 = "[Maths primer M5 — calculus and differential equations](../../../01-foundations/01-mathematics-for-robotics/primer/M5-calculus-and-differential-equations.md)"

cells = [
header(COURSE, CHAPTER, "9.1.3", "Trajectory Following: Control-Law Partitioning and Feedforward",
       f"{CH_DIR}/{FN}", [
    ("Primary reading", PRIMARY + " — the sections on control-law partitioning and trajectory-following control"),
    ("Parallel reading", PARALLEL),
    ("Lectures", f"{NANDI2} · {BRUNTON}"),
    ("Prerequisites", f"{M5} · Notebook 9.1.2 of this chapter (PD control of a joint)"),
    ("Study time", "about 2 hours"),
], """\
A set-point controller holds a joint still; a trajectory-following controller makes it track a moving reference, and that
is what a robot does when it moves a tool along a path. Feedback alone lags behind a moving reference, and the lag grows
with speed and acceleration. The remedy is to put the model of the joint into the controller as a feedforward torque, and to
keep the feedback as a correction for what the model gets wrong. This partition of the control law into a model-based part
and a servo part is the main idea of this notebook. We derive the tracking error for each part, show what a model error
does, and compare the three cases in a simulation of the joint of Notebook 9.1.1."""),

md(r"""
## Learning objectives

1. Write the control law of a joint as the sum of a model-based (feedforward) torque and a servo (feedback) torque, and explain why the partition is useful.
2. Derive the tracking-error transfer function of a PD servo and show that it lags a sinusoidal reference.
3. Show that exact feedforward makes the tracking error vanish, and that a model error leaves a residual proportional to the error.
4. Compare pure feedback, exact feedforward and feedforward with a model error on a simulated joint.

## Contents

1. [Partitioning the control law](#1.-Partitioning-the-control-law)
2. [Tracking error with feedback alone](#2.-Tracking-error-with-feedback-alone)
3. [Feedforward and its model error](#3.-Feedforward-and-its-model-error)
4. [A simulated comparison](#4.-A-simulated-comparison)
5. [Worked examples, summary and exercises](#5.-Worked-examples,-summary-and-exercises)
"""),

code(SETUP + r'''
from rgkit import linear_control as lc, joint_sim as js
from rgkit.linear_control import TF
from scipy.integrate import solve_ivp
p = js.dc_joint_params()
J_, b_, kg_ = p["J"], p["b"], p["mgd"]
Kp_, Kd_ = 5.0, 2 * np.sqrt((kg_ + 5.0) * J_) - b_         # the critical PD gains of Notebook 9.1.2
'''),

md(r"""
## 1. Partitioning the control law

Let the desired trajectory be $\theta_d(t)$, with velocity $\dot\theta_d$ and acceleration $\ddot\theta_d$. The model of the joint
(Notebook 9.1.1) is $J\ddot\theta+b\dot\theta+k_g\theta=\tau$. Write the torque as the sum of two parts:

$$
\tau=\underbrace{\hat J\ddot\theta_d+\hat b\dot\theta_d+\hat k_g\theta_d}_{\tau_{\rm model}\ \text{(feedforward)}}
\;+\;\underbrace{K_p(\theta_d-\theta)+K_d(\dot\theta_d-\dot\theta)}_{\tau_{\rm servo}\ \text{(feedback)}} .
$$

The hats denote the model used by the controller. The model part produces the torque the nominal joint needs to follow the trajectory;
the servo part corrects whatever is left over. This is the **partition** of the control law: the feedforward is computed from the
desired motion alone, and the feedback is computed from the error. If the model is exact, the feedforward does all the work and the
servo only has to reject disturbances.
"""),

md(r"""
## 2. Tracking error with feedback alone

With $\tau=\tau_{\rm servo}$ only, substitute into the joint equation and write $e=\theta_d-\theta$. The error obeys

$$
J\ddot e+(b+K_d)\dot e+(k_g+K_p)e=\,(J\ddot\theta_d+b\dot\theta_d+k_g\theta_d)\qquad\text{(feedback only, so the right side is the model force)}.
$$

For a sinusoidal reference of frequency $\omega$ the steady amplitude of the error is $|E/\Theta_d|\,\theta_{\rm amp}$, where

$$
\frac{E(s)}{\Theta_d(s)}=\frac{Js^2+bs+k_g}{Js^2+(b+K_d)s+(k_g+K_p)} .
$$

At low frequency the numerator is about $k_g$ and the denominator about $k_g+K_p$, so the error is roughly $k_g/(k_g+K_p)$ times the reference:
the same offset as in Notebook 9.1.2. At higher frequency the inertia term grows and the error grows with it. Feedback alone therefore lags a
moving reference, and the lag increases with speed.
"""),

md(r"""
## 3. Feedforward and its model error

Now include the feedforward. The closed loop becomes

$$
(J\ddot\theta+b\dot\theta+k_g\theta)=\tau_{\rm servo}+(\hat J\ddot\theta_d+\hat b\dot\theta_d+\hat k_g\theta_d) .
$$

Subtracting the model from the joint, the error transfer function is

$$
\frac{E(s)}{\Theta_d(s)}=\frac{(J-\hat J)s^2+(b-\hat b)s+(k_g-\hat k_g)}{Js^2+(b+K_d)s+(k_g+K_p)} .
$$

With an exact model the numerator is zero and the error is zero for every trajectory, not only for sinusoids. With a model error the numerator
is proportional to the error in the model, so the residual error is small when the model is nearly right, and it is multiplied by the
acceleration when the inertia is wrong. The feedback then works on a much smaller error, and the closed loop is still stable because the
feedforward does not change the denominator.
"""),

code(r'''
w_ref = 1.5                                            # rad/s, the reference frequency
s_ = 1j * w_ref
den_ = J_ * s_**2 + (b_ + Kd_) * s_ + (kg_ + Kp_)
E_pd = (J_ * s_**2 + b_ * s_ + kg_) / den_               # feedback only
E_ff_mis = ((J_ - 0.8 * J_) * s_**2) / den_               # feedforward with the inertia 20 % too low
E_ff_ex = 0.0                                           # exact feedforward
amp = 0.3
print(f"reference amplitude {amp} rad at {w_ref} rad/s")
print(f"  feedback only:            error amplitude {amp * abs(E_pd):.4f} rad  ({100 * abs(E_pd):.1f} % of the reference)")
print(f"  exact feedforward:        error amplitude {amp * abs(E_ff_ex):.4f} rad")
print(f"  feedforward, J 20 % low:  error amplitude {amp * abs(E_ff_mis):.4f} rad  ({100 * abs(E_ff_mis):.2f} %)")
assert abs(E_pd) > 10 * abs(E_ff_mis) and abs(E_ff_mis) < 0.01
'''),

md(r"""
## 4. A simulated comparison

The three controllers are simulated on the joint of Notebook 9.1.1 for a sinusoidal reference $\theta_d(t)=0.3\sin(1.5t)$. The joint equation is
integrated directly, with the model torque computed from the exact derivatives of the reference, so that the comparison isolates the
partition. The feedback gains are those of the critical PD design of Notebook 9.1.2, and the feedforward model is taken once exact and once
with the inertia 20 % too low.
"""),

code(r'''
def run_case(Jhat):
    """Simulate the joint with feedforward model inertia Jhat (Jhat = J is exact)."""
    thd  = lambda t: 0.3 * np.sin(1.5 * t)
    dthd = lambda t: 0.3 * 1.5 * np.cos(1.5 * t)
    ddthd = lambda t: -0.3 * 1.5**2 * np.sin(1.5 * t)
    def rhs(t, x):
        th, dth = x
        tau_ff = Jhat * ddthd(t) + b_ * dthd(t) + kg_ * thd(t)
        tau_fb = Kp_ * (thd(t) - th) + Kd_ * (dthd(t) - dth)
        ddth = (tau_ff + tau_fb - b_ * dth - kg_ * th) / J_
        return [dth, ddth]
    tt = np.linspace(0, 12, 12001)
    sol = solve_ivp(rhs, [0, 12], [thd(0.0), dthd(0.0)], t_eval=tt, rtol=1e-9, atol=1e-11)
    return tt, sol.y[0], thd(tt)

def run_pd_only():
    thd  = lambda t: 0.3 * np.sin(1.5 * t)
    dthd = lambda t: 0.3 * 1.5 * np.cos(1.5 * t)
    def rhs(t, x):
        th, dth = x
        tau_fb = Kp_ * (thd(t) - th) + Kd_ * (dthd(t) - dth)
        return [dth, (tau_fb - b_ * dth - kg_ * th) / J_]
    tt = np.linspace(0, 12, 12001)
    sol = solve_ivp(rhs, [0, 12], [thd(0.0), dthd(0.0)], t_eval=tt, rtol=1e-9, atol=1e-11)
    return tt, sol.y[0], thd(tt)

t_a, th_pd, ref = run_pd_only()
t_b, th_ex, _ = run_case(J_)
t_c, th_mis, _ = run_case(0.8 * J_)
steady = slice(int(8 / 0.001), None)                    # the last 4 s, after the start-up transient
err = {"feedback only": np.max(np.abs(ref[steady] - th_pd[steady])),
       "exact feedforward": np.max(np.abs(ref[steady] - th_ex[steady])),
       "feedforward, J 20 % low": np.max(np.abs(ref[steady] - th_mis[steady]))}
for k, v in err.items():
    print(f"{k:26s} largest tracking error after start-up: {v:.5f} rad")
assert err["exact feedforward"] < 1e-4 and err["feedback only"] > 0.03

fig, ax = plt.subplots(1, 2, figsize=(10.6, 3.8))
ax[0].plot(t_a, ref, "k:", lw=1.2, label="reference")
ax[0].plot(t_a, th_pd, "C3", lw=1.6, label="feedback only")
ax[0].plot(t_b, th_mis, "C1", lw=1.4, label="feedforward, J 20 % low")
ax[0].plot(t_b, th_ex, "C0", lw=1.4, label="exact feedforward")
ax[0].set_xlim(0, 8); ax[0].set(xlabel="time (s)", ylabel=r"$\theta$ (rad)", title="Tracking a sinusoid"); ax[0].legend(fontsize=8)
ax[1].plot(t_a[steady], ref[steady] - th_pd[steady], "C3", lw=1.2, label="feedback only")
ax[1].plot(t_b[steady], ref[steady] - th_mis[steady], "C1", lw=1.2, label="feedforward, J 20 % low")
ax[1].plot(t_b[steady], ref[steady] - th_ex[steady], "C0", lw=1.2, label="exact feedforward")
ax[1].set(xlabel="time (s)", ylabel="tracking error (rad)", title="Error after start-up"); ax[1].legend(fontsize=8)
plt.tight_layout(); plt.show()
'''),

md(r"""
With feedback alone the joint lags the reference by an error of about $0.057$ rad, which is $19\,\%$ of the reference amplitude: this is
the lag that Section 2 predicted. Exact feedforward removes the error, and feedforward with the inertia 20 % too low reduces it to about
$0.0023$ rad. The feedforward therefore carries most of the work, and the feedback corrects only the modelling error. The result is the
standard argument for model-based control of a manipulator, and the next chapters use it to move from a single joint to the whole arm.

## 5. Worked examples, summary and exercises

**Example 9.1.3.1 — feedback lag at one frequency.** For the joint and PD gains above, find the error amplitude at $\omega=3$ rad/s for a reference
of amplitude $0.3$ rad.

*Solution.* $|E/\Theta_d|=|Js^2+bs+k_g|/|Js^2+(b+K_d)s+(k_g+K_p)|$ at $s=3j$. The numerator is $|-1.060+0.060j+1.570|=|0.510+0.060j|=0.514$, and the denominator is
$|-1.060+5.275j+6.570|=|5.510+5.275j|=7.626$. The ratio is $0.0674$, so the error amplitude is $0.0202$ rad.

**Example 9.1.3.2 — feedforward with a 10 % inertia error.** Find the residual error amplitude at $\omega=1.5$ rad/s when the inertia in the
feedforward is $10\,\%$ too high.

*Solution.* The numerator is $(J-\hat J)s^2=-0.1J\cdot(1.5j)^2=0.1J\cdot2.25=0.0265$, and the denominator modulus is $6.833$, so the ratio is $0.0039$.
The residual error amplitude is $0.3\times0.0039=0.0012$ rad.

**Summary.**

| Control law | Error transfer function | Effect of a trajectory |
|:--|:--|:--|
| feedback only | $(Js^2+bs+k_g)/(Js^2+(b+K_d)s+k_g+K_p)$ | lag that grows with frequency |
| exact feedforward + PD | zero | zero for every trajectory |
| feedforward with model error $\Delta$ | $\Delta$-numerator$/$denominator | residual proportional to the model error |

**Common mistakes.**

* Reading the feedforward as a replacement for feedback. The feedback is still needed for disturbances and for model errors.
* Forgetting that the feedforward needs the desired acceleration, which must be differentiated from the reference.
* Judging the tracking by the set-point response. A trajectory exposes the lag that a set-point test hides.

**Exercises.** Answers are in the blocks below.

**9.1.3.1** A joint with $J=0.1$ kg m², $b=0.05$, $k_g=2$ N m/rad is driven by PD gains $K_p=10$ and $K_d=0.5$ N m s/rad. Find the
error transfer function at $\omega=1$ rad/s, and its modulus.

<details><summary>Answer</summary>

Numerator $0.1(-1)+0.05j+2=1.9+0.05j$, modulus $1.9$. Denominator $-0.1+0.55j+12=11.9+0.55j$, modulus $11.91$. Ratio $0.160$.

</details>

**9.1.3.2** For the same joint, what fraction of the inertia can the feedforward get wrong (as a fraction of $J$) if the residual error must stay below $1\,\%$ of a
reference of amplitude $0.3$ rad at $\omega=1$ rad/s?

<details><summary>Answer</summary>

The residual is $0.3\,|\Delta J|\,\omega^2/|\text{denominator}|$ with $|\text{denominator}|=11.91$. Requiring $0.3|\Delta J|/11.91\le0.003$ gives
$|\Delta J|\le0.119$ kg m², which is $119\,\%$ of $J$ at this frequency. Because the residual is small at low frequency, the feedforward tolerates large errors there.

</details>

**9.1.3.3** Explain why the feedforward does not change the stability of the closed loop.

<details><summary>Answer</summary>

The feedforward enters the plant equation as a known input that depends only on the reference, so the characteristic equation is that of the feedback loop alone.

</details>
"""),

code(r'''
# ---- Verification of the worked examples and exercises ------------------------------------------
Jex = 0.1; bex = 0.05; kgex = 2.0; Kpex = 10.0; Kdex = 0.5
s1 = 3j
e231 = abs(J_ * s1**2 + b_ * s1 + kg_) / abs(J_ * s1**2 + (b_ + Kd_) * s1 + kg_ + Kp_)
print(f"Example 9.1.3.1 (reference joint, omega = 3 rad/s): |E/Theta_d| = {e231:.4f},  amplitude {0.3 * e231:.4f} rad")
assert abs(0.3 * e231 - 0.0202) < 1e-4
e232 = 0.1 * J_ * 1.5**2 / abs(J_ * (1.5j)**2 + (b_ + Kd_) * 1.5j + kg_ + Kp_)
print(f"Example 9.1.3.2: residual amplitude {0.3 * e232:.5f} rad"); assert abs(0.3 * e232 - 0.0012) < 1e-4
e231b = abs(Jex * 1j**2 + bex * 1j + kgex) / abs(Jex * 1j**2 + (bex + Kdex) * 1j + kgex + Kpex)
print(f"9.1.3.1: ratio at 1 rad/s = {e231b:.4f}"); assert abs(e231b - 0.160) < 1e-3
'''),

md(r"""
## Further reading and lectures

* Craig, *Introduction to Robotics*, Ch. 9 — control-law partitioning and trajectory-following control of a joint.
* Craig, *Introduction to Robotics*, Ch. 10 — the computed-torque (model-based) control of the whole manipulator, which the next chapter introduces.
* Spong, Hutchinson & Vidyasagar, Ch. 8 — independent-joint control with feedforward.
* Lectures: """ + f"{NANDI2}; {BRUNTON}." + r"""
"""),

nav_for("9.1.3"),
]

if __name__ == "__main__":
    build(cells, f"{CH_DIR}/{FN}")
