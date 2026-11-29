import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))   # repository root
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from tools.nbbuild import md, code, SETUP, header, nav, build
from tools.sources.common.rmc02_common import *
from tools.nbbuild import nav_for

FN = "9.1.4-digital-implementation-and-industrial-architecture.ipynb"
M5 = "[Maths primer M5 — calculus and differential equations](../../../01-foundations/01-mathematics-for-robotics/primer/M5-calculus-and-differential-equations.md)"
M6 = "[Maths primer M6 — Laplace transforms and linear systems](../../../01-foundations/01-mathematics-for-robotics/primer/M6-laplace-and-linear-systems.md)"

cells = [
header(COURSE, CHAPTER, "9.1.4", "Digital Implementation and the Industrial Controller Architecture",
       f"{CH_DIR}/{FN}", [
    ("Primary reading", PRIMARY + " — the sections on continuous versus discrete-time control and on the architecture of an industrial controller"),
    ("Parallel reading", PARALLEL),
    ("Lectures", f"{NANDI2} · {BRUNTON}"),
    ("Prerequisites", f"{M5} · {M6} · Notebooks 9.1.1–9.1.3 of this chapter"),
    ("Study time", "about 2 hours"),
], """\
The joint controllers of this chapter are designed in continuous time, but they run on a computer that samples the encoder and
updates the torque at fixed intervals. This notebook explains what sampling does to a loop: how a zero-order hold adds a delay of
about half a sample, how the sample time limits the gain, and how an exact discrete check compares with the usual rule of thumb.
It then describes how an industrial servo nests a current loop, a velocity loop and a position loop, and why the inner loops
must be faster than the outer one."""),

md(r"""
## Learning objectives

1. Explain how a zero-order hold and the sample time add phase lag to a continuous loop, and estimate the lag at a given frequency.
2. Test the stability of a sampled loop exactly, through the spectral radius of its discrete closed-loop matrix.
3. Compare the half-sample delay rule of thumb with the exact threshold, and say when the rule is optimistic.
4. Describe the nested loops of an industrial joint controller, and explain why the inner loops are faster.

## Contents

1. [Sampling and the zero-order hold](#1.-Sampling-and-the-zero-order-hold)
2. [The sample time limit of a stiff PD loop](#2.-The-sample-time-limit-of-a-stiff-PD-loop)
3. [The industrial controller architecture](#3.-The-industrial-controller-architecture)
4. [Worked examples, summary and exercises](#4.-Worked-examples,-summary-and-exercises)
"""),

code(SETUP + r'''
from scipy.signal import cont2discrete
from rgkit import linear_control as lc, control_plots as cp, joint_sim as js
from rgkit.linear_control import TF
p = js.dc_joint_params()
J_, b_, kg_ = p["J"], p["b"], p["mgd"]
A_c = np.array([[0.0, 1.0], [-kg_ / J_, -b_ / J_]])        # joint states [theta, theta-dot]
B_c = np.array([[0.0], [1.0 / J_]])
C_c = np.array([[1.0, 0.0]])
'''),

md(r"""
## 1. Sampling and the zero-order hold

A digital controller reads the angle at the instants $kT$, where $T$ is the sample time, and holds its torque constant until the next
instant. This is a **zero-order hold** (ZOH). The held torque acts, on average, as if it arrived half a sample late, so the sampled loop
carries an extra phase lag of

$$
\phi_{\rm ZOH}(\omega)=\frac{\omega T}{2}\qquad(\text{radians}).
$$

The phase of the hold itself is exactly this linear lag; its magnitude falls as well, by the factor $\sin(\omega T/2)/(\omega T/2)$.

At the gain-crossover frequency $\omega_{gc}$ of a loop, this lag reduces the phase margin by about $\omega_{gc}T/2$. The rule of thumb that
follows is that the sample time is acceptable while $T/2$ is less than the **delay margin** $\mathrm{DM}=\mathrm{PM}/\omega_{gc}$, which is the
largest pure delay the continuous loop tolerates. The rule is quick to apply, but it uses only the phase of the hold. The next section tests it exactly.
"""),

md(r"""
## 2. The sample time limit of a stiff PD loop

The critically damped PD loop of Notebook 9.1.2 has a phase margin of about $80^\circ$, so sampling does not matter for it at any realistic sample time.
To see the limit we use a stiffer loop, with $K_p=50$ N m/rad and the critical derivative gain $K_d=2\sqrt{(k_g+K_p)J}-b$. Its gain crossover is
near $43$ rad/s and its delay margin is about $0.031$ s, so the rule of thumb allows sample times up to about $62$ ms.

The exact test samples the joint model with a zero-order hold, forms the discrete closed-loop matrix $A_d-B_dK$ for the state feedback
$u=-K x$ with $K=[K_p,\ K_d]$, and computes its spectral radius. The loop is stable when the spectral radius is below $1$. The cell below
does this for a range of sample times, and compares the result with the rule of thumb.
"""),

code(r'''
Kp_s = 50.0
Kd_s = 2 * np.sqrt((kg_ + Kp_s) * J_) - b_
K_s = np.array([[Kp_s, Kd_s]])
L_s = TF([Kd_s, Kp_s], [1.0]) * TF([1.0], [J_, b_, kg_])
m_s = lc.margins(L_s)
dm_s = np.radians(float(m_s["pm"])) / float(m_s["wgc"])
print(f"continuous loop: PM = {float(m_s['pm']):.2f} deg at omega_gc = {float(m_s['wgc']):.2f} rad/s,  delay margin = {dm_s:.4f} s")
print(f"rule of thumb: sample time up to 2 DM = {2 * dm_s:.4f} s")
Ts_list = [0.001, 0.010, 0.020, 0.030, 0.040, 0.050, 0.060]
rhos = []
for Ts in Ts_list:
    Ad, Bd, _, _, _ = cont2discrete((A_c, B_c, C_c, np.zeros((1, 1))), Ts, method="zoh")
    rho = float(np.max(np.abs(np.linalg.eigvals(Ad - Bd @ K_s))))
    rhos.append(rho)
    print(f"T = {Ts*1e3:5.1f} ms:  spectral radius {rho:.4f}  -> {'stable' if rho < 1 else 'unstable'}")
Ts_exact = max(t for t, r in zip(Ts_list, rhos) if r < 1)
print(f"largest tested sample time that is stable: {Ts_exact*1e3:.0f} ms;  the rule of thumb allows {2 * dm_s*1e3:.0f} ms")
assert rhos[0] < 1 and rhos[-1] > 1 and 2 * dm_s > Ts_exact

fig, ax = plt.subplots(1, 2, figsize=(10.4, 3.7))
Tgrid = np.linspace(0.001, 0.06, 120)
rho_grid = []
for Ts in Tgrid:
    Ad, Bd, _, _, _ = cont2discrete((A_c, B_c, C_c, np.zeros((1, 1))), Ts, method="zoh")
    rho_grid.append(float(np.max(np.abs(np.linalg.eigvals(Ad - Bd @ K_s)))))
ax[0].plot(Tgrid * 1e3, rho_grid, "C0", lw=2)
ax[0].axhline(1.0, color="C3", ls="--", lw=1); ax[0].axvline(2 * dm_s * 1e3, color="grey", ls=":", lw=1)
ax[0].text(2 * dm_s * 1e3 + 0.8, 0.5, "rule of thumb", fontsize=8, color="grey")
ax[0].set(xlabel="sample time (ms)", ylabel="spectral radius", title="Exact discrete stability")
w_c = np.logspace(0, 3, 400)
Lf = np.abs(L_s(1j * w_c)); ph = np.degrees(np.angle(L_s(1j * w_c)))
ax[1].semilogx(w_c, ph, "C1", lw=2, label="continuous loop phase")
ax[1].semilogx(w_c, ph - np.degrees(w_c * 0.02 / 2), "C3", lw=1.4, ls="--", label="with ZOH lag, T = 20 ms")
ax[1].axhline(-180, color="grey", lw=0.8); ax[1].set(xlabel=r"$\omega$ (rad/s)", ylabel="phase (deg)", title="Phase lag of the hold")
ax[1].legend(fontsize=8)
plt.tight_layout(); plt.show()
'''),

md(r"""
The exact test gives a stable loop up to $40$ ms and an unstable one at $50$ ms, so the exact limit lies between these values. The rule of thumb
allows $62$ ms, so it is optimistic at this gain. The reason is that the rule keeps only the phase of the hold. At the crossover frequency of
$43$ rad/s a $50$ ms sample time is a sizeable fraction of a period: the magnitude attenuation of the hold and the sampling of the controller both
lower the margin further, and the simple delay estimate misses them. The conclusion for design is
practical: use the rule of thumb to choose a first sample time, and confirm it with the exact discrete check.

## 3. The industrial controller architecture

A commercial servo does not close one loop around the whole joint. It nests three loops, each with its own sample rate, as the figure shows.

* The **current loop** is the innermost. It measures the motor current and regulates the armature voltage so that the torque follows its command. It is
  the fastest loop, because the electrical dynamics are the fastest in the joint.
* The **velocity loop** sits around the current loop. It regulates the joint speed by setting the torque command of the current loop.
* The **position loop** is the outermost. It compares the measured angle with the set-point and gives a speed command to the velocity loop.

Each loop sees the inner loops as a fast, nearly ideal element. The design rule is therefore to make the inner loops faster: an outer loop that is faster
than the loops beneath it cannot be tuned independently of them. The rule of thumb is that each inner loop should be several times faster than the one
around it, but the exact ratio is a design choice, and this notebook does not fix it. The sample rates follow the same order: the current loop is
sampled most often.
"""),

code(r'''
fig, ax = plt.subplots(figsize=(10.4, 2.6))
cp.draw_chain(ax, ["position loop\n(set-point to speed command)", "velocity loop\n(speed to torque command)",
                   "current loop\n(torque to voltage)", "motor and link\n(joint)"],
              signals=["angle", "speed", "current", ""], w=2.0, gap=0.7, h=0.9, fontsize=10)
ax.set_title("Nested loops of an industrial joint servo (innermost on the right)", fontsize=11)
plt.tight_layout(); plt.show()
'''),

md(r"""
The figure shows the chain, from the outer position loop on the left to the motor and link on the right. The sensors feed back at each level:
the encoder gives the angle to the outer loop, and the current sensor gives the current to the innermost loop. The architecture keeps each
loop simple, makes the design sequential (inner loop first), and lets the controller reject disturbances close to where they enter. The
notebook stops at this level of description, as the course does; the details of commercial drives are outside the scope.

## 4. Worked examples, summary and exercises

**Example 9.1.4.1 — phase lag of the hold.** At the crossover frequency $\omega_{gc}=43.2$ rad/s, what phase lag does a zero-order hold with $T=10$ ms add?

*Solution.* $\omega_{gc}T/2=43.2\times0.01/2=0.216$ rad $=12.4^\circ$.

**Example 9.1.4.2 — the rule of thumb.** For a loop with $\mathrm{PM}=60^\circ$ and $\omega_{gc}=20$ rad/s, what sample time does the rule allow?

*Solution.* $\mathrm{DM}=(\pi/3)/20=0.0524$ s, so $T\le2\,\mathrm{DM}=0.105$ s.

**Summary.**

| Item | Value or rule |
|:--|:--|
| ZOH phase lag at $\omega$ | about $\omega T/2$ rad |
| Rule of thumb | $T/2<\mathrm{DM}=\mathrm{PM}/\omega_{gc}$ |
| Exact test | spectral radius of $A_d-B_dK$ below $1$ |
| Architecture | current loop inside velocity loop inside position loop |

**Common mistakes.**

* Trusting the half-sample rule when the sample time is a large fraction of the crossover period. Use the exact discrete test.
* Designing the outer loop before the inner loops are fixed.
* Confusing the sample time with the loop bandwidth: the sample time limits the highest frequency the loop can handle, but the bandwidth is set by the gains.

**Exercises.** Answers are in the blocks below.

**9.1.4.1** A loop has $\omega_{gc}=50$ rad/s. Find the sample time for which the ZOH lag equals $10^\circ$.

<details><summary>Answer</summary>

$\omega T/2=10^\circ=0.1745$ rad gives $T=2\times0.1745/50=6.98$ ms.

</details>

**9.1.4.2** Why is the rule of thumb optimistic for a sample time that is a large fraction of the crossover period?

<details><summary>Answer</summary>

The rule keeps only the phase of the hold. The magnitude attenuation of the hold, and the sampling of the controller, lower the margin further when $\omega T$ is not small.

</details>

**9.1.4.3** In a cascade of current, velocity and position loops, which loop should be designed first, and why?

<details><summary>Answer</summary>

The innermost (current) loop, because each outer loop treats the loops inside it as its plant.

</details>

**9.1.4.4** For the stiff PD loop with $K_p=50$, the rule of thumb allows $62$ ms and the exact test allows $40$ ms. Which value would you use for a first design, and why?

<details><summary>Answer</summary>

The exact test, or a value well below the rule of thumb. The rule overestimates the limit here, so the rule should be used only for a first guess, and then confirmed exactly.

</details>
"""),

code(r'''
# ---- Verification of the worked examples and exercises ------------------------------------------
lag241 = 43.2 * 0.01 / 2; print(f"Example 9.1.4.1: lag = {lag241:.3f} rad = {np.degrees(lag241):.2f} deg"); assert abs(np.degrees(lag241) - 12.4) < 0.05
dm242 = np.radians(60.0) / 20.0; print(f"Example 9.1.4.2: DM = {dm242:.4f} s, T <= {2 * dm242:.3f} s"); assert abs(2 * dm242 - 0.1047) < 1e-3
T241 = 2 * np.radians(10.0) / 50.0; print(f"9.1.4.1: T = {T241*1e3:.2f} ms"); assert abs(T241 * 1e3 - 6.98) < 0.01
'''),

md(r"""
## Further reading and lectures

* Craig, *Introduction to Robotics*, Ch. 9 — continuous versus discrete-time control and the industrial controller architecture.
* Franklin, Powell & Emami-Naeini, *Digital Control of Dynamic Systems* — the zero-order hold, sampled loops and the spectral-radius test.
* Lectures: """ + f"{NANDI2}; {BRUNTON}." + r"""
"""),

nav_for("9.1.4"),
]

if __name__ == "__main__":
    build(cells, f"{CH_DIR}/{FN}")
