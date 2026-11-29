import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))
from tools.sources.common.rmc01_common import *
from tools.nbbuild import nav_for

K = 3
FN = "8.1.3-root-locus.ipynb"
M4 = "[Maths primer M4 — trigonometry and atan2](../../../01-foundations/01-mathematics-for-robotics/primer/M4-trigonometry-and-atan2.md)"
cells = [
header(COURSE, CHAPTER, "8.1.3", "The Root-Locus Method, Frequency Response and Stability Margins",
       f"{CH_DIR}/{FN}", [
    ("Primary reading", "Ogata, *Modern Control Engineering* — the chapters on root-locus design, frequency-response methods (Bode and Nyquist) and stability margins · Craig, *Introduction to Robotics*, Ch. 9 (linear control of manipulators)"),
    ("Parallel reading", "Franklin, Powell & Emami-Naeini, *Feedback Control of Dynamic Systems* (root locus and frequency response) · Spong, Hutchinson & Vidyasagar, Ch. 8 (independent-joint control)"),
    ("Lectures", f"{NANDI2} · {BRUNTON} · {TECHTALKS}"),
    ("Prerequisites", f"{M4} · {M5} · Notebooks 8.1.1 and 8.1.2 of this chapter"),
    ("Study time", "about 3 hours"),
], """\
When a joint is controlled by a proportional gain, the closed-loop poles move as that gain changes. The root locus
draws their paths, so one picture shows what every gain does to stability and to the damping of the transient. The
frequency response answers the same questions from the other side: how the loop amplifies and delays sinusoids, and
from those how close the loop is to instability. Both views lead to the stability margins, and both lead to
compensators that reshape the loop. This notebook develops the construction rules, uses them for a design, reads the
margins from Bode and Nyquist plots, designs a lead compensator, and checks the frequency response of a motor-driven
joint in MuJoCo against the linear model."""),

md(r"""
## Learning objectives

1. Construct the root locus of a unity-feedback loop from its open-loop poles and zeros: branch count, symmetry, real-axis segments, asymptotes, breakaway points and imaginary-axis crossings.
2. Choose a gain from the root locus that meets a damping-ratio specification, and check the step response.
3. Compute the frequency response of a transfer function and draw its Bode magnitude and phase plots.
4. Read the gain margin and phase margin from a Bode plot, and relate them to stability and to damping.
5. Apply the Nyquist stability criterion $Z=N+P$ to decide stability from an open-loop plot.
6. Design a lead compensator to meet a phase-margin target, and confirm the design with the margins and the closed-loop poles.
7. Measure the frequency response of a simulated motor-driven joint and compare it with the linear model.

## Contents

1. [The root locus: poles as the gain changes](#1.-The-root-locus:-poles-as-the-gain-changes)
2. [Construction rules](#2.-Construction-rules)
3. [Designing with the root locus](#3.-Designing-with-the-root-locus)
4. [Frequency response and Bode plots](#4.-Frequency-response-and-Bode-plots)
5. [Gain and phase margins](#5.-Gain-and-phase-margins)
6. [The Nyquist stability criterion](#6.-The-Nyquist-stability-criterion)
7. [Lead compensation](#7.-Lead-compensation)
8. [A real joint: frequency response in MuJoCo](#8.-A-real-joint:-frequency-response-in-MuJoCo)
9. [Worked examples](#9.-Worked-examples)
10. [Summary, common mistakes and exercises](#10.-Summary,-common-mistakes-and-exercises)
"""),

code(SETUP + r'''
from rgkit import linear_control as lc, control_plots as cp, joint_sim as js
from rgkit.linear_control import TF
import mujoco
'''),

md(r"""
## 1. The root locus: poles as the gain changes

Consider the unity-feedback loop with forward path $KG(s)$. Its closed-loop poles are the roots of

$$
1+KG(s)=0 .
$$

As $K$ runs from $0$ to $\infty$ these roots trace curves in the $s$-plane. The curves are the **root locus**. The
starting points are the open-loop poles (at $K=0$) and the endpoints are the open-loop zeros and infinity (at $K\to\infty$).
Reading the locus gives, at a glance, the gain range for stability, the damping that each gain produces, and the gain at
which a branch crosses into the right half-plane.

The example throughout this notebook is $G(s)=10/[s(s+1)(s+5)]$ with the gain $K$ in front. It has an integrator, so the
loop is type 1. Its characteristic equation is $s^3+6s^2+5s+10K=0$.
"""),

code(r'''
G = TF([10.0], [1.0, 6.0, 5.0, 0.0])
print("open-loop poles:", np.round(G.poles(), 4), "   zeros:", G.zeros(), "   DC gain (with the integrator):", G.dcgain())
gains = np.linspace(0.005, 4.0, 1500)
roots = lc.root_locus(G, gains)                      # shape (len(gains), 3)
fig, ax = plt.subplots(figsize=(6.6, 4.6))
cp.root_locus_plot(ax, G, gains, mark_gains=(0.3589, 1.0, 3.0), xlim=(-7.5, 1.5), ylim=(-4.2, 4.2))
ax.set_title("Root locus of $10/[s(s+1)(s+5)]$")
plt.tight_layout(); plt.show()
# the locus must satisfy the characteristic equation at every point
for K_ in [0.3589, 1.0, 3.0]:
    r_ = np.roots([1.0, 6.0, 5.0, 10.0 * K_])
    assert np.allclose(np.sort_complex(lc.root_locus(G, [K_])[0]), np.sort_complex(r_), atol=1e-6)
'''),

md(r"""
## 2. Construction rules

The construction rests on the **angle condition** $\angle G(s)=(2k+1)\,180^\circ$ and the **magnitude condition**
$K=1/|G(s)|$. From them follow the rules below, for a loop with $n$ open-loop poles and $m$ finite zeros.

1. **Branches.** There are $n$ branches, one for each closed-loop pole. Each starts at an open-loop pole and ends at a zero, or at infinity along an asymptote.
2. **Symmetry.** The locus is symmetric about the real axis, because complex poles come in conjugate pairs.
3. **Real-axis segments.** A point on the real axis belongs to the locus if the number of real open-loop poles and zeros to its right is odd.
4. **Asymptotes.** For large $K$ the $n-m$ branches that go to infinity leave at angles $(2k+1)180^\circ/(n-m)$ and their centroid is $\sigma_a=(\sum p_j-\sum z_i)/(n-m)$.
5. **Breakaway points.** Where two branches meet on the real axis and separate, $dK/ds=0$ with $K=-1/G(s)$.
6. **Imaginary-axis crossings.** These give the gain at marginal stability and the oscillation frequency. They can be found with the Routh test.
7. **Departure angles.** A branch leaving a complex pole leaves at the angle that completes the angle condition.

For $G=10/[s(s+1)(s+5)]$ we have $n=3$, $m=0$, so there are three asymptotes. The code below applies the rules and
compares each result with the numerical locus.
"""),

code(r'''
sig_a, angles = lc.rl_asymptotes(G)
print(f"asymptotes: centroid sigma_a = {sig_a:.3f}, angles = {angles} deg")
print("real-axis segments of the locus:", lc.rl_real_axis_segments(G))
bp = lc.rl_breakaway_points(G)
print("breakaway point(s) (s, K):", [(round(s_, 4), round(K_, 4)) for s_, K_ in bp])
cross = lc.rl_imaginary_crossings(G)
print("imaginary-axis crossing (K, omega):", [(round(K_, 4), round(w_, 4)) for K_, w_ in cross])
assert np.isclose(sig_a, -2.0) and np.allclose(angles, [60, 180, 300])
assert abs(bp[0][0] - (-0.4725)) < 1e-3
assert abs(cross[0][0] - 3.0) < 1e-6 and abs(cross[0][1] - np.sqrt(5)) < 1e-6
# the crossing is exactly where the Routh test loses stability
assert lc.routh_stability([1, 6, 5, 30])[0] is False and lc.routh_stability([1, 6, 5, 29.9])[0] is True
'''),

md(r"""
The breakaway point is at $s=-0.4725$, between the origin and $-1$. The branches from $0$ and $-1$ meet there, and one
leaves the real axis into a complex pair. The breakaway condition is $dK/ds=0$ with $K=-s(s+1)(s+5)/10$, which gives
$3s^2+12s+5=0$, that is $s=(-12\pm\sqrt{84})/6$. The root $-0.4725$ lies on a real-axis segment of the locus. The other root,
$-3.53$, lies between $-1$ and $-5$, where the locus has no real-axis segment, so it is not a breakaway point.

The branch crosses the imaginary axis at $K=3$ and $\omega=\sqrt5=2.236$ rad/s. The Routh test gives the same boundary: the
characteristic polynomial $s^3+6s^2+5s+10K$ is stable exactly for $10K<30$.

## 3. Designing with the root locus

A design specification is often a damping ratio, because it fixes the overshoot. A damping ratio $\zeta$ corresponds to
poles on a ray from the origin at angle $\arccos\zeta$ from the negative real axis. The gain is the value for which a point of
the locus lies on that ray. Choose $\zeta=0.5$, which is a $16\,\%$ overshoot for a second-order system.
"""),

code(r'''
zeta_target = 0.5
Ks = np.linspace(0.01, 1.0, 20000)
best = None
for K_ in Ks:
    r_ = np.roots([1.0, 6.0, 5.0, 10.0 * K_])
    cx = [x for x in r_ if abs(x.imag) > 1e-9]
    if not cx: continue
    x_ = max(cx, key=lambda z: z.imag)
    z_ = -x_.real / abs(x_)
    if best is None or abs(z_ - zeta_target) < abs(best[1] - zeta_target):
        best = (K_, z_, x_)
K_z, z_got, p_dom = best
print(f"gain for zeta = {zeta_target}: K = {K_z:.4f};  dominant pair {np.round(p_dom, 4)};  zeta = {z_got:.4f}")
r_all = np.roots([1.0, 6.0, 5.0, 10.0 * K_z])
print("all closed-loop poles:", np.round(r_all, 4))

Tz = lc.feedback(G * K_z)
t = np.linspace(0, 12, 12001)
met = lc.step_metrics(t, Tz.step(t), final=1.0)
print(f"measured overshoot {100 * met['Mp']:.2f} % (second-order estimate {100 * lc.second_order_metrics(1, zeta_target)['Mp']:.2f} %),"
      f"  settling {met['ts']:.2f} s")
assert abs(z_got - zeta_target) < 1e-3
assert abs(met["Mp"] - lc.second_order_metrics(1, zeta_target)["Mp"]) < 0.005  # the dominant pair governs the overshoot here
fig, ax = plt.subplots(1, 2, figsize=(10.4, 3.7))
ax[0].plot(t, Tz.step(t), "C0", lw=2); ax[0].axhline(1, color="grey", lw=1)
ax[0].set(xlabel="time (s)", ylabel="output", title=fr"Step response at $K={K_z:.3f}$ ($\zeta\approx0.5$)")
cp.pz_map(ax[1], poles=r_all, color="C3"); ax[1].set(xlabel=r"Re $s$", ylabel=r"Im $s$", title="Closed-loop poles")
ax[1].set_xlim(-6, 0.5); ax[1].set_ylim(-1.2, 1.2)
plt.tight_layout(); plt.show()
'''),

md(r"""
The gain $K=0.359$ places the dominant complex pair at $-0.417\pm j0.722$, with $\zeta=0.5$. The third pole, at $-5.17$, is
real and far to the left. The measured overshoot is $16.1\,\%$, which is close to the $16.3\,\%$ of a pure second-order
system. The dominant-pair approximation works well here because the real pole lies about twelve times farther from the imaginary
axis than the complex pair. The second-order formulas hold only when the other poles are well to the left of the dominant pair; a
real pole placed close to the pair would change the overshoot noticeably, and that is the usual caution in dominant-pole design.

The interactive explorer below lets you move the gain and watch the closed-loop poles and the step response change together.
Set the gain near $3$ and the response becomes unstable; set it near $0.1$ and the response is slow.
"""),

code(r'''
def explore_rl(K_=0.36):
    t_ = np.linspace(0, 12, 1200)
    r_ = np.roots([1.0, 6.0, 5.0, 10.0 * K_])
    Tk = lc.feedback(G * K_)
    fig_, ax_ = plt.subplots(1, 2, figsize=(10.4, 3.7))
    cp.pz_map(ax_[0], poles=r_, color="C3")
    ax_[0].set_xlim(-7, 1.5); ax_[0].set_ylim(-4, 4); ax_[0].axvline(0, color="k", lw=0.8)
    ax_[0].set(xlabel=r"Re $s$", ylabel=r"Im $s$", title=f"Closed-loop poles at $K={K_:.2f}$")
    if Tk.is_stable():
        y_ = Tk.step(t_)
        ax_[1].plot(t_, y_, "C0", lw=2); ax_[1].axhline(1, color="grey", lw=1)
        ax_[1].set(xlabel="time (s)", ylabel="output", title="Step response")
        ax_[1].set_ylim(-0.5, 2.5)
    else:
        ax_[1].text(0.5, 0.5, "unstable closed loop", ha="center", va="center", fontsize=13)
        ax_[1].set_axis_off()
    plt.tight_layout(); plt.show()

interact(explore_rl, K_=widgets.FloatSlider(value=0.36, min=0.05, max=3.5, step=0.01, description="K"))
'''),

md(r"""
## 4. Frequency response and Bode plots

For a stable transfer function $G(s)$ driven by $u(t)=A\sin\omega t$, the steady-state output is a sinusoid at the same
frequency with amplitude $A|G(j\omega)|$ and phase shift $\angle G(j\omega)$. The complex number $G(j\omega)$ is the
**frequency response**. A **Bode plot** shows $20\log_{10}|G(j\omega)|$ (in decibels) and $\angle G(j\omega)$ (in degrees)
against $\log_{10}\omega$. Products become sums, so the plot of a product of factors is the sum of the plots of the factors.
The asymptotic rules for the basic factors are:

* a gain $K$ adds $20\log_{10}K$ dB at all frequencies;
* an integrator $1/s$ contributes a slope of $-20$ dB per decade and a phase of $-90^\circ$;
* a real pole $1/(s/a+1)$ contributes $-20$ dB per decade above $a$ and a phase going from $0^\circ$ to $-90^\circ$;
* a complex pair of damping $\zeta$ contributes a resonant peak for $\zeta<0.707$ and a phase going from $0^\circ$ to $-180^\circ$.

The figure below draws the Bode plot of $G=10/[s(s+1)(s+5)]$ with the margins marked. Note the $-20$ dB-per-decade slope at
low frequency, which comes from the integrator.
"""),

code(r'''
w = np.logspace(-2, 1.5, 4000)
fig, axs = plt.subplots(2, 1, figsize=(6.6, 6.0), sharex=True)
cp.bode_plot(axs, G, w, margins=True)
axs[0].set_title(r"Bode plot of $10/[s(s+1)(s+5)]$")
plt.tight_layout(); plt.show()
mag_check = np.abs(G(1j * 1.0))
print(f"|G(j1)| = {mag_check:.4f}  ({20 * np.log10(mag_check):.2f} dB),  phase {np.degrees(np.angle(G(1j * 1.0))):.2f} deg")
# hand value: |G(j)| = 10 / (|j| |1+j| |5+j|) = 10 / (1 * sqrt(2) * sqrt(26))
assert np.isclose(mag_check, 10.0 / (np.sqrt(2) * np.sqrt(26)))
'''),

md(r"""
## 5. Gain and phase margins

The margins measure how far a loop is from instability.

* The **gain-crossover frequency** $\omega_{gc}$ is where $|L(j\omega)|=1$ (0 dB). The **phase margin** is $\mathrm{PM}=180^\circ+\angle L(j\omega_{gc})$: the extra phase lag that would make the loop unstable.
* The **phase-crossover frequency** $\omega_{pc}$ is where $\angle L(j\omega)=-180^\circ$. The **gain margin** is $\mathrm{GM}=1/|L(j\omega_{pc})|$: the factor by which the gain can be raised before instability.

For a minimum-phase loop both margins must be positive for stability. Typical targets are $\mathrm{PM}\approx45^\circ$–$60^\circ$ and
$\mathrm{GM}\ge6$ dB. The phase margin is also a damping measure: roughly, $\zeta\approx\mathrm{PM}/100$ for $\mathrm{PM}$ up to about $70^\circ$.
The loop $10/[s(s+1)(s+5)]$ has $\mathrm{GM}=3$ (9.54 dB) at $\omega_{pc}=\sqrt5=2.236$ rad/s, and $\mathrm{PM}=25.4^\circ$ at $\omega_{gc}=1.227$ rad/s.
The small phase margin is consistent with the lightly damped response: the loop gain at $K=1$ is far too large for good damping.
"""),

code(r'''
Gm = TF([10.0], [1.0, 6.0, 5.0, 0.0])
mg = lc.margins(Gm)
print({k: round(float(v), 4) for k, v in mg.items()})
assert abs(mg["gm"] - 3.0) < 1e-3 and abs(mg["wpc"] - np.sqrt(5)) < 1e-3
assert abs(mg["pm"] - 25.39) < 0.02 and abs(mg["wgc"] - 1.227) < 1e-3

# Lowering the gain buys phase margin
for K_ in [1.0, 0.5, 0.25]:
    mk = lc.margins(Gm * K_)
    print(f"K = {K_:4.2f}:  PM = {mk['pm']:6.2f} deg,  GM = {mk['gm_db']:6.2f} dB,  wgc = {mk['wgc']:.3f} rad/s")
assert lc.margins(Gm * 0.5)["pm"] > lc.margins(Gm)["pm"]
'''),

md(r"""
The margins show the trade-off plainly: halving the gain raises the phase margin from $25.4^\circ$ to $43.2^\circ$ and the gain margin
from $9.5$ dB to $15.6$ dB, but it slows the loop. The gain-crossover frequency falls, so the response becomes slower. Good
damping and high bandwidth pull in opposite directions, and compensation is the way to have both.

## 6. The Nyquist stability criterion

The Nyquist plot is the polar plot of $L(j\omega)$ as $\omega$ runs from $-\infty$ to $\infty$. The **Nyquist criterion**
relates the number of times the plot encircles the critical point $-1$ to the number of closed-loop poles in the right half-plane:

$$
Z=N+P,
$$

where $P$ is the number of open-loop poles in the right half-plane, $N$ is the number of clockwise encirclements of $-1$, and $Z$
is the number of closed-loop poles in the right half-plane. The loop is stable if and only if $Z=0$. For a stable open loop ($P=0$)
this means that the plot must not encircle $-1$. Open-loop poles on the imaginary axis, such as the integrator here, are handled
by a small detour of the contour.

The cell below draws the Nyquist curve for two gains. For $K=2$ the curve passes to the right of $-1$; for $K=4$ it encircles
$-1$ twice, and the closed loop has two right-half-plane poles, as the roots confirm.
"""),

code(r'''
fig, ax = plt.subplots(figsize=(6.2, 5.0))
for K_, c in [(2.0, "C0"), (4.0, "C3")]:
    cp.nyquist_plot(ax, Gm * K_, wmax=60.0, color=c, label=f"$K={K_:g}$", xlim=(-2.5, 1.0), ylim=(-2.0, 2.0))
ax.plot([-1], [0], "k+", ms=12, mew=2); ax.set_title("Nyquist plots of $K\\,10/[s(s+1)(s+5)]$")
ax.legend(fontsize=9)
plt.tight_layout(); plt.show()

for K_ in [2.0, 4.0]:
    Nn = lc.nyquist_encirclements(Gm * K_)
    rhp = int(np.sum(np.roots([1.0, 6.0, 5.0, 10.0 * K_]).real > 0))
    print(f"K = {K_:g}: encirclements N = {Nn},  closed-loop RHP poles Z = {rhp}  (P = 0, so Z = N)")
    assert Nn == rhp
'''),

md(r"""
## 7. Lead compensation

Raising the gain speeds up the loop but reduces the phase margin, and a compensator can supply phase where it is needed. A
**lead compensator**

$$
G_c(s)=\frac{Ts+1}{\alpha Ts+1},\qquad 0<\alpha<1,
$$

has a zero at $-1/T$ and a pole at $-1/(\alpha T)$, further to the left. It adds phase between them, with a maximum
$\phi_m$ at $\omega_m=1/(T\sqrt\alpha)$, where $\sin\phi_m=(1-\alpha)/(1+\alpha)$. Its gain is $1/\sqrt\alpha$ at $\omega_m$ and $1$ at low
frequency, so the DC gain, and with it the velocity constant $K_v=2$ of the type-1 loop, is unchanged.

The design procedure is as follows. Choose $\phi_m$ so that the phase margin reaches the target with a few degrees of
margin to spare. Set $\alpha$ from $\phi_m$. Find the frequency $\omega_m$ at which $|G(j\omega)|=\sqrt\alpha$, which is where
the compensated crossover will be, and set $T=1/(\omega_m\sqrt\alpha)$. For the target $\mathrm{PM}=50^\circ$ we take $\phi_m=50^\circ$.
"""),

code(r'''
phi_m = 50.0
alpha = (1 - np.sin(np.radians(phi_m))) / (1 + np.sin(np.radians(phi_m)))
w_fine = np.logspace(-2, 2, 200001)
w_m = w_fine[np.argmin(np.abs(np.abs(Gm(1j * w_fine)) - np.sqrt(alpha)))]
T_lead = 1.0 / (w_m * np.sqrt(alpha))
Gc = TF([T_lead, 1.0], [alpha * T_lead, 1.0])
Lc = Gc * Gm
print(f"alpha = {alpha:.4f},  omega_m = {w_m:.4f} rad/s,  T = {T_lead:.4f} s")
print(f"lead zero at {-1 / T_lead:.4f},  lead pole at {-1 / (alpha * T_lead):.4f}")
mc = lc.margins(Lc)
print(f"compensated loop: PM = {mc['pm']:.2f} deg,  GM = {mc['gm_db']:.2f} dB,  wgc = {mc['wgc']:.3f} rad/s")
print("Kv (uncompensated, compensated):", lc.steady_state_error_constants(Gm)["Kv"], lc.steady_state_error_constants(Lc)["Kv"])
assert abs(mc["pm"] - 51.89) < 0.05 and lc.feedback(Lc).is_stable()
assert abs(lc.steady_state_error_constants(Lc)["Kv"] - 2.0) < 1e-9

t = np.linspace(0, 10, 10001)
fig, ax = plt.subplots(1, 2, figsize=(10.6, 3.8))
ax[0].plot(t, lc.feedback(Gm).step(t), "C0", lw=2, label=f"uncompensated, PM {mg['pm']:.1f}°")
ax[0].plot(t, lc.feedback(Lc).step(t), "C2", lw=2, label=f"lead, PM {mc['pm']:.1f}°")
ax[0].axhline(1, color="grey", lw=1); ax[0].legend(fontsize=9)
ax[0].set(xlabel="time (s)", ylabel="output", title="Step responses ($K=1$)")
w_show = np.logspace(-2, 1.5, 1500)
mag_u = np.abs(Gm(1j * w_show)); mag_c = np.abs(Lc(1j * w_show))
ax[1].semilogx(w_show, 20 * np.log10(mag_u), "C0", lw=2, label="uncompensated")
ax[1].semilogx(w_show, 20 * np.log10(mag_c), "C2", lw=2, label="compensated")
ax[1].axhline(0, color="grey", lw=1); ax[1].set(xlabel=r"$\omega$ (rad/s)", ylabel="magnitude (dB)", title="Loop magnitude")
ax[1].legend(fontsize=9)
plt.tight_layout(); plt.show()
'''),

md(r"""
The lead compensator raises the phase margin from $25.4^\circ$ to $51.9^\circ$, and the gain margin from $9.5$ dB to $13.3$ dB, while
the velocity constant stays at $K_v=2$. The step response is better damped and faster, and the crossover frequency rises from
$1.23$ to $2.14$ rad/s. The price is a larger high-frequency gain, which amplifies sensor noise. That cost is unavoidable: a lead
compensator trades bandwidth against noise, and Notebook 8.1.4 shows how a derivative action behaves in the same way.

## 8. A real joint: frequency response in MuJoCo

The DC-motor joint of Notebook 8.1.1, with gravity, is a linear system around the hanging position. Its transfer function from
voltage to angle follows from `lc.dc_motor_ss`, and it has a small stable pole at about $-0.88$ rad/s and a fast electrical pole
at about $-984$ rad/s. We excite the MuJoCo model with small sinusoidal voltages, measure the steady-state amplitude and phase of
the angle, and compare them with $|G(j\omega)|$ and $\angle G(j\omega)$. The amplitude is kept small so that the gravity
nonlinearity is negligible.
"""),

code(r'''
p = js.dc_joint_params()
A_j, B_j, C_j, D_j = lc.dc_motor_ss(p["Kt"], p["Ke"], p["R"], p["L"], p["J"], p["b"], p["N"], kg=p["mgd"])
G_j = lc.ss_to_tf(A_j, B_j, C_j, D_j)
print("joint poles:", np.round(G_j.poles(), 3), "  DC gain (angle/volt):", round(G_j.dcgain(), 4))
model = mujoco.MjModel.from_xml_string(js.dc_joint_xml(p, gravity=True, timestep=2e-4, with_scene=False))

rows = []
for w_t in [3.0, 6.0, 12.0, 25.0]:
    amp_v, T_end = 0.05, 8.0
    data = mujoco.MjData(model)
    res = js.simulate(model, data, lambda tt, y, w_=w_t, a_=amp_v: a_ * np.sin(w_ * tt), T=T_end, Ts=1e-3)
    tt = res["t"]; sel = tt > T_end - 3.0                        # discard the transient
    X = np.column_stack([np.sin(w_t * tt[sel]), np.cos(w_t * tt[sel]), np.ones(sel.sum())])
    c_, *_ = np.linalg.lstsq(X, res["q"][sel], rcond=None)
    mag_mj = np.hypot(c_[0], c_[1]) / amp_v
    ph_mj = np.degrees(np.arctan2(c_[1], c_[0]))
    Gjw = G_j(1j * w_t)
    rows.append((w_t, mag_mj, ph_mj, abs(Gjw), np.degrees(np.angle(Gjw))))
    assert abs(mag_mj - abs(Gjw)) / abs(Gjw) < 0.01 and abs(ph_mj - np.degrees(np.angle(Gjw))) < 1.0
print(f"{'omega':>7} {'|G| MuJoCo':>12} {'|G| linear':>12} {'phase MuJoCo':>14} {'phase linear':>14}")
for w_t, m_, ph_, ml, pl in rows:
    print(f"{w_t:7.1f} {m_:12.4f} {ml:12.4f} {ph_:14.2f} {pl:14.2f}")
'''),

md(r"""
The MuJoCo joint and the linear model agree to within $0.2\,\%$ in magnitude and $0.5^\circ$ in phase at all four frequencies.
The small remaining differences come from the sampled controller (a 1 ms sample time) and from the finite-difference fit. This is the
experimental counterpart of a Bode plot: the same measurement, made on a physical or simulated system, gives the frequency response
without any model, and the model is needed only to check it.

## 9. Worked examples

**Example 8.1.3.1 — asymptotes and breakaway.** For $G(s)=K/[s(s+2)(s+4)]$ find the asymptote centroid and angles, and the breakaway point.
(The verification cell at the end of this notebook confirms the breakaway at $s=-0.8453$, where $K=3.08$.)

*Solution.* $n=3$, $m=0$, poles $0,-2,-4$, so $\sigma_a=-2$ and the angles are $60^\circ$, $180^\circ$, $300^\circ$. The characteristic
equation $s^3+6s^2+8s+K=0$ gives $K=-s(s+2)(s+4)$, and $dK/ds=-(3s^2+12s+8)=0$ at $s=-2\pm\sqrt{4/3}$. The breakaway on the locus is at
$s=-0.845$ (the root $-3.15$ lies on a segment that is not part of the locus).

**Example 8.1.3.2 — margins from a Bode plot.** For $G(s)=2/[s(s+1)]$ find the gain and phase margins.

*Solution.* The phase is $-90^\circ-\arctan\omega$, which reaches $-180^\circ$ only as $\omega\to\infty$, so the phase crossover is
at infinity and $\mathrm{GM}=\infty$. The gain crossover satisfies $|G|=2/(\omega\sqrt{\omega^2+1})=1$, that is $\omega^2(\omega^2+1)=4$,
so $\omega_{gc}^2=(\sqrt{17}-1)/2$ and $\omega_{gc}=1.250$ rad/s. The phase margin is then $\mathrm{PM}=90^\circ-\arctan1.250=38.7^\circ$.

**Example 8.1.3.3 — a lead design check.** Check that a lead with $\phi_m=50^\circ$ gives a phase margin of at least $50^\circ$ for $G=10/[s(s+1)(s+5)]$.

*Solution.* The design of Section 7 gives $\alpha=0.1325$ and $\mathrm{PM}=51.9^\circ$. The velocity constant is unchanged at $K_v=2$.

## 10. Summary, common mistakes and exercises

| Tool | What it shows | Key number |
|:--|:--|:--|
| Root locus | closed-loop poles against $K$ | breakaway, asymptotes, $K$ at $\omega_n$ and $\zeta$ |
| Bode plot | $|G|$ and $\angle G$ against $\omega$ | margins; resonance peak |
| Gain margin | distance to instability in gain | $\mathrm{GM}$ in dB |
| Phase margin | distance to instability in phase; damping | $\mathrm{PM}$ in degrees, $\zeta\approx\mathrm{PM}/100$ |
| Nyquist | encirclements of $-1$ | $Z=N+P$ |
| Lead compensator | phase added near $\omega_m$ | $\phi_m$, $\alpha$, $T$ |

**Common mistakes.**

* Reading the margins from the closed-loop poles, or the closed-loop poles from the margins. The margins belong to the open loop.
* Forgetting that the root locus of a loop with an integrator starts on the imaginary axis, so the locus has a branch that begins at the origin.
* Designing for a damping ratio with the second-order formula when a third pole is close to the dominant pair.
* Mistaking the magnitude in dB for the linear magnitude when searching for the crossover.
* Adding a lead compensator without accounting for its high-frequency gain and the noise it amplifies.

**Exercises.** Answers are in the blocks below; the code checks the numbers.

**8.1.3.1** For $G(s)=K/[s(s+1)(s+2)]$, find the gain at which the loop becomes unstable and the oscillation frequency.

<details><summary>Answer</summary>

The characteristic polynomial is $s^3+3s^2+2s+K$. Stability requires $K<6$. At $K=6$ the oscillation frequency is $\sqrt2=1.414$ rad/s.

</details>

**8.1.3.2** For $L(s)=10/[s(s+1)(s+5)]$, find the gain $K$ at which the damping ratio of the dominant pair is $\zeta=0.707$.

<details><summary>Answer</summary>

The code finds the locus point at $\arccos0.707=45^\circ$ from the negative real axis. The gain is $K=0.207$, and the dominant pair is then $-0.4505\pm0.4506j$.

</details>

**8.1.3.3** For the loop $K\cdot10/[s(s+1)(s+5)]$ with $K=0.5$, find the gain margin in dB and the phase margin.

<details><summary>Answer</summary>

$\mathrm{GM}=6$ (15.56 dB) and $\mathrm{PM}=43.2^\circ$.

</details>

**8.1.3.4** Verify by the Nyquist criterion that $K=2$ gives a stable closed loop and $K=3.5$ an unstable one.

<details><summary>Answer</summary>

For $K=2$ the encirclement count is $N=0$, so $Z=0$ and the loop is stable. For $K=3.5$ the count is $N=2$, so $Z=2$ and the loop is unstable.

</details>

**8.1.3.5** Find the phase margin achieved by a lead compensator with $\phi_m=40^\circ$ on $G=10/[s(s+1)(s+5)]$.

<details><summary>Answer</summary>

The design gives $\alpha=0.2174$, $\omega_m=1.883$ rad/s and $\mathrm{PM}=47.3^\circ$.

</details>
"""),

code(r'''
# ---- Verification of the exercise answers ----------------------------------------------------------
# Example 8.1.3.2: margins of 2/[s(s+1)]
m132 = lc.margins(TF([2.0], [1.0, 1.0, 0.0]))
print(f"Example 8.1.3.2: PM = {m132['pm']:.2f} deg at wgc = {m132['wgc']:.4f} rad/s, GM = {m132['gm']}")
assert abs(m132["pm"] - 38.67) < 0.01 and abs(m132["wgc"] - 1.2496) < 1e-3 and np.isinf(m132["gm"])
# Example 8.1.3.1: breakaway of K/[s(s+2)(s+4)]
bp_ex = lc.rl_breakaway_points(TF([1.0], [1.0, 6.0, 8.0, 0.0]))
print("Example 8.1.3.1: breakaway (s, K) =", [(round(s_, 4), round(K_, 4)) for s_, K_ in bp_ex])
assert abs(bp_ex[0][0] - (-0.8453)) < 1e-3 and abs(bp_ex[0][1] - 3.0792) < 1e-3
# 8.1.3.1
Kx = 6.0
assert lc.routh_stability([1, 3, 2, Kx - 1e-6])[0] and not lc.routh_stability([1, 3, 2, Kx + 1e-6])[0]
print("8.1.3.1: stability boundary K = 6, oscillation frequency sqrt(2) =", np.sqrt(2))
# 8.1.3.2
best = None
for K_ in np.linspace(0.05, 2.0, 40000):
    r_ = np.roots([1.0, 6.0, 5.0, 10.0 * K_])
    cx = [x for x in r_ if abs(x.imag) > 1e-9]
    if not cx: continue
    x_ = max(cx, key=lambda z: z.imag); z_ = -x_.real / abs(x_)
    if best is None or abs(z_ - 0.707) < abs(best[1] - 0.707): best = (K_, z_, x_)
print(f"8.1.3.2: K = {best[0]:.4f}, zeta = {best[1]:.4f}, pole = {np.round(best[2], 4)}")
assert abs(best[1] - 0.707) < 1e-3
# 8.1.3.3
m53 = lc.margins(Gm * 0.5); print(f"8.1.3.3: GM = {m53['gm']:.3f} ({m53['gm_db']:.3f} dB), PM = {m53['pm']:.3f} deg")
assert abs(m53["gm_db"] - 15.563) < 1e-2 and abs(m53["pm"] - 43.21) < 1e-2
# 8.1.3.4
assert lc.nyquist_encirclements(Gm * 2.0) == 0 and lc.nyquist_encirclements(Gm * 3.5) == 2
print("8.1.3.4: N(K=2) = 0 (stable), N(K=3.5) = 2 (Z = 2)")
# 8.1.3.5
phi40 = 40.0; a40 = (1 - np.sin(np.radians(phi40))) / (1 + np.sin(np.radians(phi40)))
w40 = w_fine[np.argmin(np.abs(np.abs(Gm(1j * w_fine)) - np.sqrt(a40)))]; T40 = 1 / (w40 * np.sqrt(a40))
m40 = lc.margins(TF([T40, 1.0], [a40 * T40, 1.0]) * Gm)
print(f"8.1.3.5: alpha = {a40:.4f}, omega_m = {w40:.3f} rad/s, PM = {m40['pm']:.2f} deg")
assert abs(m40["pm"] - 47.34) < 0.05
'''),

md(r"""
## Further reading and lectures

* Ogata, *Modern Control Engineering* — root locus, Bode and Nyquist methods, and compensator design.
* Franklin, Powell & Emami-Naeini, *Feedback Control of Dynamic Systems* — frequency-response design and the margins.
* Craig, *Introduction to Robotics*, Ch. 9 — linear control of a manipulator joint.
* Lectures: """ + f"{NANDI2}; {BRUNTON}; {TECHTALKS}." + r"""
"""),

# INTERACTIVE-BLOCK (animation and explorer, added to follow the style guide)

md(r"""
## Animation: the closed-loop poles as the gain grows

The root locus of Section 2 is drawn in grey. The animation moves the three closed-loop poles along it as $K$ increases from
$0.02$ to $3.5$: the poles leave the open-loop poles, one pair crosses into the right half-plane at $K=3$, and the loop is unstable
beyond that gain.
"""),

code(r'''
G_rl = TF([10.0], [1.0, 6.0, 5.0, 0.0])
K_dense = np.linspace(0.005, 3.6, 1200)
locus_dense = lc.root_locus(G_rl, K_dense)
fig_r, ax_r = plt.subplots(figsize=(6.4, 4.2))
for j in range(locus_dense.shape[1]):
    ax_r.plot(locus_dense[:, j].real, locus_dense[:, j].imag, color="0.75", lw=1)
ax_r.plot([-5.0, -1.0, 0.0], [0.0, 0.0, 0.0], "kx", ms=9)
dots_r, = ax_r.plot([], [], "o", color="C3", ms=8)
ax_r.set(xlim=(-7, 1.5), ylim=(-4, 4), xlabel=r"Re $s$", ylabel=r"Im $s$", title="Closed-loop poles as $K$ grows")
text_r = ax_r.text(-6.8, 3.4, "", fontsize=11)
def update_K(K_):
    r_ = np.roots([1.0, 6.0, 5.0, 10.0 * K_])
    dots_r.set_data(r_.real, r_.imag)
    text_r.set_text(f"$K={K_:.2f}$")
    return dots_r, text_r
animate(fig_r, update_K, np.linspace(0.02, 3.5, 60), interval=80, gif="assets/8.1.3-root-locus-sweep.gif", n_keyframes=4,
        keyframe_titles=["K = 0.02", "K = 1.0", "K = 2.0", "K = 3.5"])
'''),

nav_for("8.1.3"),
]

if __name__ == "__main__":
    build(cells, f"{CH_DIR}/{FN}")
