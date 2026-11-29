import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))   # repository root
from tools.nbbuild import md, code, SETUP, header, nav_for, build

COURSE = "Aerial Robotics"
CHAPTER = "Chapter 23.2 — Quadrotor modelling"
PATH = "06-robot-platforms/23-aerial-robotics/02-quadrotor-modelling/23.2.1-quadrotor-dynamics.ipynb"

cells = [
header(COURSE, CHAPTER, "23.2.1", "Quadrotor Dynamics", PATH, [
    ("Level", "Foundation (undergraduate)"),
    ("Primary reading", "R. Mahony, V. Kumar and P. Corke, *Multirotor aerial vehicles: modeling, estimation, and control of "
                        "quadrotor*, IEEE Robotics & Automation Magazine 19(3), 2012"),
    ("Further reading", "R. Beard and T. McLain, *Small Unmanned Aircraft: Theory and Practice*"),
    ("Course", "[WPI RBE595, autonomy for aerial robots](https://pear.wpi.edu/teaching/rbe595/fall2025.html)"),
    ("Prerequisites", "rotation matrices (Subject 6, Chapter 6.2) and rigid-body dynamics (Subject 7, Chapter 7.1)"),
    ("Study time", "about 2 hours"),
], """\
A quadrotor is a rigid body pushed by four rotors fixed to its frame. It has six degrees of freedom and only four inputs, so it
must tilt in order to move sideways. This notebook builds the model used by almost every quadrotor controller: rotor forces,
the mixer that maps them to thrust and torque, the equations of motion, and the linear model near hover. All parameters are
read from the MuJoCo Menagerie model of the **Skydio X2**, and the equations are checked against that model."""),

md(r"""
## Learning objectives

1. Define the world and body frames and the state of a quadrotor.
2. Write the thrust and drag-moment laws of a rotor and build the mixer matrix.
3. Derive the Newton–Euler equations of motion.
4. Compute hover conditions, tilt angles and available torques.
5. Linearise about hover and explain why the vehicle is underactuated.

## Contents

1. [Frames and state](#1.-Frames-and-state)
2. [Rotor forces](#2.-Rotor-forces)
3. [The mixer](#3.-The-mixer)
4. [Equations of motion](#4.-Equations-of-motion)
5. [Hover and the linear model](#5.-Hover-and-the-linear-model)
6. [Simulation and a check against MuJoCo](#6.-Simulation-and-a-check-against-MuJoCo)
7. [Worked examples](#7.-Worked-examples)
8. [Common mistakes, summary and exercises](#8.-Common-mistakes,-summary-and-exercises)
"""),

code(SETUP + r'''
from matplotlib.patches import Circle, FancyArrowPatch
from rgkit import mujoco_utils as mju, robots      # selects an OpenGL backend; import before mujoco
import mujoco
from rgkit.diagrams import Diagram
from scipy.spatial.transform import Rotation as Rot

model, data = robots.load_robot("skydio_x2")
bid = model.body("x2").id
display(Markdown(robots.describe("skydio_x2")))

# parameters of the real model
g = -model.opt.gravity[2]                                   # [m/s^2]
m = float(model.body_subtreemass[bid])                      # mass [kg]
com = model.body_ipos[bid].copy()                           # centre of mass in the body frame [m]
Ri = np.zeros(9); mujoco.mju_quat2Mat(Ri, model.body_iquat[bid]); Ri = Ri.reshape(3, 3)
J = Ri @ np.diag(model.body_inertia[bid]) @ Ri.T            # inertia about the centre of mass, body axes [kg m^2]
site = model.actuator_trnid[:, 0]
r = model.site_pos[site] - com                              # rotor positions relative to the centre of mass [m]
k_tz = model.actuator_gear[:, 5].copy()                     # yaw torque per newton of thrust [m]
f_max = float(model.actuator_ctrlrange[0, 1])               # largest thrust of one rotor [N]
print(f"mass {m:.3f} kg, rotor thrust limit {f_max:.0f} N, thrust-to-weight {4 * f_max / (m * g):.2f}")
print("inertia [kg m^2]:"); print(J.round(6))
'''),

code(r'''
img = mju.render(model, data, width=640, height=380, camera=dict(azimuth=140, elevation=-22, distance=1.15, lookat=(0, 0, 0.2)))
plt.figure(figsize=(6.4, 3.8)); plt.imshow(img); plt.axis("off"); plt.title("Skydio X2 (MuJoCo Menagerie model)", fontsize=10); plt.show()
'''),

md(r"""
## 1. Frames and state

Fix an inertial **world frame** $\{W\}$ with $\hat Z$ up, and a **body frame** $\{B\}$ at the centre of mass with $\hat x_B$
forward, $\hat y_B$ left and $\hat z_B$ up, along the rotor axes. The X2 is an **X configuration**: no arm lies along a body
axis. Its rotors are $\pm0.14$ m fore and aft and $\pm0.18$ m left and right of the centre of mass. Diagonal rotors spin the
same way and the two diagonals spin opposite ways, so that their drag moments cancel in hover.
"""),

code(r'''
spin = -np.sign(k_tz)                                       # +1: anticlockwise seen from above
fig, ax = plt.subplots(figsize=(5.2, 5.0))
for i in range(4):
    x, y, s_ = r[i, 0], r[i, 1], spin[i]
    ax.plot([0, -y], [0, x], color="0.35", lw=4)             # x_B up the page, y_B to the left
    colour = "tab:blue" if s_ > 0 else "tab:orange"
    ax.add_patch(Circle((-y, x), 0.075, fill=False, ec=colour, lw=2))
    a0, a1 = (-40, 220) if s_ > 0 else (220, -40)
    p0, p1 = (np.array([-y, x]) + 0.052 * np.array([np.cos(np.radians(a)), np.sin(np.radians(a))]) for a in (a0, a1))
    ax.add_patch(FancyArrowPatch(p0, p1, connectionstyle=f"arc3,rad={0.9 * s_}", arrowstyle="-|>", mutation_scale=11, color=colour))
    ax.text(-y, x, f"{i + 1}", ha="center", va="center", fontsize=11)
ax.annotate("", xy=(0, 0.17), xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color="red", lw=2))
ax.annotate("", xy=(-0.17, 0), xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color="green", lw=2))
ax.text(0.012, 0.13, r"$\hat x_B$ (forward)", color="red"); ax.text(-0.15, 0.012, r"$\hat y_B$", color="green")
ax.set_title("Rotors seen from above  (blue: anticlockwise, orange: clockwise)", fontsize=10)
ax.set_aspect("equal"); ax.set_xlim(-0.28, 0.28); ax.set_ylim(-0.24, 0.24); ax.axis("off")
plt.show()
'''),

md(r"""
The **state** has four parts, twelve numbers after counting the attitude as three:

| Symbol | Meaning | Frame |
|:--|:--|:--|
| $p\in\mathbb R^3$ | position of the centre of mass | world |
| $v=\dot p$ | velocity | world |
| $R={}^{W}_{B}R\in SO(3)$ | attitude: columns are the body axes in the world | — |
| $\omega\in\mathbb R^3$ | angular velocity | body |

## 2. Rotor forces

A rotor turning at speed $\Omega_i$ in still air produces a thrust along its axis and a drag moment against its rotation:

$$
f_i=k_f\,\Omega_i^2,\qquad M_i=k_m\,\Omega_i^2=\kappa f_i,\qquad \kappa=\frac{k_m}{k_f}.
$$

The quadratic laws follow from momentum and blade-element theory near hover; $k_f$ and $k_m$ are measured on a thrust stand.
The drag moment acts on the airframe **opposite** to the rotor's spin. At high airspeed, close to the ground and in the wake of
other rotors, these laws become inaccurate. The X2 model commands thrust directly, so it fixes only the ratio
$\kappa=0.0201$ m and the limit $f_{\max}=13$ N per rotor.

## 3. The mixer

Rotor $i$ at $r_i=(x_i,y_i,0)$ applies the force $f_i\hat z_B$, hence the moment $r_i\times f_i\hat z_B=(y_if_i,\,-x_if_i,\,0)$,
plus the drag moment $-s_i\kappa f_i\hat z_B$, where $s_i=+1$ for anticlockwise spin. Summing over the rotors gives the total thrust
$T$ and the body torque $\tau=(\tau_x,\tau_y,\tau_z)$:

> **Key result — the mixer.**
> $$
> \begin{bmatrix}T\\ \tau_x\\ \tau_y\\ \tau_z\end{bmatrix}=
> \begin{bmatrix}1&1&1&1\\ y_1&y_2&y_3&y_4\\ -x_1&-x_2&-x_3&-x_4\\ -s_1\kappa&-s_2\kappa&-s_3\kappa&-s_4\kappa\end{bmatrix}
> \begin{bmatrix}f_1\\f_2\\f_3\\f_4\end{bmatrix}=\;A\,f .
> $$

$A$ is square and invertible, so a controller can choose $(T,\tau)$ and recover the rotor commands as $f=A^{-1}(T,\tau)$.
The rows are mutually orthogonal: changing one component of $(T,\tau)$ leaves the others unchanged.
"""),

code(r'''
kappa = float(np.abs(k_tz[0]))
A = np.vstack([np.ones(4), r[:, 1], -r[:, 0], k_tz])        # k_tz = -spin * kappa
A_inv = np.linalg.inv(A)
display(Math(r"A=" + matrix_to_latex(A)))
gram = A @ A.T
assert np.allclose(gram, np.diag(np.diag(gram)))            # rows are orthogonal
assert np.allclose(k_tz, -spin * kappa)
'''),

md(r"""
The allocation is where physical limits enter: every $f_i$ must lie in $[0,f_{\max}]$. A command that needs a negative or too
large thrust cannot be met, and a flight controller must choose what to give up (usually yaw first, then thrust, never roll and
pitch). Move the commands below and watch the rotor thrusts.
"""),

code(r'''
def show_allocation(T=13.0, tau_x=0.5, tau_y=0.0, tau_z=0.05):
    f = A_inv @ np.array([T, tau_x, tau_y, tau_z])
    ok = (f >= 0) & (f <= f_max)
    fig, ax = plt.subplots(figsize=(6.0, 2.8))
    ax.bar([1, 2, 3, 4], f, color=np.where(ok, "tab:blue", "tab:red"))
    ax.axhline(f_max, ls="--", color="grey"); ax.axhline(0, color="black", lw=0.8)
    ax.set_xlabel("rotor"); ax.set_ylabel("thrust [N]"); ax.set_ylim(-2, f_max + 1)
    ax.set_title("feasible" if ok.all() else "not feasible: a rotor is outside its limits")
    plt.show()

interact(show_allocation,
         T=widgets.FloatSlider(value=13.0, min=0, max=52, step=0.5), tau_x=widgets.FloatSlider(value=0.5, min=-3, max=3, step=0.1),
         tau_y=widgets.FloatSlider(value=0.0, min=-3, max=3, step=0.1), tau_z=widgets.FloatSlider(value=0.05, min=-0.4, max=0.4, step=0.01))
'''),

md(r"""
## 4. Equations of motion

**Translation.** Newton's law in the world frame, with thrust along the body's third axis $\hat z_B=Re_3$:

$$
m\dot v=-mg\,e_3+T\,R e_3 \;(+\,\text{aerodynamic drag}).
$$

**Rotation.** Euler's equation in the body frame, where the inertia $J$ is constant:

$$
J\dot\omega+\omega\times J\omega=\tau .
$$

**Attitude kinematics** (Subject 6): $\dot R=R\,[\omega]_\times$.

> **Key result — the quadrotor model.**
> $$
> \dot p=v,\quad m\dot v=TRe_3-mge_3,\quad \dot R=R[\omega]_\times,\quad J\dot\omega=\tau-\omega\times J\omega .
> $$

The four inputs enter as $(T,\tau)$. Translation is driven by a **single** force whose direction is fixed in the body, so a
horizontal acceleration is possible only by rotating the body first. This is underactuation: six degrees of freedom, four inputs.

Motors do not change speed instantly. A first-order lag $\tau_m\dot f_i=f_{i,\mathrm{cmd}}-f_i$ with $\tau_m$ of a few tens of
milliseconds is the usual refinement, and it limits how fast the attitude loop can be made.
"""),

code(r'''
d_ = Diagram(figsize=(10.5, 2.4), fontsize=9.5)
d_.box("cmd", 0, 0, "commands\n$(T,\\tau)$", w=1.5, kind="note")
d_.box("mix", 2.2, 0, "mixer\n$f=A^{-1}u$", w=1.6)
d_.box("mot", 4.5, 0, "motors and\nrotors", w=1.6)
d_.box("rot", 6.9, 0, "rotation\n$J\\dot\\omega,\\ \\dot R$", w=1.7)
d_.box("tra", 9.4, 0, "translation\n$m\\dot v$", w=1.6)
d_.box("out", 11.4, 0, "$p,\\ v$", w=0.9, kind="note")
d_.arrow("cmd", "mix"); d_.arrow("mix", "mot", "$f_{cmd}$"); d_.arrow("mot", "rot", "$\\tau$")
d_.arrow("rot", "tra", "$Re_3$"); d_.arrow("tra", "out")
d_.arrow("mot", "tra", "$T$", via=[(4.5, -0.9), (9.4, -0.9)], text_offset=(0, -0.2))
plt.show()
'''),

md(r"""
## 5. Hover and the linear model

In **hover**, $v=0$, $\omega=0$ and $R$ is a pure yaw. Then $T=mg$, $\tau=0$ and each rotor carries $mg/4$.

For small roll $\phi$, pitch $\theta$ and yaw held at zero, $Re_3\approx(\theta,\,-\phi,\,1)$ and $\omega\approx(\dot\phi,\dot\theta,\dot\psi)$.
With $\Delta T=T-mg$ the model becomes

$$
\ddot x=g\,\theta,\qquad \ddot y=-g\,\phi,\qquad \ddot z=\frac{\Delta T}{m},\qquad
J_{xx}\ddot\phi=\tau_x,\quad J_{yy}\ddot\theta=\tau_y,\quad J_{zz}\ddot\psi=\tau_z .
$$

(For the X2 the small product of inertia $J_{xz}$ adds a weak coupling between roll and yaw.) Height and yaw are separate
double integrators. Horizontal motion is a chain of **four** integrators
($\tau_y\to\dot\theta\to\theta\to\dot x\to x$), which is why quadrotors are controlled by nested loops: position commands an
attitude, and the faster attitude loop commands torque.
"""),

code(r'''
d_ = Diagram(figsize=(10.5, 2.2), fontsize=9.5)
for k, (key, text) in enumerate([("t", "$\\tau_y$"), ("w", "$\\dot\\theta$"), ("th", "$\\theta$"), ("vx", "$\\dot x$"), ("x", "$x$")]):
    d_.box(key, 2.4 * k, 0, text, w=0.9, kind="state")
for a, b, label in [("t", "w", "$1/J_{yy}s$"), ("w", "th", "$1/s$"), ("th", "vx", "$g/s$"), ("vx", "x", "$1/s$")]:
    d_.arrow(a, b, label)
d_.label(2.4, -0.85, "inner loop: attitude (fast)"); d_.label(7.2, -0.85, "outer loop: position (slow)")
plt.show()
'''),

md(r"""
## 6. Simulation and a check against MuJoCo

The model is integrated below with a fourth-order Runge–Kutta step. The attitude is stored as a rotation matrix and updated by
the exponential map, which keeps it in $SO(3)$. The input is a short roll doublet while the thrust stays at its hover value.
"""),

code(r'''
def derivative(state, u):
    p, v, R, w = state
    T, tau = u[0], u[1:]
    return v, T / m * R[:, 2] - g * np.array([0, 0, 1.0]), w, np.linalg.solve(J, tau - np.cross(w, J @ w))

def rk4_step(state, u, dt):
    p, v, R, w = state
    def advance(k, h):
        return p + h * k[0], v + h * k[1], R @ Rot.from_rotvec(h * k[2]).as_matrix(), w + h * k[3]
    k1 = derivative(state, u); k2 = derivative(advance(k1, dt / 2), u)
    k3 = derivative(advance(k2, dt / 2), u); k4 = derivative(advance(k3, dt), u)
    mean = [(a + 2 * b + 2 * c + e) / 6 for a, b, c, e in zip(k1, k2, k3, k4)]
    return advance(mean, dt)

def inputs(t):
    tau_x = 0.1 if t < 0.2 else (-0.1 if t < 0.4 else 0.0)        # roll right side down, then stop the rotation
    return np.array([m * g, tau_x, 0.0, 0.0])

dt, t_end = 1e-3, 1.2
times = np.arange(0, t_end + dt / 2, dt)
state = (np.zeros(3), np.zeros(3), np.eye(3), np.zeros(3))
hist = [state]
for t in times[:-1]:
    state = rk4_step(state, inputs(t + 1e-9), dt)
    hist.append(state)
pos = np.array([s[0] for s in hist])
roll = np.array([Rot.from_matrix(s[2]).as_euler("xyz")[0] for s in hist])

fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.0))
ax[0].plot(times, np.degrees(roll)); ax[0].set_xlabel("t [s]"); ax[0].set_ylabel("roll [deg]")
ax[1].plot(times, pos[:, 1], label="y"); ax[1].plot(times, pos[:, 2], label="z"); ax[1].set_xlabel("t [s]")
ax[1].set_ylabel("position [m]"); ax[1].legend()
plt.tight_layout(); plt.show()
print(f"final roll {np.degrees(roll[-1]):.2f} deg, y {pos[-1, 1]:.3f} m, z {pos[-1, 2]:.3f} m")
assert pos[-1, 1] < -0.1 and pos[-1, 2] < 0          # drifts sideways and loses height
'''),

md(r"""
The torque is removed after 0.4 s and the vehicle keeps the roll angle it has reached: nothing restores it. With the thrust
still equal to $mg$ it accelerates sideways, towards $-y$, and sinks, because only $T\cos\phi$ now opposes gravity. Both effects
must be handled by feedback.
"""),

code(r'''
def draw(k):
    ax.clear()
    y, z, phi = pos[k, 1], pos[k, 2], roll[k]
    arm = abs(r[0, 1]) * np.array([np.cos(phi), np.sin(phi)])        # half span between left and right rotors
    ax.plot([y - arm[0], y + arm[0]], [z - arm[1], z + arm[1]], color="0.25", lw=5)
    up = np.array([-np.sin(phi), np.cos(phi)])
    ax.annotate("", xy=(y + 0.25 * up[0], z + 0.25 * up[1]), xytext=(y, z), arrowprops=dict(arrowstyle="-|>", color="tab:orange", lw=2))
    ax.plot(pos[:k + 1, 1], pos[:k + 1, 2], color="tab:blue", lw=1)
    ax.set_xlim(-1.4, 0.5); ax.set_ylim(-0.7, 0.45); ax.set_aspect("equal"); ax.set_xlabel("y [m]"); ax.set_ylabel("z [m]")
    ax.set_title(f"t = {times[k]:.2f} s, roll = {np.degrees(phi):.1f} deg")

fig, ax = plt.subplots(figsize=(7.0, 4.0))
animate(fig, draw, np.arange(0, len(times), 40), interval=80, gif="assets/23.2.1-roll-doublet.gif")
'''),

md(r"""
**Check against the real model.** The same rotor thrusts $f=A^{-1}u$ are now applied to the actuators of the Skydio X2 model.
MuJoCo applies each thrust at its rotor site with its drag moment and integrates the body itself. Air density and viscosity are
set to zero, because our equations have no drag.
"""),

code(r'''
model.opt.timestep, model.opt.integrator = dt, mujoco.mjtIntegrator.mjINT_RK4
model.opt.density = model.opt.viscosity = 0.0
data = mujoco.MjData(model)
start_com = np.array([0.0, 0.0, 1.0])
data.qpos[:3] = start_com - com                              # the free joint sits below the centre of mass
data.qpos[3] = 1.0
mujoco.mj_forward(model, data)
mj_pos = [data.xipos[bid] - start_com]
for t in times[:-1]:
    data.ctrl[:] = A_inv @ inputs(t + 1e-9)
    mujoco.mj_step(model, data)
    mujoco.mj_kinematics(model, data); mujoco.mj_comPos(model, data)
    mj_pos.append(data.xipos[bid] - start_com)
gap = np.max(np.linalg.norm(np.array(mj_pos) - pos, axis=1))
print(f"largest difference of the centre of mass over {t_end} s: {gap * 1000:.4f} mm")
assert gap < 1e-3
'''),

code(r'''
shots, titles = [], []
for k in (0, 400, 800, 1200):
    data.qpos[:3] = start_com + pos[k] - hist[k][2] @ com
    data.qpos[3:7] = Rot.from_matrix(hist[k][2]).as_quat(scalar_first=True)
    mujoco.mj_forward(model, data)
    shots.append(mju.render(model, data, width=420, height=300,
                            camera=dict(azimuth=0, elevation=-8, distance=1.5, lookat=(0, -0.27, 0.98))))
    titles.append(f"t = {times[k]:.1f} s, roll {np.degrees(roll[k]):.1f} deg")
filmstrip(shots, titles)
'''),

md(r"""
The two agree to a small fraction of a millimetre: the Newton–Euler model of Section 4 is the model of this vehicle in the
absence of air drag. The frames are seen from behind.

## 7. Worked examples

> **Example 23.2.1.1 — hover.** Each rotor carries $mg/4=1.325\times9.81/4=3.25$ N. With $f_{\max}=13$ N the
> thrust-to-weight ratio is $4f_{\max}/mg=4.00$.

> **Example 23.2.1.2 — a roll command.** Hover with $\tau_x=0.5$ N m. The rows of $A$ are orthogonal, so each rotor changes by
> $\pm\tau_x/(4\times0.18)=\pm0.694$ N: rotors 2 and 3 (left) rise to 3.94 N and rotors 1 and 4 fall to 2.56 N.

> **Example 23.2.1.3 — largest roll torque at hover thrust.** Rotors on one side rise and those on the other fall by $\delta$, with
> $\delta\le\min(f_{\max}-mg/4,\;mg/4)=3.25$ N. Then $\tau_x=4(0.18)\delta=2.34$ N m. Solving $J\dot\omega=\tau$ gives
> $\dot\omega_x=64.0$ rad/s² and also $\dot\omega_z=2.22$ rad/s²: the product of inertia $J_{xz}$ couples roll into yaw.

> **Example 23.2.1.4 — tilt for a horizontal acceleration.** To accelerate at $a=3$ m/s² without changing height, thrust must give
> $T\cos\theta=mg$ and $T\sin\theta=ma$. So $\theta=\operatorname{atan}(a/g)=17.0^\circ$ and $T=m\sqrt{g^2+a^2}=13.59$ N.
"""),

code(r'''
hover = m * g / 4
assert np.isclose(hover, 3.25, atol=0.005) and np.isclose(4 * f_max / (m * g), 4.00, atol=0.01)
f = A_inv @ [m * g, 0.5, 0, 0]
assert np.allclose(np.sort(f), [2.56, 2.56, 3.94, 3.94], atol=0.006) and f[1] > hover and f[2] > hover
delta = min(f_max - hover, hover)
tau_max = np.array([4 * 0.18 * delta, 0, 0])
acc = np.linalg.solve(J, tau_max)
assert np.isclose(tau_max[0], 2.34, atol=0.005) and np.isclose(acc[0], 64.0, atol=0.05) and np.isclose(acc[2], 2.22, atol=0.01)
assert np.isclose(np.degrees(np.arctan(3 / g)), 17.0, atol=0.05) and np.isclose(m * np.hypot(g, 3), 13.59, atol=0.01)
print("worked examples verified")
'''),

md(r"""
**A second real vehicle.** The Bitcraze Crazyflie 2 is a nano-quadrotor. Its model commands total thrust and three moments rather
than four rotors, and it has far less thrust margin.
"""),

code(r'''
cf, cf_data = robots.load_robot("crazyflie2")
cf_id = cf.body("cf2").id
m_cf, T_cf = float(cf.body_subtreemass[cf_id]), float(cf.actuator_ctrlrange[0, 1])
rows = [("mass [kg]", m, m_cf), ("J_xx [kg m^2]", J[0, 0], cf.body_inertia[cf_id][0]),
        ("largest total thrust [N]", 4 * f_max, T_cf), ("thrust-to-weight", 4 * f_max / (m * g), T_cf / (m_cf * g))]
table = "| Quantity | Skydio X2 | Crazyflie 2 |\\n|:--|--:|--:|\\n" + "\\n".join(f"| {n} | {a:.3g} | {b:.3g} |" for n, a, b in rows)
display(Markdown(table))
display(Markdown(robots.describe("crazyflie2")))
assert np.isclose(T_cf / (m_cf * g), 1.32, atol=0.01)
'''),

md(r"""
## 8. Common mistakes, summary and exercises

> **Common mistake.** Writing Euler's equation in the world frame with a constant inertia matrix. $J$ is constant only in the body
> frame; in the world frame it is $RJR^{\mathsf T}$.

> **Common mistake.** Mixing frame conventions. Aeronautics and the PX4 autopilot use forward–right–down body axes and
> north–east–down world axes; this notebook and ROS use forward–left–up and east–north–up. Signs of pitch, yaw and height differ.

> **Common mistake.** Ignoring rotor limits. A controller tuned without saturation can ask for negative thrust and lose attitude.

| Item | Result |
|:--|:--|
| rotor | $f=k_f\Omega^2$, $M=\kappa f$ |
| mixer | $(T,\tau)=Af$, invertible, orthogonal rows |
| translation | $m\dot v=TRe_3-mge_3$ |
| rotation | $J\dot\omega=\tau-\omega\times J\omega$, $\dot R=R[\omega]_\times$ |
| hover | $T=mg$, $\tau=0$ |
| near hover | $\ddot x=g\theta$, $\ddot y=-g\phi$, $\ddot z=\Delta T/m$ |

## Exercises

**23.2.1.1** A 0.5 kg quadrotor has $k_f=3\times10^{-6}$ N s². Find the hover speed of each rotor.

<details><summary>Answer</summary>

$\Omega=\sqrt{mg/(4k_f)}=\sqrt{0.5\times9.81/(1.2\times10^{-5})}=639.3$ rad/s, about 6105 rpm.
</details>

**23.2.1.2** For the X2, which rotors speed up for a positive yaw torque, and why?

<details><summary>Answer</summary>

Rotors 2 and 4. They spin clockwise, so their drag moment on the frame is anticlockwise, that is, positive about $\hat z_B$.
Their thrusts rise while those of rotors 1 and 3 fall by the same amount, leaving $T$, $\tau_x$ and $\tau_y$ unchanged.
</details>

**23.2.1.3** Compute the largest yaw torque of the X2 at hover thrust, and compare it with the largest roll torque.

<details><summary>Answer</summary>

$\tau_z=4\kappa\delta$ with $\delta=3.25$ N and $\kappa=0.0201$ m, so $\tau_z=0.261$ N m, against 2.34 N m in roll. Yaw
authority is about nine times smaller.
</details>

**23.2.1.4** At a bank angle of $30^\circ$ what thrust holds the height, and is it available?

<details><summary>Answer</summary>

$T=mg/\cos30^\circ=15.01$ N for the X2, below $4f_{\max}=52$ N, so it is available. The horizontal acceleration is $g\tan30^\circ=5.66$ m/s².
</details>

**23.2.1.5** Show that in free fall with zero torque and $J_{xx}=J_{yy}\ne J_{zz}$, the yaw rate $\omega_z$ is constant.

<details><summary>Answer</summary>

The third Euler equation is $J_{zz}\dot\omega_z=-(J_{yy}-J_{xx})\omega_x\omega_y+\tau_z$. With $J_{xx}=J_{yy}$ and $\tau_z=0$ the right
side vanishes.
</details>

**23.2.1.6** Add linear drag $-c\,v$ with $c=0.3$ N s/m to the translation equation. What steady speed results from a constant
tilt of $10^\circ$ at constant height?

<details><summary>Answer</summary>

Horizontal balance: $c\,v=mg\tan10^\circ$, so $v=1.325\times9.81\times0.1763/0.3=7.64$ m/s.
</details>
"""),

code(r'''
assert np.isclose(np.sqrt(0.5 * g / (4 * 3e-6)), 639.3, atol=0.1)
assert np.isclose(np.sqrt(0.5 * g / (4 * 3e-6)) * 60 / (2 * np.pi), 6105, atol=1)
assert (A_inv @ [0, 0, 0, 0.1] > 0).tolist() == [False, True, False, True]
tz = 4 * kappa * m * g / 4
assert np.isclose(tz, 0.261, atol=1e-3) and np.isclose(tau_max[0] / tz, 8.96, atol=0.01)
assert np.isclose(m * g / np.cos(np.radians(30)), 15.01, atol=0.01) and np.isclose(g * np.tan(np.radians(30)), 5.66, atol=0.01)
assert np.isclose(m * g * np.tan(np.radians(10)) / 0.3, 7.64, atol=0.01)
print("exercise answers verified")
'''),

md(r"""
## Further reading and lectures

* Models: Skydio X2 and Bitcraze Crazyflie 2 from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie).
* Mahony, Kumar and Corke (2012), the standard tutorial on multirotor modelling, estimation and control.
* Beard and McLain, *Small Unmanned Aircraft*; [course code](https://github.com/byu-magicc/mavsim_public).
* D. Mellinger and V. Kumar, *Minimum snap trajectory generation and control for quadrotors*, ICRA 2011, which uses this model and
  is the subject of Chapter 23.5.
* [WPI RBE595 course page](https://pear.wpi.edu/teaching/rbe595/fall2025.html): quadrotor dynamics, planning and visual-inertial
  odometry.
"""),

nav_for("23.2.1"),
]

if __name__ == "__main__":
    build(cells, PATH)
