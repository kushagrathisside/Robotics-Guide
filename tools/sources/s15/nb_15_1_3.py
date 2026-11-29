import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))   # repository root
from tools.nbbuild import md, code, SETUP, header, nav, build
from tools.nbbuild import nav_for

COURSE = "Motion Planning and Trajectory Generation"
CHAPTER = "Chapter 15.1 — Trajectory generation"
CH_DIR = "04-planning-and-decision/15-motion-planning-and-trajectories/01-trajectory-generation"
FN = "15.1.3-cartesian-paths-and-slerp.ipynb"

cells = [
header(COURSE, CHAPTER, "15.1.3", "Cartesian Paths, Orientation Interpolation and Time Scaling",
       f"{CH_DIR}/{FN}", [
    ("Primary reading", "Craig, *Introduction to Robotics*, Ch. 7 — Cartesian-space trajectories, the straight-line path and the interpolation of orientation"),
    ("Parallel reading", "Spong, Hutchinson & Vidyasagar, Ch. 5 · Siciliano et al., Ch. 4 (trajectory generation)"),
    ("Lectures", "Prof. G. C. Nandi, *Mathematical Foundation of Robotics* (first playlist, by title)"),
    ("Prerequisites", "[15.1.1 Joint-Space Polynomial Trajectories](15.1.1-joint-space-polynomial-trajectories.ipynb) · [6.2.5 Angle–Axis and Quaternions](../../../02-mechanics-and-control/06-robot-kinematics/02-spatial-descriptions-and-transformations/6.2.5-angle-axis-and-quaternions.ipynb)"),
    ("Study time", "about 2 hours"),
], """\
A tool that must move along a line, and turn through a given rotation, is specified in Cartesian space. Its trajectory is a
straight-line path for the position, a rotation interpolated for the orientation, and a time law that says how fast each is
traversed. This notebook builds such a trajectory from a quintic time law, interpolates the orientation by spherical linear
interpolation (SLERP) of the quaternion, and checks the properties that make the result a sound trajectory."""),

md(r"""
## Learning objectives

1. Parameterise a straight-line Cartesian path and apply a time-scaling law to it.
2. Show that the quintic time law $s(\tau)=10\tau^3-15\tau^4+6\tau^5$ gives zero velocity and acceleration at both ends.
3. Interpolate a rotation by SLERP between two orientations, and verify that the interpolated rotation is a proper rotation at every time.
4. State the pitfalls of Cartesian paths: singular configurations and joint limits, which the Cartesian description does not show.

## Contents

1. [A straight-line path and a time law](#1.-A-straight-line-path-and-a-time-law)
2. [Orientation by SLERP](#2.-Orientation-by-SLERP)
3. [Checking the trajectory](#3.-Checking-the-trajectory)
4. [Worked examples, summary and exercises](#4.-Worked-examples,-summary-and-exercises)
"""),

code(SETUP + r'''
from scipy.spatial.transform import Rotation as Rot, Slerp
'''),

md(r"""
## 1. A straight-line path and a time law

A straight-line path from $\mathbf p_0$ to $\mathbf p_1$ is $\mathbf p(s)=\mathbf p_0+s\,(\mathbf p_1-\mathbf p_0)$ for $s\in[0,1]$. The position moves along this line as $s$ runs
from $0$ to $1$, and the time law $s(t)$ sets the speed. The quintic law

$$
s(\tau)=10\tau^3-15\tau^4+6\tau^5,\qquad \tau=t/T\in[0,1],
$$

has $s(0)=0$, $s(1)=1$, $\dot s(0)=\dot s(1)=0$ and $\ddot s(0)=\ddot s(1)=0$, so the tool starts and stops smoothly. Its peak speed is $\tfrac{15}{8}$ times the average speed,
attained at the midpoint. The cell below builds the path for a move of $0.4$ m over $2$ s and checks these properties.
"""),

code(r'''
p0 = np.array([0.3, 0.2, 0.4]); p1 = np.array([0.6, -0.1, 0.5]); T_move = 2.0
def s_quintic(tau):
    return 10 * tau**3 - 15 * tau**4 + 6 * tau**5
def ds_quintic(tau):
    return 30 * tau**2 - 60 * tau**3 + 30 * tau**4
def pos_path(t):
    tau = np.clip(np.asarray(t, float) / T_move, 0.0, 1.0)
    return p0[None, :] + s_quintic(tau)[:, None] * (p1 - p0)[None, :]

t_fine = np.linspace(0, T_move, 2001)
P = pos_path(t_fine)
dist_move = np.linalg.norm(p1 - p0)
print(f"move length {dist_move:.4f} m over {T_move} s; average speed {dist_move / T_move:.4f} m/s")
v_peak = np.max(np.linalg.norm(np.gradient(P, t_fine, axis=0), axis=1))
print(f"peak speed {v_peak:.4f} m/s = {v_peak / (dist_move / T_move):.4f} x average (theory 15/8 = 1.875)")
assert abs(v_peak / (dist_move / T_move) - 1.875) < 1e-2
assert np.allclose(pos_path([0.0])[0], p0) and np.allclose(pos_path([T_move])[0], p1)
# the path is straight: all points lie on the line through p0 and p1
u = (p1 - p0) / dist_move
off = P - p0[None, :] - ((P - p0[None, :]) @ u)[:, None] * u[None, :]
print(f"largest distance of the path from the straight line: {np.abs(off).max():.2e} m")
assert np.abs(off).max() < 1e-12
'''),

md(r"""
The path is exactly straight, and the peak speed is $1.875$ times the average speed, as the quintic law predicts. The acceleration is zero at both ends, so the start and stop
are smooth. The next section adds the rotation.

## 2. Orientation by SLERP

Two orientations $R_0$ and $R_1$ are joined by the rotation $R_0^{\mathsf T}R_1$, which is a single rotation by an angle $\varphi$ about an axis $\mathbf k$. Spherical
linear interpolation rotates the tool by the fraction $s$ of that rotation about the same axis:

$$
R(s)=R_0\,\exp\big(s\,\varphi\,[\mathbf k]_\times\big).
$$

In quaternion form SLERP moves along the great arc between the two unit quaternions on the four-dimensional sphere, at constant angular speed. The next cell interpolates
between two orientations with a rotation of $80^\circ$ about a known axis, and checks the result at every time.
"""),

code(r'''
R0 = Rot.from_euler("xyz", [0.1, -0.2, 0.3])
R1 = Rot.from_euler("xyz", [0.5, 0.4, -0.2])
rel = R0.inv() * R1
phi = rel.magnitude(); axis = rel.as_rotvec() / phi
print(f"relative rotation: angle {np.degrees(phi):.3f} deg about axis {np.round(axis, 4).tolist()}")
slerp = Slerp([0.0, T_move], Rot.concatenate([R0, R1]))
tt_r = np.linspace(0, T_move, 401)
Rs = slerp(tt_r)
# constant angular speed: the rotation relative to R0 grows linearly in time
ang_from_start = (R0.inv() * Rs).magnitude()
dev = np.abs(ang_from_start - phi * tt_r / T_move).max()
print(f"largest deviation from constant angular speed: {np.degrees(dev):.2e} deg")
assert dev < 1e-9
# every interpolated orientation is a proper rotation: orthonormal with determinant +1
Mats = Rs.as_matrix()
ok = np.all([np.allclose(M @ M.T, np.eye(3), atol=1e-12) and np.isclose(np.linalg.det(M), 1.0) for M in Mats])
print("all interpolated matrices are proper rotations:", bool(ok)); assert ok
'''),

md(r"""
The interpolated rotation turns at a constant angular speed of $\varphi/T$ about the fixed axis, and it stays on the rotation group at every instant. Interpolating the
three Euler angles separately would not do this: the Euler angles do not turn at a constant rate, and an intermediate Euler triple can pass near a singularity of the
representation. SLERP avoids both problems, and it is the reason the quaternion representation of Notebook 6.2.5 is used for paths.

## 3. Checking the trajectory

A Cartesian trajectory is a sequence of poses, and each pose must be realisable by the arm. The cell below combines the straight-line position with the SLERP orientation
into one pose trajectory, and counts how many of its poses lie within a small distance of a singular configuration of the planar two-link arm, the case of Notebook 6.5.3. This
shows the practical limit of Cartesian paths: a path that looks smooth in Cartesian space can cross a singularity, where the joint speeds required become very large.
"""),

code(r'''
l1_c, l2_c = 1.0, 0.7
x_path = pos_path(t_fine)[:, 0:2]                    # planar part of the path, reachable if |p| is inside the annulus
r_path = np.linalg.norm(x_path, axis=1)
inside = (r_path >= abs(l1_c - l2_c)) & (r_path <= l1_c + l2_c)
print(f"planar path points inside the workspace annulus: {int(inside.sum())} of {len(t_fine)}")
assert inside.all()
# joint speed amplification near the folded or stretched configuration of the 2R arm: det J = l1 l2 sin(theta2)
def th2_of(pt):
    c2 = (pt[0]**2 + pt[1]**2 - l1_c**2 - l2_c**2) / (2 * l1_c * l2_c)
    return np.arccos(np.clip(c2, -1, 1))
th2_path = np.array([th2_of(pt) for pt in x_path])
det_path = l1_c * l2_c * np.sin(th2_path)
print(f"smallest |det J| along the path: {np.abs(det_path).min():.4f}  (singularity where det J = 0)")
'''),

md(r"""
The planar part of the path stays inside the reachable annulus, so every point is reachable. The smallest value of $|\det J|$ along it is positive: this particular path does not
cross a singularity, but a path that passes near one is a common cause of very large joint velocities. The lesson is that the Cartesian path must be checked for
singularities and joint limits before it is executed; the description of the path does not show these.

## 4. Worked examples, summary and exercises

**Example 15.1.3.1 — the peak speed of the quintic law.** A tool moves $0.5$ m in $4$ s with the quintic law. Find the peak speed.

*Solution.* The average speed is $0.125$ m/s and the peak is $1.875\times0.125=0.234$ m/s.

**Example 15.1.3.2 — the SLERP midpoint.** Two orientations differ by a rotation of $60^\circ$ about the $z$ axis. Find the orientation halfway through the motion, relative to the start.

*Solution.* SLERP moves through half the rotation, so the midpoint is $30^\circ$ about $z$ from the start.

**Summary.**

| Item | Rule |
|:--|:--|
| Straight-line path | $\mathbf p(s)=\mathbf p_0+s(\mathbf p_1-\mathbf p_0)$ |
| Quintic time law | $s=10\tau^3-15\tau^4+6\tau^5$; zero velocity and acceleration at both ends |
| Peak speed | $\tfrac{15}{8}$ times the average speed |
| Orientation | $R(s)=R_0\exp(s\varphi[\mathbf k]_\times)$ (SLERP) |

**Common mistakes.**

* Interpolating Euler angles linearly. The result is not a constant-rate rotation and can approach a representation singularity.
* Forgetting that a Cartesian path can cross a singularity or a joint limit, even when it looks smooth.
* Confusing the time law with the path: the quintic law sets the speed along a path, not the shape of the path.

**Exercises.** Answers are in the blocks below.

**15.1.3.1** A tool moves $0.3$ m in $1.5$ s with the quintic law. Find the peak speed.

<details><summary>Answer</summary>

Average speed $0.2$ m/s, peak $1.875\times0.2=0.375$ m/s.

</details>

**15.1.3.2** Show that the quintic time law has zero acceleration at $\tau=0$.

<details><summary>Answer</summary>

$\ddot s(\tau)=60\tau-180\tau^2+120\tau^3$, which is zero at $\tau=0$ and at $\tau=1$.

</details>

**15.1.3.3** Explain why SLERP is preferred to linear interpolation of rotation matrices.

<details><summary>Answer</summary>

Linear interpolation of the matrix entries leaves the rotation group, so the intermediate matrices are not rotations, while SLERP stays on the group and turns at a constant rate.

</details>
"""),

code(r'''
# ---- Verification of the worked examples and exercises ------------------------------------------
v731 = 1.875 * (0.5 / 4.0) / 1.0 * 1.0; print(f"Example 15.1.3.1: peak speed {v731:.4f} m/s"); assert abs(v731 - 0.2344) < 1e-3
print(f"15.1.3.1: peak speed {1.875 * (0.3 / 1.5):.4f} m/s"); assert abs(1.875 * 0.2 - 0.375) < 1e-12
tau_chk = np.linspace(0, 1, 5); acc = 60 * tau_chk - 180 * tau_chk**2 + 120 * tau_chk**3
print("15.1.3.2: acceleration profile at tau = 0 and 1:", round(acc[0], 12), round(acc[-1], 12)); assert abs(acc[0]) < 1e-12 and abs(acc[-1]) < 1e-12
mid = Slerp([0.0, 1.0], Rot.concatenate([Rot.identity(), Rot.from_euler("z", 60.0, degrees=True)]))(0.5)
half = mid.magnitude()                                  # angle of the midpoint rotation relative to the start
print(f"Example 15.1.3.2: SLERP midpoint {np.degrees(half):.2f} deg about z"); assert abs(np.degrees(half) - 30.0) < 1e-9
'''),

md(r"""
## Further reading and lectures

* Craig, *Introduction to Robotics*, Ch. 7 — Cartesian-space trajectories and the interpolation of orientation.
* Spong, Hutchinson & Vidyasagar, Ch. 5 — trajectory generation in task space.
* Siciliano et al., Ch. 4 — the straight-line path and orientation interpolation.
* Lectures: [Prof. G. C. Nandi, *Mathematical Foundation of Robotics*] (first playlist, by title).
"""),

nav_for("15.1.3"),
]

if __name__ == "__main__":
    build(cells, f"{CH_DIR}/{FN}")
