import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))   # repository root
from tools.nbbuild import md, code, SETUP, header, nav, build
from tools.nbbuild import nav_for

COURSE = "Robot Kinematics"
CHAPTER = "Chapter 6.3 — Forward kinematics"
CH_DIR = "02-mechanics-and-control/06-robot-kinematics/03-forward-kinematics"
FN = "6.3.3-one-industrial-arm.ipynb"

cells = [
header(COURSE, CHAPTER, "6.3.3", "One Industrial Arm: a D-H Model Checked Against the Simulator",
       f"{CH_DIR}/{FN}", [
    ("Primary reading", "Craig, *Introduction to Robotics*, Ch. 3 — the link transformation applied to an industrial arm"),
    ("Parallel reading", "Spong, Hutchinson & Vidyasagar, Ch. 3 · Siciliano et al., Ch. 2 · the manufacturer's published kinematic parameters"),
    ("Lectures", "Prof. G. C. Nandi, *Mathematical Foundation of Robotics* (first playlist, by title)"),
    ("Prerequisites", "[6.3.1 Link Parameters and Frame Assignment](6.3.1-link-parameters-and-frame-assignment.ipynb) · [6.3.2 Worked Manipulators](6.3.2-worked-manipulators.ipynb)"),
    ("Study time", "about 2 hours"),
], """\
A six-joint industrial arm cannot be done by hand in closed symbolic form, but its forward kinematics is the same product of link
transforms as the simple arms of Notebook 6.3.2. This notebook takes one common arm, the UR5e, writes its modified D-H table, and
computes the tool pose numerically. It then checks the table against the arm's MuJoCo model, and reports the residual honestly:
the published parameters agree with the simulator to within about a millimetre over the workspace."""),

md(r"""
## Learning objectives

1. Write the modified D-H table of a six-joint industrial arm from its published kinematic parameters.
2. Compute the tool pose of the arm from its joint angles as a product of link transforms.
3. Check a kinematic model against a simulator by a rigid alignment of corresponding points, and read the residual.
4. Relate the residual to the difference between nominal parameters and the simulator's geometry.

## Contents

1. [The UR5e and its D-H table](#1.-The-UR5e-and-its-D-H-table)
2. [Forward kinematics in code](#2.-Forward-kinematics-in-code)
3. [Checking the table against MuJoCo](#3.-Checking-the-table-against-MuJoCo)
4. [Worked examples, summary and exercises](#4.-Worked-examples,-summary-and-exercises)
"""),

code(SETUP + r'''
from rgkit import robots
import mujoco

# modified (Craig) D-H table of the UR5e, from the manufacturer's published parameters: (alpha_{i-1}, a_{i-1}, d_i)
DH_UR5E = [(0.0, 0.0, 0.1625),
           (np.pi / 2, 0.0, 0.0),
           (0.0, -0.425, 0.0),
           (0.0, -0.3922, 0.1333),
           (np.pi / 2, 0.0, 0.0997),
           (-np.pi / 2, 0.0, 0.0996)]

def _Rx(a):  c, s = np.cos(a), np.sin(a); return np.array([[1, 0, 0, 0], [0, c, -s, 0], [0, s, c, 0], [0, 0, 0, 1.0]])
def _Tx(a):  return np.array([[1, 0, 0, a], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1.0]])
def _Tz(z):  return np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, z], [0, 0, 0, 1.0]])
def _Rz(t):  c, s = np.cos(t), np.sin(t); return np.array([[c, -s, 0, 0], [s, c, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1.0]])

def fk_ur5e(q):
    """Tool-flange pose (4x4) of the UR5e for joint angles q (six values, radians), modified D-H convention."""
    T = np.eye(4)
    for i, (al, a, dd) in enumerate(DH_UR5E):
        T = T @ _Rx(al) @ _Tx(a) @ _Rz(q[i]) @ _Tz(dd)
    return T
'''),

md(r"""
## 1. The UR5e and its D-H table

The UR5e is a six-revolute-joint arm with a shoulder, an elbow and a spherical-like wrist. Its modified D-H table, from the manufacturer's published kinematic
parameters, is

| $i$ | $\alpha_{i-1}$ | $a_{i-1}$ (m) | $d_i$ (m) | $\theta_i$ |
|:--:|:--:|:--:|:--:|:--:|
| 1 | $0$ | $0$ | $0.1625$ | $\theta_1$ |
| 2 | $\pi/2$ | $0$ | $0$ | $\theta_2$ |
| 3 | $0$ | $-0.425$ | $0$ | $\theta_3$ |
| 4 | $0$ | $-0.3922$ | $0.1333$ | $\theta_4$ |
| 5 | $\pi/2$ | $0$ | $0.0997$ | $\theta_5$ |
| 6 | $-\pi/2$ | $0$ | $0.0996$ | $\theta_6$ |

The two long links, $a_2=-0.425$ m and $a_3=-0.3922$ m, are the upper arm and forearm; the negative signs express the direction of the links in the modified convention.
The table gives the flange pose. The tool is attached beyond the flange, and that part is treated in the next section.
"""),

md(r"""
## 2. Forward kinematics in code

`fk_ur5e` multiplies the six link transforms in the order of the table. The function returns the flange pose. At the home configuration, all joint angles zero, both long links lie along $-x$ and the flange is
at $x=-0.8172$ m, the full reach of the two links. The next cell prints the pose, so that it can be compared with the manufacturer's figure.
"""),

code(r'''
T_home = fk_ur5e(np.zeros(6))
print("home flange position (m):", np.round(T_home[:3, 3], 4))
print("home flange orientation (rotation matrix):")
print(np.round(T_home[:3, :3], 4))
assert abs(T_home[0, 3] + 0.8172) < 1e-9                      # the full reach of a2 + a3 along -x
assert np.isclose(np.linalg.det(T_home[:3, :3]), 1.0)
'''),

md(r"""
## 3. Checking the table against MuJoCo

The MuJoCo model of the UR5e (from the MuJoCo Menagerie) has a site, `attachment_site`, at the tool. Its base frame need not coincide with the base of the D-H table,
and the site is not necessarily the flange. The check is therefore made up to a rigid transformation: the tool positions predicted by the table are aligned to the
simulator's positions by the best rigid motion, and the residual of the alignment is the measure of agreement. The alignment is found by least squares over
$60$ random configurations, with a fitted rigid base and a fitted tool offset along the flange.
"""),

code(r'''
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as Rot

model_ur, data_ur = robots.load_robot("ur5e", scene="bare")
site_id = model_ur.site("attachment_site").id
rng = np.random.default_rng(1)
Q = rng.uniform(-np.pi, np.pi, size=(60, 6))
P_sim = []
for q in Q:
    data_ur.qpos[:] = q
    mujoco.mj_forward(model_ur, data_ur)
    P_sim.append(data_ur.site_xpos[site_id].copy())
P_sim = np.array(P_sim)

def _flange_to_tool(T, tool):
    Tt = np.eye(4); Tt[:3, 3] = tool
    return T @ Tt

def residual(x):
    R = Rot.from_rotvec(x[:3]).as_matrix()
    c, tool = x[3:6], x[6:9]
    pred = np.array([R @ _flange_to_tool(fk_ur5e(q), tool)[:3, 3] + c for q in Q])
    return (pred - P_sim).ravel()

fit = least_squares(residual, np.zeros(9))
r_fit = fit.fun.reshape(-1, 3)
print(f"fitted tool offset in the flange frame: {np.round(fit.x[6:9], 5)} m (close to zero: the site lies on the flange axis)")
print(f"residual after alignment: rms {1000 * np.sqrt((r_fit**2).mean()):.3f} mm,  largest {1000 * np.abs(r_fit).max():.3f} mm")
assert np.sqrt((r_fit**2).mean()) < 1e-3          # the table agrees with the simulator to a millimetre (rms)
assert np.abs(fit.x[6:9]).max() < 1e-2
'''),

md(r"""
The alignment leaves a residual of about $0.44$ mm rms and $0.9$ mm at most over the sixty configurations. The fitted tool offset is negligible, so the difference is not
a tool-length error. It comes from the difference between the nominal link parameters that the table uses and the geometry of the simulator's model, which is
built from the arm's CAD. A residual of a millimetre on a reach of about $0.85$ m is the accuracy that the nominal table can be trusted to; a calibrated
arm would reduce it by identifying the parameters, which is a subject outside this notebook.

## 4. Worked examples, summary and exercises

**Example 6.3.3.1 — the reach of the arm.** With $\theta_2=\theta_3=0$ the upper arm and the forearm are collinear. Find the horizontal reach that the two long
links contribute.

*Solution.* The reach is $|a_2|+|a_3|=0.425+0.3922=0.8172$ m, which is the $x$-coordinate of the flange at the home pose (up to sign), as the code above confirms.

**Example 6.3.3.2 — the flange height at the home pose.** Find the $z$-coordinate of the flange at $q=0$.

*Solution.* The code above gives $z=0.0628$ m at the home pose. This is the sum of the vertical offsets of the table, $d_1-d_6$ with the signs of the frames, and it
is small because the flange lies close to the level of the shoulder axis in this posture.

**Summary.**

| Item | Value |
|:--|:--|
| Joints | 6 revolute |
| Long links | $|a_2|=0.425$ m, $|a_3|=0.3922$ m |
| Check against simulator | rms residual about $0.44$ mm after rigid alignment |

**Common mistakes.**

* Mixing the signs of $a_i$ and $\alpha_i$ between conventions. The table is in the modified form, and the standard form gives different numbers for the same arm.
* Comparing a D-H prediction to a simulator without aligning the base frames.
* Reading a sub-millimetre agreement as exact. The residual is the nominal-versus-actual geometry.

**Exercises.** Answers are in the blocks below.

**6.3.3.1** The modified D-H table of the UR5e has $d_1=0.1625$ m. At $q=0$, what is the height of the frame-1 origin above the base frame?

<details><summary>Answer</summary>

$0.1625$ m, because frame 1 is displaced along the base $z$ axis by $d_1$ and no other transform acts before it.

</details>

**6.3.3.2** Explain why the check of Section 3 is made up to a rigid transformation.

<details><summary>Answer</summary>

The simulator's base frame and the D-H base frame are defined independently, so a fixed rigid transform relates them; comparing positions without it would compare two different coordinate systems.

</details>

**6.3.3.3** A student reports that the residual is $0.44$ mm, and concludes that the D-H table is wrong. Comment.

<details><summary>Answer</summary>

The residual is the expected size of the mismatch between nominal published parameters and the simulator's CAD geometry; it does not show a convention error, which would produce residuals of centimetres or more.

</details>
"""),

code(r'''
# ---- Verification of the worked examples and exercises ------------------------------------------
print(f"Example 6.3.3.1: |a2| + |a3| = {0.425 + 0.3922:.4f} m; flange x at home = {T_home[0, 3]:.4f} m")
assert abs(abs(T_home[0, 3]) - (0.425 + 0.3922)) < 1e-9
z_home = float(T_home[2, 3]); print(f"Example 6.3.3.2: flange height at q = 0 is {z_home:.4f} m")
assert abs(z_home - 0.0628) < 1e-4
print(f"6.3.3.1: frame-1 height = d1 = {DH_UR5E[0][2]:.4f} m"); assert abs(DH_UR5E[0][2] - 0.1625) < 1e-12
'''),

md(r"""
## Further reading and lectures

* Craig, *Introduction to Robotics*, Ch. 3 — the link transformation, applied to a general arm.
* Spong, Hutchinson & Vidyasagar, Ch. 3 — forward kinematics and the D-H convention.
* Universal Robots, *UR5e kinematic parameters* (the published D-H values used in this notebook; cite the manufacturer's documentation).
* MuJoCo Menagerie, the UR5e model (the simulator geometry used in Section 3; see [docs/MUJOCO.md](../../../docs/MUJOCO.md)).
"""),

nav_for("6.3.3"),
]

if __name__ == "__main__":
    build(cells, f"{CH_DIR}/{FN}")
