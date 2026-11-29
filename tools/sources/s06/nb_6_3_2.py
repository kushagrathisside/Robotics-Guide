import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))   # repository root
from tools.nbbuild import md, code, SETUP, header, nav, build
from tools.nbbuild import nav_for

COURSE = "Robot Kinematics"
CHAPTER = "Chapter 6.3 — Forward kinematics"
CH_DIR = "02-mechanics-and-control/06-robot-kinematics/03-forward-kinematics"
FN = "6.3.2-worked-manipulators.ipynb"

cells = [
header(COURSE, CHAPTER, "6.3.2", "Worked Manipulators: Symbolic Forward Kinematics",
       f"{CH_DIR}/{FN}", [
    ("Primary reading", "Craig, *Introduction to Robotics*, Ch. 3 — the examples of the link transformation for planar and articulated arms"),
    ("Parallel reading", "Spong, Hutchinson & Vidyasagar, Ch. 3 · Siciliano et al., Ch. 2"),
    ("Lectures", "Prof. G. C. Nandi, *Mathematical Foundation of Robotics* (first playlist, by title)"),
    ("Prerequisites", "[6.3.1 Link Parameters and Frame Assignment](6.3.1-link-parameters-and-frame-assignment.ipynb) · [6.2.3 Homogeneous Transformations](../02-spatial-descriptions-and-transformations/6.2.3-homogeneous-transformations.ipynb)"),
    ("Study time", "about 2 hours"),
], """\
With the link transform of Notebook 6.3.1 in hand, forward kinematics is a product of matrices. For simple arms the product can be
carried out symbolically, and the result is a formula in the joint angles that a student can read, differentiate and check. This
notebook does that for two standard arms: the planar two-link arm, and the SCARA arm, which combines two planar joints with a
prismatic joint. Each symbolic result is checked against the numerical product of the transforms."""),

md(r"""
## Learning objectives

1. Write the modified Denavit–Hartenberg link transform $A_i={\rm Rot}_x(\alpha_{i-1})\,{\rm Trans}_x(a_{i-1})\,{\rm Rot}_z(\theta_i)\,{\rm Trans}_z(d_i)$ and build it in code.
2. Derive the symbolic forward kinematics of a planar two-link arm and of a SCARA arm.
3. Verify a symbolic result against the numerical product of the link transforms.
4. Read the end-effector position and orientation off the symbolic result, and state the workspace of the planar arm.

## Contents

1. [The link transform in code](#1.-The-link-transform-in-code)
2. [The planar two-link arm](#2.-The-planar-two-link-arm)
3. [The SCARA arm](#3.-The-SCARA-arm)
4. [Worked examples, summary and exercises](#4.-Worked-examples,-summary-and-exercises)
"""),

code(SETUP + r'''
import sympy as sp
th1, th2, th3, th4, d3s, l1s, l2s = sp.symbols("theta_1 theta_2 theta_3 theta_4 d_3 l_1 l_2", real=True)

def Rot_x(a):  return sp.Matrix([[1, 0, 0, 0], [0, sp.cos(a), -sp.sin(a), 0], [0, sp.sin(a), sp.cos(a), 0], [0, 0, 0, 1]])
def Rot_z(t):  return sp.Matrix([[sp.cos(t), -sp.sin(t), 0, 0], [sp.sin(t), sp.cos(t), 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
def Trans_x(a): return sp.Matrix([[1, 0, 0, a], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
def Trans_z(d): return sp.Matrix([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, d], [0, 0, 0, 1]])

def A_mod(alpha_prev, a_prev, theta, d):
    """Modified (Craig) D-H link transform."""
    return Rot_x(alpha_prev) * Trans_x(a_prev) * Rot_z(theta) * Trans_z(d)

def numeric(M, subs):
    return np.array(M.subs(subs).evalf(), dtype=float)
'''),

md(r"""
## 1. The link transform in code

The function `A_mod` implements the modified D-H transform of Notebook 6.3.1. Its four arguments are the twist $\alpha_{i-1}$ and the length $a_{i-1}$ of the previous link,
and the joint angle $\theta_i$ and offset $d_i$ of the joint. Every symbolic result below is produced by multiplying these matrices, so the formulas inherit the
convention exactly.
"""),

md(r"""
## 2. The planar two-link arm

Two revolute joints with axes parallel to $z$ move the tool in the plane. The D-H table, with the modified convention, is

| $i$ | $\alpha_{i-1}$ | $a_{i-1}$ | $d_i$ | $\theta_i$ |
|:--:|:--:|:--:|:--:|:--:|
| 1 | $0$ | $0$ | $0$ | $\theta_1$ |
| 2 | $0$ | $l_1$ | $0$ | $\theta_2$ |
| 3 (tool) | $0$ | $l_2$ | $0$ | $0$ |

The product $T=A_1A_2A_3$ gives the position $x=l_1\cos\theta_1+l_2\cos(\theta_1+\theta_2)$, $y=l_1\sin\theta_1+l_2\sin(\theta_1+\theta_2)$, and orientation
$\theta_1+\theta_2$ about $z$. The next cell derives these symbolically and checks them numerically at a configuration.
"""),

code(r'''
T_2r = sp.simplify(A_mod(0, 0, th1, 0) * A_mod(0, l1s, th2, 0) * A_mod(0, l2s, 0, 0))
p_2r = sp.simplify(T_2r[:3, 3])
print("position of the tool (symbolic):")
display(sp.Matrix(p_2r))
R_2r = sp.simplify(T_2r[:2, :2])
print("rotation about z (symbolic):", sp.simplify(sp.atan2(R_2r[1, 0], R_2r[0, 0])))
assert sp.simplify(p_2r[0] - (l1s * sp.cos(th1) + l2s * sp.cos(th1 + th2))) == 0
assert sp.simplify(p_2r[1] - (l1s * sp.sin(th1) + l2s * sp.sin(th1 + th2))) == 0
subs_2r = {th1: 0.4, th2: 0.9, l1s: 1.0, l2s: 0.7}
T_num = np.eye(4)
for M in [A_mod(0, 0, 0.4, 0), A_mod(0, 1.0, 0.9, 0), A_mod(0, 0.7, 0, 0)]:
    T_num = T_num @ numeric(M, subs_2r)
x_chk = 1.0 * np.cos(0.4) + 0.7 * np.cos(1.3); y_chk = 1.0 * np.sin(0.4) + 0.7 * np.sin(1.3)
print(f"numerical product: ({T_num[0, 3]:.6f}, {T_num[1, 3]:.6f});  closed form: ({x_chk:.6f}, {y_chk:.6f})")
assert abs(T_num[0, 3] - x_chk) < 1e-12 and abs(T_num[1, 3] - y_chk) < 1e-12
'''),

md(r"""
The symbolic and numerical products agree to machine precision. The planar arm reaches the annulus $|l_1-l_2|\le\lVert p\rVert\le l_1+l_2$ in its plane; its orientation
is set by the sum of the joint angles, so a planar two-link arm cannot set the orientation of the tool independently of its position.

## 3. The SCARA arm

The SCARA (Selective Compliance Assembly Robot Arm) combines two planar revolute joints with a vertical prismatic joint and a final rotation about the vertical axis.
Its D-H table, with the modified convention, is

| $i$ | $\alpha_{i-1}$ | $a_{i-1}$ | $d_i$ | $\theta_i$ |
|:--:|:--:|:--:|:--:|:--:|
| 1 | $0$ | $0$ | $0$ | $\theta_1$ |
| 2 | $0$ | $l_1$ | $0$ | $\theta_2$ |
| 3 | $0$ | $l_2$ | $d_3$ | $0$ |
| 4 (tool) | $0$ | $0$ | $0$ | $\theta_4$ |

The position is the planar position of the two-link arm, and the height is $d_3$ (the prismatic joint translates the tool along $+z$). The orientation is a rotation of
$\theta_1+\theta_2+\theta_4$ about $z$. The cell derives the symbolic expressions, checks them, and states the workspace.
"""),

code(r'''
T_scara = sp.simplify(A_mod(0, 0, th1, 0) * A_mod(0, l1s, th2, 0) * A_mod(0, l2s, 0, d3s) * A_mod(0, 0, th4, 0))
p_sc = sp.simplify(T_scara[:3, 3])
print("position of the SCARA tool:")
display(sp.Matrix(p_sc))
yaw = sp.simplify(sp.atan2(T_scara[1, 0], T_scara[0, 0]))
print("orientation about z (symbolic):", yaw)
assert sp.simplify(p_sc[2] - d3s) == 0                             # z = +d3 in this convention
subs_sc = {th1: 0.3, th2: -0.5, th4: 0.2, d3s: 0.15, l1s: 0.5, l2s: 0.4}
T_sc_num = np.eye(4)
for M in [A_mod(0, 0, 0.3, 0), A_mod(0, 0.5, -0.5, 0), A_mod(0, 0.4, 0, 0.15), A_mod(0, 0, 0.2, 0)]:
    T_sc_num = T_sc_num @ numeric(M, subs_sc)
x_sc = 0.5 * np.cos(0.3) + 0.4 * np.cos(-0.2); y_sc = 0.5 * np.sin(0.3) + 0.4 * np.sin(-0.2)
print(f"numerical: ({T_sc_num[0,3]:.6f}, {T_sc_num[1,3]:.6f}, {T_sc_num[2,3]:.6f});  closed form: ({x_sc:.6f}, {y_sc:.6f}, {0.15:.6f})")
assert abs(T_sc_num[0, 3] - x_sc) < 1e-12 and abs(T_sc_num[1, 3] - y_sc) < 1e-12 and abs(T_sc_num[2, 3] - 0.15) < 1e-12
'''),

md(r"""
The SCARA position is the planar arm position in the horizontal plane, with the height set by the prismatic joint alone. This separation is the reason SCARA
robots are used for insertion along a vertical axis: the vertical motion is decoupled from the horizontal one. The orientation check confirms that the tool
rotates about $z$ by the sum of the three revolute angles.

## 4. Worked examples, summary and exercises

**Example 6.3.2.1 — the planar arm at a right angle.** For $l_1=l_2=1$ and $\theta_1=\pi/2$, $\theta_2=-\pi/2$, find the tool position.

*Solution.* $x=\cos(\pi/2)+\cos(0)=1$, $y=\sin(\pi/2)+\sin(0)=1$. The tool is at $(1,1)$.

**Example 6.3.2.2 — the SCARA height.** A SCARA arm has $d_3=0.2$ m. Find the height of the tool.

*Solution.* $z=d_3=0.2$ m, independent of $\theta_1$, $\theta_2$ and $\theta_4$.

**Summary.**

| Arm | Position | Orientation about $z$ | Degrees of freedom |
|:--|:--|:--|:--|
| Planar 2R | $(l_1c_1+l_2c_{12},\ l_1s_1+l_2s_{12})$ | $\theta_1+\theta_2$ | 2 |
| SCARA | planar position as for 2R, $z=d_3$ | $\theta_1+\theta_2+\theta_4$ | 4 |

**Common mistakes.**

* Taking the link lengths from the wrong row of the D-H table; the length $a_{i-1}$ belongs to the transform of the link before joint $i$.
* Writing the SCARA height with the wrong sign: with this convention a positive $d_3$ moves the tool in the positive $z$ direction.
* Assuming the orientation of a planar arm is free. It is determined by the sum of the joint angles.

**Exercises.** Answers are in the blocks below.

**6.3.2.1** For the planar 2R arm with $l_1=0.8$ m and $l_2=0.5$ m, find the tool position at $\theta_1=0$, $\theta_2=\pi/2$.

<details><summary>Answer</summary>

$x=0.8+0=0.8$ m, $y=0+0.5=0.5$ m, so $p=(0.8,0.5)$ m.

</details>

**6.3.2.2** Show that the orientation of the planar 2R tool is $\theta_1+\theta_2$ and does not depend on $l_1$, $l_2$.

<details><summary>Answer</summary>

Each link transform rotates about $z$ by its joint angle; the two rotations add, and the link lengths enter only as translations along the rotated $x$ axes.

</details>

**6.3.2.3** For a SCARA arm with $l_1=l_2=0.4$ m, $\theta_1=0$, $\theta_2=\pi/2$, $d_3=0.1$ m, $\theta_4=0$, find the tool position.

<details><summary>Answer</summary>

$x=0.4+0=0.4$ m, $y=0+0.4=0.4$ m, $z=+0.1$ m, so $p=(0.4,0.4,0.1)$ m.

</details>
"""),

code(r'''
# ---- Verification of the worked examples and exercises ------------------------------------------
# Example 6.3.2.1: l1 = l2 = 1, theta1 = pi/2, theta2 = -pi/2  ->  tool at (1, 1)
x321 = 1.0 * np.cos(np.pi / 2) + 1.0 * np.cos(np.pi / 2 - np.pi / 2)
y321 = 1.0 * np.sin(np.pi / 2) + 1.0 * np.sin(np.pi / 2 - np.pi / 2)
print(f"Example 6.3.2.1: tool at ({x321:.6f}, {y321:.6f})"); assert abs(x321 - 1.0) < 1e-12 and abs(y321 - 1.0) < 1e-12
# Example 6.3.2.2: SCARA with d3 = 0.2 m has z = -d3
z322 = float(p_sc[2].subs({d3s: 0.2}))             # the symbolic height at d3 = 0.2 m, from the SCARA result
print(f"Example 6.3.2.2: z = {z322} m"); assert abs(z322 - 0.2) < 1e-12
# Exercise 6.3.2.1: planar 2R, l1 = 0.8, l2 = 0.5, theta1 = 0, theta2 = pi/2
x321c = 0.8 * np.cos(0.0) + 0.5 * np.cos(np.pi / 2); y321c = 0.8 * np.sin(0.0) + 0.5 * np.sin(np.pi / 2)
print(f"6.3.2.1: tool at ({x321c:.4f}, {y321c:.4f}) m"); assert abs(x321c - 0.8) < 1e-12 and abs(y321c - 0.5) < 1e-12
# Exercise 6.3.2.3: SCARA with l1 = l2 = 0.4, theta1 = 0, theta2 = pi/2, d3 = 0.1, theta4 = 0
x323 = 0.4 * np.cos(0.0) + 0.4 * np.cos(np.pi / 2); y323 = 0.4 * np.sin(0.0) + 0.4 * np.sin(np.pi / 2)
print(f"6.3.2.3: tool at ({x323:.4f}, {y323:.4f}, {0.1:.4f}) m"); assert abs(x323 - 0.4) < 1e-12 and abs(y323 - 0.4) < 1e-12
# the SCARA yaw is theta1 + theta2 + theta4 (checked numerically at the symbolic test configuration)
yaw_num = float(np.arctan2(T_sc_num[1, 0], T_sc_num[0, 0]))
print(f"SCARA yaw numerically {yaw_num:.6f} rad, theta1 + theta2 + theta4 = {0.3 - 0.5 + 0.2:.6f} rad")
assert abs(yaw_num - (0.3 - 0.5 + 0.2)) < 1e-9
'''),

md(r"""
## Further reading and lectures

* Craig, *Introduction to Robotics*, Ch. 3 — the link transformation and the worked arms.
* Spong, Hutchinson & Vidyasagar, Ch. 3 — forward kinematics of the planar and SCARA arms.
* Siciliano et al., Ch. 2 — direct kinematics of simple arms.
* Lectures: [Prof. G. C. Nandi, *Mathematical Foundation of Robotics*] (first playlist, by title).
"""),

nav_for("6.3.2"),
]

if __name__ == "__main__":
    build(cells, f"{CH_DIR}/{FN}")
