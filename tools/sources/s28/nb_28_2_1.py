import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))   # repository root
from tools.nbbuild import md, code, SETUP, header, nav, build
from tools.nbbuild import nav_for

COURSE = "Industrial Robotics and Automation"
CHAPTER = "Chapter 28.2 — Robot programming and off-line programming"
CH_DIR = "07-humans-applications-society/28-industrial-robotics-and-automation/02-robot-programming-and-off-line-programming"
FN = "28.2.1-levels-of-programming-and-off-line-programming.ipynb"

cells = [
header(COURSE, CHAPTER, "28.2.1", "Levels of Robot Programming and Off-Line Programming",
       f"{CH_DIR}/{FN}", [
    ("Primary reading", "Craig, *Introduction to Robotics*, Ch. 12 (robot programming languages and systems) and Ch. 13 (off-line programming systems)"),
    ("Parallel reading", "Spong, Hutchinson & Vidyasagar, Ch. 1 (robot programming) · Siciliano et al., Ch. 1"),
    ("Lectures", "Prof. G. C. Nandi, *Mathematical Foundation of Robotics* (first playlist, by title)"),
    ("Prerequisites", "[6.2.3 Homogeneous Transformations](../../../02-mechanics-and-control/06-robot-kinematics/02-spatial-descriptions-and-transformations/6.2.3-homogeneous-transformations.ipynb) · [6.3.2 Worked Manipulators](../../../02-mechanics-and-control/06-robot-kinematics/03-forward-kinematics/6.3.2-worked-manipulators.ipynb)"),
    ("Study time", "about 1.5 hours"),
], """\
A robot does a task only when someone has told it where to go. The telling can be done at several levels, from moving the
robot by hand to describing the task in terms of objects and a program that computes the poses. This notebook surveys those
levels, explains why the last of them, off-line programming, depends on the frame calculus of the first two chapters, and
works one numerical example: a set of grasp poses computed from the object's frame, and the error that a calibration error
of the cell introduces."""),

md(r"""
## Learning objectives

1. Name the levels of robot programming, from teach-by-guiding to task-level programming, and state what each one specifies.
2. Explain why off-line programming needs an accurate model of the cell and a calibration between the model and the real cell.
3. Compute a grasp pose in the base frame from the frames of the object and the tool, using homogeneous transforms.
4. Estimate the position error that a calibration error of the cell causes in the grasp pose.

## Contents

1. [Levels of programming](#1.-Levels-of-programming)
2. [Off-line programming and calibration](#2.-Off-line-programming-and-calibration)
3. [A grasp pose from frames](#3.-A-grasp-pose-from-frames)
4. [Worked examples, summary and exercises](#4.-Worked-examples,-summary-and-exercises)
"""),

code(SETUP + r'''
def Tf(R=None, p=(0.0, 0.0, 0.0)):
    T = np.eye(4)
    if R is not None:
        T[:3, :3] = R
    T[:3, 3] = p
    return T
def Rz_(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
'''),

md(r"""
## 1. Levels of programming

Craig's chapters on programming systems describe a sequence of levels, each one hiding more of the robot from the programmer.

* **Teach by guiding or pendant.** The programmer moves the robot by hand, or with a teach pendant, to each pose and records it. The program is a list of joint values.
  It is simple and needs no model, but it cannot be checked without the robot and it fails when the cell changes.
* **Motion-level languages.** The program names poses and motions (move to a pose, move linearly, wait for a signal). The poses are still taught, but the motion
  between them is specified in the language.
* **Object-level and task-level programming.** The program refers to objects and their frames, and to tasks such as "grasp the part" or "insert the peg". The poses are
  computed from the object frames and from the grasp geometry.

The lower levels are direct; the higher ones trade direct teaching for a model of the cell and a calculation.
"""),

md(r"""
## 2. Off-line programming and calibration

An **off-line** program is written and checked in a simulation of the cell, before the robot is used. The programmer places models of the robot, the tools and the
objects in a model of the cell, computes the poses, and then downloads the program. The calculation is the frame algebra of Chapter 6.2: each pose is a product of
homogeneous transforms, from the base to the tool, through the object and the grasp frame.

The approach works only if the model of the cell agrees with the real cell. The two are linked by a **calibration**: the transform from the base of the robot to the
frame of the workpiece is measured on the real cell and entered in the model. A calibration error $\Delta$ in that transform moves every pose computed from the object
frame by $\Delta$, so the error of the task is the calibration error, not the error of the program. The next section shows how a small rotational error produces a
position error at the tool that grows with the distance from the object frame.
"""),

md(r"""
## 3. A grasp pose from frames

Take the base frame $B$ of the robot, the object frame $O$ placed at $\mathbf p_O=(0.6,\,0.2,\,0.1)$ m in the base, and a grasp frame $G$ on the object at
$\mathbf p_{OG}=(0,\,0,\,0.05)$ m from the object frame, rotated by $90^\circ$ about the object's $z$ axis. The tool pose that grasps the object is

$$
{}^B T_{\rm tool}={}^B T_O\;{}^O T_G ,
$$

with the tool axis aligned with the grasp frame. The cell computes this pose and then introduces a calibration error: a rotation of $0.5^\circ$ about the base $z$ axis
in the measured position of the object. It reports the displacement of the tool.
"""),

code(r'''
T_BO = Tf(Rz_(0.0), (0.6, 0.2, 0.1))
T_OG = Tf(Rz_(np.pi / 2), (0.0, 0.0, 0.05))
T_BT = T_BO @ T_OG                                        # tool pose that grasps the object
print("grasp pose: position in the base frame =", np.round(T_BT[:3, 3], 4).tolist())
# calibration error: the measured object frame is rotated by 0.5 deg about the base z axis (about the origin of the base)
eps = np.radians(0.5)
T_err = Tf(Rz_(eps), (0.0, 0.0, 0.0))
T_BT_err = T_err @ T_BT                                   # the same grasp computed from the wrongly calibrated object
d_pos = np.linalg.norm(T_BT_err[:3, 3] - T_BT[:3, 3])
print(f"tool displacement caused by the 0.5 deg calibration error: {d_pos * 1000:.3f} mm")
assert np.allclose(T_BT[:3, :3] @ np.eye(3), T_BT[:3, :3])
assert abs(d_pos - 2 * np.sin(eps / 2) * np.linalg.norm(T_BT[:2, 3])) < 1e-9
'''),

md(r"""
The grasp pose is at $(0.6,\,0.2,\,0.15)$ m in the base. A rotation of $0.5^\circ$ about the base origin moves a point at horizontal distance $0.63$ m from the origin by
$2\sin(0.25^\circ)\times0.63=5.5$ mm. The error is therefore a small angle multiplied by the distance from the axis of rotation, and it is larger for tasks far from the
origin of the base. This is the usual reason why off-line programs are calibrated at the work area: a calibration made near the robot is not accurate far from it.

## 4. Worked examples, summary and exercises

**Example 28.2.1.1 — a pose from two transforms.** An object is at $(0.5,0,0)$ m with no rotation, and the grasp frame is at $(0,0,0.1)$ m from it. Find the tool position.

*Solution.* ${}^BT_{\rm tool}$ has position $(0.5,\,0,\,0)+(0,0,0.1)=(0.5,\,0,\,0.1)$ m.

**Example 28.2.1.2 — a pure translation error.** A calibration error of $2$ mm in the $x$ direction of the object frame moves the tool by $2$ mm in the same direction.

*Solution.* A translation error is transmitted unchanged by a pure translation of the frame, so the tool moves by $2$ mm.

**Summary.**

| Level | What is specified | Needs a model |
|:--|:--|:--|
| Teach by guiding / pendant | joint values | no |
| Motion-level | poses and motion types | no |
| Off-line | object frames and grasp geometry | yes, plus calibration |

**Common mistakes.**

* Treating an off-line program as correct without calibrating the cell. The error of the task is the calibration error.
* Calibrating far from the work area and running the task there.
* Confusing the object frame with the grasp frame: the tool pose is the product of both.

**Exercises.** Answers are in the blocks below.

**28.2.1.1** An object frame is rotated by $1^\circ$ about the base $z$ axis, and the grasp point is $0.5$ m from the base axis. Estimate the tool displacement.

<details><summary>Answer</summary>

$2\sin(0.5^\circ)\times0.5=0.0087$ m, about $8.7$ mm.

</details>

**28.2.1.2** Explain why a teach-pendant program does not need a calibration of the cell, while an off-line program does.

<details><summary>Answer</summary>

A taught program records the poses on the real robot, so it already contains the real cell; an off-line program computes poses from a model, and needs the model to match the real cell.

</details>
"""),

code(r'''
# ---- Verification of the worked examples and exercises ------------------------------------------
T_ex91 = Tf(np.eye(3), (0.5, 0.0, 0.0)) @ Tf(np.eye(3), (0.0, 0.0, 0.1))
print(f"Example 28.2.1.1: tool position {np.round(T_ex91[:3, 3], 4).tolist()} m"); assert np.allclose(T_ex91[:3, 3], [0.5, 0.0, 0.1])
d911 = 2 * np.sin(np.radians(0.5)) * 0.5; print(f"28.2.1.1: tool displacement {d911 * 1000:.2f} mm"); assert abs(d911 * 1000 - 8.73) < 0.01
'''),

md(r"""
## Further reading and lectures

* Craig, *Introduction to Robotics*, Ch. 12 — robot programming languages and systems.
* Craig, *Introduction to Robotics*, Ch. 13 — off-line programming systems and calibration.
* Spong, Hutchinson & Vidyasagar, Ch. 1 — the programming of robots at the levels discussed here.
* Lectures: [Prof. G. C. Nandi, *Mathematical Foundation of Robotics*] (first playlist, by title).
"""),

nav_for("28.2.1"),
]

if __name__ == "__main__":
    build(cells, f"{CH_DIR}/{FN}")
