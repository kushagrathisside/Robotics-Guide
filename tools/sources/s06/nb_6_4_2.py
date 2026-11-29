import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))   # repository root
from tools.nbbuild import md, code, SETUP, header, nav, build
from tools.nbbuild import nav_for

COURSE = "Robot Kinematics"
CHAPTER = "Chapter 6.4 — Inverse kinematics"
CH_DIR = "02-mechanics-and-control/06-robot-kinematics/04-inverse-kinematics"
FN = "6.4.2-closed-form-solutions.ipynb"

cells = [
header(COURSE, CHAPTER, "6.4.2", "Closed-Form Inverse Kinematics: Two Links, Branches and Decoupling",
       f"{CH_DIR}/{FN}", [
    ("Primary reading", "Craig, *Introduction to Robotics*, Ch. 4 — closed-form solutions of the inverse kinematics, the decoupled spherical wrist and the number of solutions"),
    ("Parallel reading", "Spong, Hutchinson & Vidyasagar, Ch. 4 · Siciliano et al., Ch. 2"),
    ("Lectures", "Prof. G. C. Nandi, *Mathematical Foundation of Robotics* (first playlist, by title)"),
    ("Prerequisites", "[6.4.1 Solvability](6.4.1-solvability.ipynb) · [6.3.2 Worked Manipulators](../03-forward-kinematics/6.3.2-worked-manipulators.ipynb) · Chapter 6.3 (the forward kinematics of the planar arm)"),
    ("Study time", "about 2 hours"),
], """\
Solvability (Notebook 6.4.1) asks whether a pose can be reached. This notebook asks how to find the joint angles that reach it.
For the planar two-link arm the answer is a closed formula with two branches, and the formula shows the branches directly.
We then state the decoupling idea behind closed-form solutions of six-joint arms with a spherical wrist, and say how many
solutions such an arm can have. The planar case is worked in full and checked by substituting the solutions back into the
forward kinematics."""),

md(r"""
## Learning objectives

1. Derive the closed-form inverse kinematics of the planar two-link arm, including the elbow-up and elbow-down branches.
2. Verify a closed-form solution by substituting it into the forward kinematics.
3. Explain the decoupling of a six-joint arm with a spherical wrist into a position problem and an orientation problem.
4. State how the number of closed-form solutions depends on the arm's geometry.

## Contents

1. [The planar two-link arm](#1.-The-planar-two-link-arm)
2. [Two branches and their check](#2.-Two-branches-and-their-check)
3. [Decoupling and the spherical wrist](#3.-Decoupling-and-the-spherical-wrist)
4. [Worked examples, summary and exercises](#4.-Worked-examples,-summary-and-exercises)
"""),

code(SETUP + r'''
l1, l2 = 1.0, 0.7

def fk2r(th1, th2):
    """Tool position of the planar two-link arm (Notebook 6.3.2)."""
    return np.array([l1 * np.cos(th1) + l2 * np.cos(th1 + th2), l1 * np.sin(th1) + l2 * np.sin(th1 + th2)])

def ik2r(x, y):
    """Both closed-form solutions (elbow-down first) of the planar two-link arm for a reachable target (x, y)."""
    c2 = (x * x + y * y - l1 * l1 - l2 * l2) / (2 * l1 * l2)
    if abs(c2) > 1.0:
        return []                                   # not reachable
    sols = []
    for s2 in [np.sqrt(1 - c2 * c2), -np.sqrt(1 - c2 * c2)]:
        th2 = np.arctan2(s2, c2)
        th1 = np.arctan2(y, x) - np.arctan2(l2 * np.sin(th2), l1 + l2 * np.cos(th2))
        sols.append((th1, th2))
    return sols
'''),

md(r"""
## 1. The planar two-link arm

The tool position is $x=l_1c_1+l_2c_{12}$, $y=l_1s_1+l_2s_{12}$ (Notebook 6.3.2). Given $(x,y)$, square and add the two equations: with $r^2=x^2+y^2$,

$$
r^2=l_1^2+l_2^2+2l_1l_2\cos\theta_2 \qquad\Longrightarrow\qquad \cos\theta_2=\frac{x^2+y^2-l_1^2-l_2^2}{2l_1l_2}.
$$

The solution exists only if $|\cos\theta_2|\le1$, which is the annulus condition $|l_1-l_2|\le r\le l_1+l_2$ of Notebook 6.4.1. The value of $\theta_2$ follows from
$\sin\theta_2=\pm\sqrt{1-\cos^2\theta_2}$, and $\theta_1$ from the position equations: rotating the target by $-\theta_2$ into the frame of link 1 gives

$$
\theta_1=\operatorname{atan2}(y,x)-\operatorname{atan2}\big(l_2\sin\theta_2,\ l_1+l_2\cos\theta_2\big).
$$

Both signs of $\sin\theta_2$ give valid solutions, and they are the two branches of the arm.
"""),

md(r"""
## 2. Two branches and their check

The two branches reach the same point with the elbow on opposite sides. The cell below computes both for a target at $(1.2,\,0.8)$ m, substitutes each
into the forward kinematics, and confirms that both return the target to machine precision.
"""),

code(r'''
target = (1.2, 0.8)
sols = ik2r(*target)
print(f"reachable: |p| = {np.hypot(*target):.4f} m inside the annulus [{abs(l1 - l2):.2f}, {l1 + l2:.2f}] m")
for name, (th1, th2) in zip(["elbow down", "elbow up"], sols):
    p_chk = fk2r(th1, th2)
    print(f"{name:10s}: theta1 = {np.degrees(th1):8.3f} deg,  theta2 = {np.degrees(th2):8.3f} deg,  FK = ({p_chk[0]:.9f}, {p_chk[1]:.9f})")
    assert np.allclose(p_chk, target, atol=1e-12)
assert len(sols) == 2
assert ik2r(2.5, 0.0) == []                        # outside the reach of 1.7 m: no solution
print("a target at (2.5, 0) m is outside the reach; the solver returns no solution")
'''),

md(r"""
The two solutions are $(\theta_1,\theta_2)=(7.58^\circ,\,65.08^\circ)$ and $(59.80^\circ,\,-65.08^\circ)$. The first holds the elbow on one side of the line joining the
shoulder and the tool, and the second on the other side. Both satisfy the forward kinematics exactly. A target at $(2.5,0)$ m is beyond the $1.7$ m reach,
and the solver correctly returns no solution: the closed form detects unreachability through $|\cos\theta_2|>1$.

## 3. Decoupling and the spherical wrist

A six-joint arm has too many unknowns to solve in one step. Craig's approach, and the one used for most industrial arms, is to make the problem separable. If the last
three joint axes intersect at one point, the **spherical wrist**, then the position of that point depends only on the first three joints, and the orientation depends
only on the last three. The position problem is then the planar problem of Section 1, extended to three joints, and the orientation problem is the Euler-angle
problem of Notebook 6.2.4 applied to the wrist. This is the **decoupling** of the inverse kinematics, and it is what makes a closed-form solution possible.

The number of closed-form solutions depends on the geometry. Each joint of the position problem can have two choices, and the wrist adds further choices, so an arm
with a spherical wrist can have up to eight solutions. The solution count is a property of the arm, and it changes the number of branches a controller must choose among.
For arms without a closed form, numerical solvers exist in the library (`rgkit/ik.py`), but they are outside the scope of this course.

## 4. Worked examples, summary and exercises

**Example 6.4.2.1 — the elbow angle.** For $l_1=1$ m, $l_2=0.5$ m and a target at distance $r=1.2$ m from the shoulder, find $\cos\theta_2$.

*Solution.* $\cos\theta_2=(r^2-l_1^2-l_2^2)/(2l_1l_2)=(1.44-1-0.25)/1=0.19$. So $\theta_2=\pm79.05^\circ$.

**Example 6.4.2.2 — the shoulder angle.** For the same arm and target $(x,y)=(1.2,0)$ m with the elbow-up branch $\theta_2=+79.05^\circ$, find $\theta_1$.

*Solution.* $\theta_1=\operatorname{atan2}(0,1.2)-\operatorname{atan2}(0.5\sin79.0^\circ,\,1+0.5\cos79.0^\circ)=0-\operatorname{atan2}(0.4910,1.0954)=-24.1^\circ$.

**Summary.**

| Item | Planar two-link arm | Six-joint arm with spherical wrist |
|:--|:--|:--|
| Solvability test | $\lvert\cos\theta_2\rvert\le1$ | position and orientation subproblems |
| Solutions | 2 (elbow up or down) | up to 8 |
| Decoupling | not needed | the wrist centre depends only on joints 1–3 |

**Common mistakes.**

* Taking $\theta_2=\arccos(\cos\theta_2)$ alone and forgetting the second sign, which is the other branch.
* Computing $\theta_1$ with $\operatorname{atan2}(y,x)$ alone and omitting the second term that corrects for the elbow.
* Accepting a solution without substituting it into the forward kinematics.

**Exercises.** Answers are in the blocks below.

**6.4.2.1** For $l_1=l_2=1$ m and the target $(x,y)=(1,1)$ m, find $\theta_2$ on both branches.

<details><summary>Answer</summary>

$\cos\theta_2=(2-2)/2=0$, so $\theta_2=\pm90^\circ$.

</details>

**6.4.2.2** Show that a target at distance $r=0.1$ m from the shoulder of a 2R arm with $l_1=1$ m and $l_2=0.5$ m is unreachable.

<details><summary>Answer</summary>

The annulus requires $r\ge|l_1-l_2|=0.5$ m, and $0.1<0.5$, so $\cos\theta_2<-1$ and no solution exists.

</details>

**6.4.2.3** Why does a spherical wrist simplify the inverse kinematics?

<details><summary>Answer</summary>

Its three axes meet at one point, so the position of that point depends only on the first three joints. The position and orientation problems then separate.

</details>
"""),

code(r'''
# ---- Verification of the worked examples and exercises ------------------------------------------
c2_ex = (1.44 - 1.0 - 0.25) / (2 * 1.0 * 0.5); th2_ex = np.degrees(np.arccos(c2_ex))
print(f"Example 6.4.2.1: cos(theta2) = {c2_ex:.4f}, theta2 = {th2_ex:.2f} deg"); assert abs(c2_ex - 0.19) < 1e-12
th1_ex = np.degrees(np.arctan2(0.0, 1.2) - np.arctan2(0.5 * np.sin(np.radians(79.0)), 1 + 0.5 * np.cos(np.radians(79.0))))
print(f"Example 6.4.2.2: theta1 = {th1_ex:.2f} deg")
c421 = ((1 + 1 - 2) / 2.0); print(f"6.4.2.1: cos(theta2) = {c421}; theta2 = {np.degrees(np.arccos(c421)):.1f} deg"); assert abs(c421) < 1e-12
print("6.4.2.2: reach test 0.1 < |l1 - l2| =", 0.1 < abs(1.0 - 0.5))
'''),

md(r"""
## Further reading and lectures

* Craig, *Introduction to Robotics*, Ch. 4 — closed-form solutions, decoupling and the number of solutions.
* Spong, Hutchinson & Vidyasagar, Ch. 4 — inverse kinematics of the planar and spherical-wrist arms.
* Siciliano et al., Ch. 2 — inverse kinematics and the branches of an arm.
* Lectures: [Prof. G. C. Nandi, *Mathematical Foundation of Robotics*] (first playlist, by title).
"""),

nav_for("6.4.2"),
]

if __name__ == "__main__":
    build(cells, f"{CH_DIR}/{FN}")
