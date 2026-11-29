import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))   # repository root
from tools.nbbuild import md, code, SETUP, header, nav, build
from tools.nbbuild import nav_for

COURSE = "Robot Motion and Force Control"
CHAPTER = "Chapter 9.5 — Force and hybrid control"
CH_DIR = "02-mechanics-and-control/09-motion-and-force-control/05-force-and-hybrid-control"
FN = "9.5.2-hybrid-position-force-control.ipynb"

PRIMARY = "Craig, *Introduction to Robotics*, Ch. 11 — the hybrid position/force control problem, scheme and current industrial practice"
PARALLEL = "Raibert & Craig (1981), *Hybrid position/force control of manipulators* · Spong, Hutchinson & Vidyasagar, Ch. 8 · Siciliano et al., Ch. 9"
NANDI2 = "Prof. G. C. Nandi, *Mathematical Foundation of Robotics — Execution Level …* (second playlist; by title)"
M2 = "[Maths primer M2 — matrices and linear maps](../../../01-foundations/01-mathematics-for-robotics/primer/M2-matrices-and-linear-maps.md)"

cells = [
header(COURSE, CHAPTER, "9.5.2", "Hybrid Position/Force Control",
       f"{CH_DIR}/{FN}", [
    ("Primary reading", PRIMARY),
    ("Parallel reading", PARALLEL),
    ("Lectures", NANDI2),
    ("Prerequisites", f"{M2} · Chapter 6.5 (the Jacobian and the force mapping $\\tau=J^{{\\mathsf T}}F$) · Notebook 9.5.1 of this chapter"),
    ("Study time", "about 2 hours"),
], """\
A task that combines free motion and contact needs both loops at once: position control along the free directions and force
control along the constrained ones. The hybrid scheme of Raibert and Craig assigns each Cartesian direction to one of the two
loops with a selection matrix, and maps the combined command to joint torques through the Jacobian transpose. This notebook derives
the scheme, verifies that the mapping delivers the intended force on a surface, and describes the industrial practice that follows from it."""),

md(r"""
## Learning objectives

1. Define a selection matrix for a task, and show that it splits the Cartesian space into a position-controlled and a force-controlled part.
2. Write the hybrid control law $\tau=J^{\mathsf T}\big(S\,F_p+(I-S)\,F_f\big)$ and explain each term.
3. Verify numerically that a hybrid command produces the intended force along the constrained direction.
4. Describe the industrial schemes of Craig's Chapter 11 at the level of their structure.

## Contents

1. [The selection matrix](#1.-The-selection-matrix)
2. [The hybrid control law](#2.-The-hybrid-control-law)
3. [A numerical check on an inclined surface](#3.-A-numerical-check-on-an-inclined-surface)
4. [Industrial practice](#4.-Industrial-practice)
5. [Worked examples, summary and exercises](#5.-Worked-examples,-summary-and-exercises)
"""),

code(SETUP + r'''
from rgkit import robust_adaptive as ra
PHYS = dict(m1=4.0, m2=2.0, l1=1.0, l2=0.8, lc1=0.5, lc2=0.4, I1=4.0 / 12, I2=2.0 * 0.8**2 / 12)
arm = ra.Arm2R.from_physical(**PHYS)
'''),

md(r"""
## 1. The selection matrix

Let the surface have unit normal $\mathbf n$ and unit tangent $\mathbf t$ in the plane of the task. The directions along the surface are free, and the direction
normal to it is constrained. The **selection matrix** that projects onto the free directions is

$$
S=\mathbf t\,\mathbf t^{\mathsf T},
$$

and its complement onto the constrained direction is $I-S=\mathbf n\,\mathbf n^{\mathsf T}$, because $\mathbf t$ and $\mathbf n$ are orthonormal. The two projections add to the
identity, so every Cartesian vector is split exactly into a free part and a constrained part. The choice of $S$ is the artificial constraint of Notebook 9.5.1: it says
which directions are controlled by position and which by force.
"""),

md(r"""
## 2. The hybrid control law

Let $F_p$ be a Cartesian force computed by a position law (Notebook 9.3.1 gives one), and $F_f$ a Cartesian force computed by a force law (Notebook 9.5.1 gives one). The
hybrid law is

$$
\tau=J^{\mathsf T}\big(S\,F_p+(I-S)\,F_f\big).
$$

The position law acts only in the free directions and the force law only in the constrained ones. Because $\tau=J^{\mathsf T}F$ maps any Cartesian force to joint torques,
the realised Cartesian force is $F=SF_p+(I-S)F_f$. In the constrained direction it equals $\mathbf n^{\mathsf T}F_f$, which is the commanded normal force. This is the
Raibert–Craig scheme in its simplest form. Its practical difficulty is that the position and force loops interact through the arm dynamics, which the simple law does
not decouple; the scheme is correct for the force that the arm applies, and the dynamic interaction is a separate design issue.
"""),

md(r"""
## 3. A numerical check on an inclined surface

The surface is inclined by $30^\circ$, so $\mathbf t=(\cos30^\circ,\sin30^\circ)$ and $\mathbf n=(-\sin30^\circ,\cos30^\circ)$. The arm is at the posture $q=(0.5,1.0)$ rad. The
position law contributes a tangential force of $2$ N, and the force law commands $10$ N normal to the surface. The cell builds the selection matrix, maps the
hybrid command to torques with $J^{\mathsf T}$, and checks that the force the arm actually exerts is the commanded one.
"""),

code(r'''
q_h = np.array([0.5, 1.0])
J_h = arm.jac(q_h)
th_s = np.deg2rad(30.0)
t_s = np.array([np.cos(th_s), np.sin(th_s)])
n_s = np.array([-np.sin(th_s), np.cos(th_s)])
S_free = np.outer(t_s, t_s)
S_con = np.outer(n_s, n_s)
assert np.allclose(S_free + S_con, np.eye(2)) and np.allclose(S_free @ S_free, S_free)
print("selection matrix S (free) =", np.round(S_free, 4).tolist())

F_p_h = np.array([2.0, 0.0])                      # position-law force, 2 N in x (its tangential part is taken)
F_f_h = 10.0 * n_s                                # force-law command: 10 N normal to the surface
F_cmd = S_free @ F_p_h + S_con @ F_f_h
tau_h = J_h.T @ F_cmd
F_real = np.linalg.solve(J_h.T, tau_h)            # the Cartesian force the joint torques actually produce
print("commanded Cartesian force:", np.round(F_cmd, 4), " realised:", np.round(F_real, 4))
print(f"normal force realised: {float(n_s @ F_real):.4f} N (command 10 N);  tangential force realised: {float(t_s @ F_real):.4f} N")
assert np.allclose(F_real, F_cmd) and abs(float(n_s @ F_real) - 10.0) < 1e-9
assert abs(float(t_s @ F_real) - 2.0 * np.cos(th_s)) < 1e-9
'''),

md(r"""
The selection matrix has trace one, as a projection onto one direction must. The realised force equals the commanded force, and its normal component is exactly $10$ N.
The tangential component is $2\cos30^\circ=1.73$ N, the part of the position-law force that lies along the surface. The remainder of the position-law force
is in the constrained direction and is replaced by the force law: the hybrid scheme discards the part of a position command that would press into the surface.

## 4. Industrial practice

Craig's Chapter 11 also describes the schemes used in industrial controllers, and the structure of these schemes is what the hybrid law makes explicit. Three points
summarise them.

* **Force control is nested inside position control.** Most industrial force schemes put a force loop around an existing position loop, so the position servo of
  Chapter 9.1 is kept and the force command adjusts its set-point, as in the integral loop of Notebook 9.5.1.
* **Compliance is used where the contact is uncertain.** Impedance and compliance controllers reduce the force that position errors produce, so that a small
  position error does not produce a large force. The stiffness of Notebook 9.5.1 sets how much compliance is needed.
* **Selection is defined by the task.** The selection matrix is chosen from the geometry of the part and the process, and changes with the phase of the task (approach,
  contact, insertion). The schemes switch the selection as the task changes.

These points are descriptions, not designs. The parameters of a particular controller, its bandwidth and its switching logic depend on the robot and the process,
and the notebook does not fix them.

## 5. Worked examples, summary and exercises

**Example 9.5.2.1 — the selection matrix for a vertical wall.** A wall is vertical, so $\mathbf n=(1,0)$. Find $S$ for the free motion along the wall.

*Solution.* $\mathbf t=(0,1)$, so $S=\mathbf t\mathbf t^{\mathsf T}=\begin{bmatrix}0&0\\0&1\end{bmatrix}$. The motion along the wall is position-controlled and the force
into the wall is force-controlled.

**Example 9.5.2.2 — the realised normal force.** Using the hybrid law with $F_f=12$ N normal to a surface and any position command, what normal force does the arm exert?

*Solution.* The normal component of the realised force is $\mathbf n^{\mathsf T}F_f=12$ N, independent of the position law, because $\mathbf n^{\mathsf T}S=0$.

**Summary.**

| Item | Expression |
|:--|:--|
| Free-direction projector | $S=\mathbf t\mathbf t^{\mathsf T}$ |
| Constrained-direction projector | $I-S=\mathbf n\mathbf n^{\mathsf T}$ |
| Hybrid law | $\tau=J^{\mathsf T}(SF_p+(I-S)F_f)$ |
| Realised normal force | $\mathbf n^{\mathsf T}F_f$ |

**Common mistakes.**

* Choosing $S$ from the joint axes instead of the Cartesian directions of the task.
* Forgetting that the selection changes with the phase of the task.
* Assuming the simple hybrid law decouples the loops dynamically; it decouples them only in the force direction.

**Exercises.** Answers are in the blocks below.

**9.5.2.1** For a surface inclined at $45^\circ$, find the selection matrix $S$ for the free directions.

<details><summary>Answer</summary>

$\mathbf t=(\cos45^\circ,\sin45^\circ)$, so $S=\mathbf t\mathbf t^{\mathsf T}=\begin{bmatrix}0.5&0.5\\0.5&0.5\end{bmatrix}$.

</details>

**9.5.2.2** On the $30^\circ$ surface of Section 3, what tangential force does a position-law force of $4$ N along $x$ produce?

<details><summary>Answer</summary>

$\mathbf t^{\mathsf T}F_p=4\cos30^\circ=3.46$ N along the surface.

</details>

**9.5.2.3** Why is the realised normal force independent of the position law in the hybrid scheme?

<details><summary>Answer</summary>

Because $\mathbf n^{\mathsf T}S=0$, the position law contributes nothing in the constrained direction.

</details>
"""),

code(r'''
# ---- Verification of the worked examples and exercises ------------------------------------------
S_wall = np.outer(np.array([0.0, 1.0]), np.array([0.0, 1.0])); print("Example 9.5.2.1: S =", S_wall.tolist())
assert np.allclose(S_wall, [[0, 0], [0, 1]])
n_wall = np.array([1.0, 0.0]); print("n^T S =", np.round(n_wall @ S_wall, 12).tolist()); assert np.allclose(n_wall @ S_wall, 0.0)
t45 = np.array([np.cos(np.pi / 4), np.sin(np.pi / 4)]); S45 = np.outer(t45, t45)
print("9.5.2.1: S(45 deg) =", np.round(S45, 4).tolist()); assert np.allclose(S45, [[0.5, 0.5], [0.5, 0.5]])
print(f"9.5.2.2: tangential component = {4.0 * np.cos(np.deg2rad(30)):.4f} N"); assert abs(4.0 * np.cos(np.deg2rad(30)) - 3.4641) < 1e-4
'''),

md(r"""
## Further reading and lectures

* Craig, *Introduction to Robotics*, Ch. 11 — the hybrid position/force control problem, the scheme and industrial practice.
* Raibert, M. H., & Craig, J. J. (1981), *Hybrid position/force control of manipulators*, ASME Journal of Dynamic Systems, Measurement and Control.
* Spong, Hutchinson & Vidyasagar, Ch. 8 — force control and its relation to impedance.
* Lectures: """ + f"{NANDI2}." + r"""
"""),

nav_for("9.5.2"),
]

if __name__ == "__main__":
    build(cells, f"{CH_DIR}/{FN}")
