import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))   # repository root
from tools.nbbuild import md, code, SETUP, header, nav, build
from tools.nbbuild import nav_for

COURSE = "Robot Kinematics"
CHAPTER = "Chapter 6.5 — Velocity kinematics, Jacobians and statics"
CH_DIR = "02-mechanics-and-control/06-robot-kinematics/05-velocity-kinematics-jacobians-and-statics"
FN = "6.5.3-singularities-manipulability-and-statics.ipynb"

cells = [
header(COURSE, CHAPTER, "6.5.3", "Singularities, Manipulability and Statics",
       f"{CH_DIR}/{FN}", [
    ("Primary reading", "Craig, *Introduction to Robotics*, Ch. 5 — singularities of the Jacobian and the statics of a manipulator"),
    ("Parallel reading", "Spong, Hutchinson & Vidyasagar, Ch. 4 · Siciliano et al., Ch. 3 (manipulability)"),
    ("Lectures", "Prof. G. C. Nandi, *Mathematical Foundation of Robotics* (first playlist, by title)"),
    ("Prerequisites", "[6.5.2 The Manipulator Jacobian](6.5.2-the-manipulator-jacobian.ipynb) · [6.3.2 Worked Manipulators](../03-forward-kinematics/6.3.2-worked-manipulators.ipynb)"),
    ("Study time", "about 2 hours"),
], """\
The Jacobian of Notebook 6.5.2 relates joint velocities to the velocity of the tool. Where it loses rank the arm is
*singular*: some tool motions cannot be produced at all, and near a singularity small tool motions need large joint speeds.
The same matrix governs statics. Joint torques balance a tool force through the transpose of the Jacobian, which is the
principle of virtual work. This notebook examines a planar arm, measures how close it is to a singularity with the
manipulability, and uses the transpose to find the torques that hold a tool force."""),

md(r"""
## Learning objectives

1. Define a singular configuration of a manipulator and test for it with the determinant or the rank of the Jacobian.
2. Find the singularities of the planar two-link arm from its Jacobian.
3. Interpret the singular values of the Jacobian as the axes of the velocity ellipsoid, and the manipulability as their product.
4. Derive the joint torques that balance a tool force, $\tau=J^{\mathsf T}F$, from the principle of virtual work.
5. Relate the force ellipsoid to the velocity ellipsoid through the inverse transpose of the Jacobian.

## Contents

1. [Singularities](#1.-Singularities)
2. [The singularities of the planar two-link arm](#2.-The-singularities-of-the-planar-two-link-arm)
3. [Manipulability and the velocity ellipsoid](#3.-Manipulability-and-the-velocity-ellipsoid)
4. [Statics: torques that hold a tool force](#4.-Statics:-torques-that-hold-a-tool-force)
5. [Worked examples, summary and exercises](#5.-Worked-examples,-summary-and-exercises)
"""),

code(SETUP + r'''
l1, l2 = 1.0, 0.7

def jac2r(th1, th2):
    """Jacobian of the planar two-link arm (position of the tool with respect to the joint angles)."""
    s1, c1 = np.sin(th1), np.cos(th1)
    s12, c12 = np.sin(th1 + th2), np.cos(th1 + th2)
    return np.array([[-l1 * s1 - l2 * s12, -l2 * s12],
                     [ l1 * c1 + l2 * c12,  l2 * c12]])
'''),

md(r"""
## 1. Singularities

The velocity relation is $\dot x=J(q)\dot q$. A configuration is **singular** when $J$ loses rank, so that the map from joint velocities to tool velocities is not
onto. For a square Jacobian, which is the case of a planar arm with as many joints as task coordinates, this is the condition $\det J(q)=0$. Two consequences follow.

* Some tool velocities cannot be produced in a singular configuration, whatever the joint velocities.
* Near a singular configuration, a given tool velocity needs very large joint velocities, because the inverse of $J$ is large.

Singularities are properties of the arm and its joint configuration, not of the controller, and they are the limit of the inverse kinematics of Chapter 6.4.
"""),

md(r"""
## 2. The singularities of the planar two-link arm

For the planar arm the determinant of the Jacobian is

$$
\det J=l_1l_2\sin\theta_2 .
$$

The arm is singular only when the elbow is straight ($\theta_2=0$) or fully folded ($\theta_2=\pi$). The first is the arm stretched out, and the second the arm folded
back on itself. At these two configurations the tool cannot move in the direction along the links at the boundary of the workspace. The cell below confirms the
determinant formula and tabulates it across the elbow angle.
"""),

code(r'''
th1_s = 0.4
for th2_s in [0.0, 0.01, 0.3, np.pi / 2, np.pi]:
    d_num = np.linalg.det(jac2r(th1_s, th2_s))
    d_formula = l1 * l2 * np.sin(th2_s)
    print(f"theta2 = {th2_s:6.3f} rad:  det J = {d_num:+.6f}   l1 l2 sin(theta2) = {d_formula:+.6f}")
    assert abs(d_num - d_formula) < 1e-12
assert abs(np.linalg.det(jac2r(0.4, 0.0))) < 1e-12 and abs(np.linalg.det(jac2r(0.4, np.pi))) < 1e-12
'''),

md(r"""
The determinant is zero exactly at $\theta_2=0$ and $\theta_2=\pi$ and nowhere else, as the formula says. The determinant is largest at $\theta_2=\pi/2$, where
$\det J=l_1l_2=0.7$ m². The singularity at $\theta_2=0$ is on the boundary of the workspace, and this is the usual situation for serial arms: a singularity is
typically a configuration in which the arm is fully extended or folded.

## 3. Manipulability and the velocity ellipsoid

The unit ball of joint velocities, $\lVert\dot q\rVert\le1$, maps to an ellipsoid of tool velocities. Its semi-axes are the **singular values** $\sigma_1\ge\sigma_2$ of
$J$, and the **manipulability** of Yoshikawa,

$$
w=\sqrt{\det(JJ^{\mathsf T})}=\sigma_1\sigma_2 ,
$$

is the volume of that ellipsoid, up to a constant. For the square planar arm $w=|\det J|$. A large ratio $\sigma_1/\sigma_2$ means the arm is strong in some directions
and weak in others. The next cell computes the ellipsoid and the manipulability at a configuration, and tabulates $w$ against the elbow angle.
"""),

code(r'''
th1_m, th2_m = 0.4, 0.9
J_m = jac2r(th1_m, th2_m)
sig = np.linalg.svd(J_m, compute_uv=False)
w_m = np.sqrt(np.linalg.det(J_m @ J_m.T))
print(f"J = {np.round(J_m, 4).tolist()}")
print(f"singular values: sigma_1 = {sig[0]:.4f},  sigma_2 = {sig[1]:.4f},  ratio {sig[0] / sig[1]:.2f}")
print(f"manipulability w = {w_m:.4f} = |det J| = {abs(np.linalg.det(J_m)):.4f}")
assert abs(w_m - sig[0] * sig[1]) < 1e-12 and abs(w_m - abs(np.linalg.det(J_m))) < 1e-12
assert abs(sig[0] - 1.6555) < 1e-3 and abs(sig[1] - 0.3312) < 1e-3
'''),

md(r"""
At $(\theta_1,\theta_2)=(0.4,\,0.9)$ rad the singular values are $1.66$ and $0.33$, a ratio of about five. The velocity ellipsoid is therefore elongated: the tool can move
about five times faster in its strong direction than in its weak one, for the same joint speeds. The manipulability $w=0.548$ equals $|\det J|$ here. Both
quantities go to zero at a singularity, so $w$ is a convenient single measure of how close the arm is to one.

## 4. Statics: torques that hold a tool force

Suppose the tool exerts a force $F$ on its environment, and the arm is at rest. By the principle of virtual work, the power delivered by the joint torques for any small
joint motion equals the power of the tool force for the induced tool motion: $\tau^{\mathsf T}\delta q=F^{\mathsf T}\delta x=F^{\mathsf T}J\,\delta q$ for all $\delta q$. Hence

$$
\tau=J^{\mathsf T}F .
$$

The same Jacobian maps joint velocities to tool velocities and tool forces to joint torques. This is the kineto-static duality of a manipulator. The next cell computes the
torques that hold a tool force of $10$ N along $x$ at the configuration above, and checks the balance by the virtual-work identity.
"""),

code(r'''
F_s = np.array([10.0, 0.0])                     # tool force, N, along x
tau_s = J_m.T @ F_s
print(f"torques holding the force: tau = {np.round(tau_s, 4).tolist()} N m")
dq_t = np.array([0.02, -0.01])                  # any small joint motion
print("virtual work: tau.dq =", round(float(tau_s @ dq_t), 8), "  F.(J dq) =", round(float(F_s @ (J_m @ dq_t)), 8))
assert abs(tau_s @ dq_t - F_s @ (J_m @ dq_t)) < 1e-12
assert np.allclose(tau_s, [-10.6391, -6.7449], atol=1e-3)
'''),

md(r"""
A tool force of $10$ N along $x$ needs joint torques of $-10.64$ N m at the shoulder and $-6.74$ N m at the elbow. The virtual-work identity holds for any joint motion,
as it must. The size of the torques is set by the lever arms that the Jacobian gives at this posture.

**The force ellipsoid.** The dual of the velocity ellipsoid is the set of tool forces that the joint torques of unit size can produce, $F=J^{-\mathsf T}\tau$ with
$\lVert\tau\rVert\le1$. Its semi-axes are the singular values of $J^{-\mathsf T}$. At the configuration above they are $3.02$ and $0.60$ N per N m, the inverse of the
velocity singular values in the same directions. An arm that moves fast in a direction exerts little force in it, and conversely: the two ellipsoids are reciprocal.

## 5. Worked examples, summary and exercises

**Example 6.5.3.1 — a singularity of the planar arm.** Find the elbow angles at which the planar two-link arm is singular.

*Solution.* $\det J=l_1l_2\sin\theta_2=0$ requires $\sin\theta_2=0$, so $\theta_2=0$ or $\pi$. These are the stretched and folded configurations.

**Example 6.5.3.2 — the torque of a force along a link.** With the arm at $\theta_2=\pi/2$ (so $\det J=l_1l_2$), find the torques that hold a force of $F$ along the direction of link 2.

*Solution.* With $\theta_2=\pi/2$ and $\theta_1=0$, link 2 points along $y$, so a force $F$ along $y$ acts through the elbow: $\tau=J^{\mathsf T}(0,F)$, where
$J=\begin{bmatrix}-l_2&-l_2\\ l_1&0\end{bmatrix}$ at this configuration, so $\tau=(l_1F,\,0)$ and the elbow torque is zero.

**Summary.**

| Quantity | Formula | Planar two-link arm |
|:--|:--|:--|
| Singularity | $\det J=0$ | $\theta_2=0,\pi$ |
| Manipulability | $w=\sigma_1\sigma_2$ | $|l_1l_2\sin\theta_2|$ |
| Statics | $\tau=J^{\mathsf T}F$ | by the Jacobian transpose |
| Force ellipsoid | $J^{-\mathsf T}$ | reciprocal to the velocity ellipsoid |

**Common mistakes.**

* Confusing the Jacobian transpose with its inverse. Statics uses the transpose; the inverse appears in the force ellipsoid and the joint-velocity problem.
* Forgetting that a singular configuration is a property of the arm, so it cannot be removed by changing the controller.
* Reading a large manipulability as a large workspace. $w$ measures the local ellipsoid, not the reach.

**Exercises.** Answers are in the blocks below.

**6.5.3.1** For the planar two-link arm with $l_1=1$ m, $l_2=0.5$ m, find $w$ at $\theta_2=\pi/3$.

<details><summary>Answer</summary>

$w=|l_1l_2\sin\theta_2|=0.5\sin60^\circ=0.433$.

</details>

**6.5.3.2** At the singularity $\theta_2=0$, which tool velocity cannot be produced?

<details><summary>Answer</summary>

Motion of the tool radially outward along the stretched arm. At $\theta_2=0$ both columns of $J$ point tangentially to the arm, so the Jacobian has a zero singular value along the radial direction.

</details>

**6.5.3.3** For the arm at $(\theta_1,\theta_2)=(0.4,0.9)$, find the joint torques that hold a tool force of $(0,5)$ N.

<details><summary>Answer</summary>

$\tau=J^{\mathsf T}(0,5)=5\,(1.1083,\ 0.1872)=(5.54,\ 0.94)$ N m.

</details>
"""),

code(r'''
# ---- Verification of the worked examples and exercises ------------------------------------------
w531 = abs(np.sin(np.pi / 3)) * 0.5; print(f"6.5.3.1: w = {w531:.4f}"); assert abs(w531 - 0.4330) < 1e-4
tau533 = jac2r(0.4, 0.9).T @ np.array([0.0, 5.0]); print(f"6.5.3.3: tau = {np.round(tau533, 4).tolist()} N m")
assert np.allclose(tau533, [5.5415, 0.9359], atol=2e-3)
'''),

md(r"""
## Further reading and lectures

* Craig, *Introduction to Robotics*, Ch. 5 — singularities, the manipulator Jacobian and the statics of the arm.
* Spong, Hutchinson & Vidyasagar, Ch. 4 — the Jacobian, singularities and the force relations.
* Siciliano et al., Ch. 3 — manipulability and the velocity and force ellipsoids.
* Lectures: [Prof. G. C. Nandi, *Mathematical Foundation of Robotics*] (first playlist, by title).
"""),

nav_for("6.5.3"),
]

if __name__ == "__main__":
    build(cells, f"{CH_DIR}/{FN}")
