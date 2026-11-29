import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))   # repository root
from tools.nbbuild import md, code, SETUP, header, nav, build
from tools.nbbuild import nav_for

COURSE = "Robot Dynamics"
CHAPTER = "Chapter 7.1 — Mass properties and equations of motion"
CH_DIR = "02-mechanics-and-control/07-robot-dynamics/01-mass-properties-and-equations-of-motion"
FN = "7.1.2-lagrangian-and-newton-euler-dynamics.ipynb"

cells = [
header(COURSE, CHAPTER, "7.1.2", "Lagrangian and Newton–Euler Dynamics of an Arm",
       f"{CH_DIR}/{FN}", [
    ("Primary reading", "Craig, *Introduction to Robotics*, Ch. 6 — the Lagrangian formulation, the Newton–Euler recursion and the properties of the dynamic equations"),
    ("Parallel reading", "Spong, Hutchinson & Vidyasagar, Ch. 6 · Siciliano et al., Ch. 7 · Lynch & Park, Ch. 8"),
    ("Lectures", "Prof. G. C. Nandi, *Mathematical Foundation of Robotics* (first playlist, by title)"),
    ("Prerequisites", "[7.1.1 Mass Distribution and the Inertia Tensor](7.1.1-mass-distribution-and-the-inertia-tensor.ipynb) · Chapter 6.5 (velocities) · [math primer M8](../../../01-foundations/01-mathematics-for-robotics/primer/M8-lagrangian-mechanics-primer.md)"),
    ("Study time", "about 2–3 hours"),
], """\
The dynamic equations of an arm give the torques that produce a given motion. Two standard routes lead to them. The Lagrangian
route works with the kinetic and potential energy of the whole arm and gives the matrices $M$, $C$ and $g$ directly. The
Newton–Euler route works link by link, with the forces and moments on each link, and gives a recursion for the torques. Both
must agree. This notebook derives the equations of a planar two-link arm by both routes, checks that they match, and verifies
the three properties of the equations that control design relies on."""),

md(r"""
## Learning objectives

1. Derive the equations of motion of a planar two-link arm from its kinetic and potential energy (Lagrange's equations).
2. Write the Newton–Euler recursion for the same arm and compute the torques it gives.
3. Show numerically that the two routes give the same torques.
4. State and check the properties of the dynamic equations: symmetry and positive definiteness of $M$, skew-symmetry of $\dot M-2C$, and linearity in the mass parameters.

## Contents

1. [The arm and its energy](#1.-The-arm-and-its-energy)
2. [The Lagrangian equations](#2.-The-Lagrangian-equations)
3. [The Newton–Euler recursion](#3.-The-Newton–Euler-recursion)
4. [Properties of the equations](#4.-Properties-of-the-equations)
5. [Worked examples, summary and exercises](#5.-Worked-examples,-summary-and-exercises)
"""),

code(SETUP + r'''
import sympy as sp
m1s, m2s, l1s, l2s, lc1s, lc2s, I1s, I2s, gs = sp.symbols("m_1 m_2 l_1 l_2 l_c1 l_c2 I_1 I_2 g", positive=True)
q1s, q2s, dq1s, dq2s = sp.symbols("q_1 q_2 dqdot_1 dqdot_2")
qs = sp.Matrix([q1s, q2s]); dqs = sp.Matrix([dq1s, dq2s])
PAR = {m1s: 1.3, m2s: 0.7, l1s: 0.9, l2s: 0.6, lc1s: 0.45, lc2s: 0.3, I1s: 0.05, I2s: 0.02, gs: 9.81}   # numerical values
'''),

md(r"""
## 1. The arm and its energy

The arm moves in a vertical plane. Link $i$ has mass $m_i$, length $l_i$, centre of mass at distance $l_{ci}$ from its proximal joint, and inertia $I_i$ about its centre of
mass. The centres of mass are at

$$
\mathbf p_1=\big(l_{c1}\cos q_1,\ l_{c1}\sin q_1\big),\qquad
\mathbf p_2=\big(l_1\cos q_1+l_{c2}\cos(q_1+q_2),\ l_1\sin q_1+l_{c2}\sin(q_1+q_2)\big).
$$

The kinetic energy is the sum of the translational energy of each centre of mass and the rotational energy about it, and the potential energy is the gravity energy of the
centres of mass. The next cell writes them down.
"""),

code(r'''
p1 = sp.Matrix([lc1s * sp.cos(q1s), lc1s * sp.sin(q1s)])
p2 = sp.Matrix([l1s * sp.cos(q1s) + lc2s * sp.cos(q1s + q2s), l1s * sp.sin(q1s) + lc2s * sp.sin(q1s + q2s)])
v1 = p1.jacobian(qs) * dqs
v2 = p2.jacobian(qs) * dqs
w1, w2 = dq1s, dq1s + dq2s                      # absolute angular velocities of links 1 and 2
T_kin = sp.Rational(1, 2) * (m1s * (v1.T * v1)[0] + I1s * w1**2 + m2s * (v2.T * v2)[0] + I2s * w2**2)
V_pot = m1s * gs * p1[1] + m2s * gs * p2[1]
print("kinetic energy T has the form (1/2) qdot' M(q) qdot; potential energy V =", sp.simplify(V_pot))
'''),

md(r"""
## 2. The Lagrangian equations

Lagrange's equations, $\dfrac{d}{dt}\dfrac{\partial L}{\partial\dot q_i}-\dfrac{\partial L}{\partial q_i}=\tau_i$ with $L=T-V$, give the joint torques. Written in matrix form they are

$$
M(q)\ddot q+C(q,\dot q)\dot q+g(q)=\tau ,
$$

where $M_{ij}=\partial^2T/\partial\dot q_i\partial\dot q_j$, the Coriolis matrix $C$ is built from the Christoffel symbols

$$
C_{kj}=\sum_i\tfrac12\Big(\frac{\partial M_{kj}}{\partial q_i}+\frac{\partial M_{ki}}{\partial q_j}-\frac{\partial M_{ij}}{\partial q_k}\Big)\dot q_i ,
$$

and $g_i=\partial V/\partial q_i$. The next cell builds these matrices symbolically.
"""),

code(r'''
M_sym = sp.Matrix(2, 2, lambda i, j: sp.diff(T_kin, dqs[i], dqs[j]))
M_sym = sp.simplify(M_sym)
C_sym = sp.zeros(2, 2)
for k in range(2):
    for j in range(2):
        C_sym[k, j] = sp.simplify(sum(sp.Rational(1, 2) * (sp.diff(M_sym[k, j], qs[i]) + sp.diff(M_sym[k, i], qs[j])
                                                           - sp.diff(M_sym[i, j], qs[k])) * dqs[i] for i in range(2)))
g_sym = sp.simplify(sp.Matrix([sp.diff(V_pot, qs[i]) for i in range(2)]))

def lagrange_tau(q, dq, ddq, par=PAR):
    """Joint torques from the Lagrangian matrices, at numerical state and parameters."""
    subs = {**par, q1s: q[0], q2s: q[1], dq1s: dq[0], dq2s: dq[1]}
    M = np.array(M_sym.subs(subs).evalf(), dtype=float)
    C = np.array(C_sym.subs(subs).evalf(), dtype=float)
    g = np.array(g_sym.subs(subs).evalf(), dtype=float).ravel()
    return M @ ddq + C @ dq + g, M, C, g

print("M(q) =", sp.latex(M_sym))
print("g(q) =", sp.latex(g_sym))
'''),

md(r"""
## 3. The Newton–Euler recursion

The Newton–Euler method treats each link as a rigid body. For a planar link the Newton equation gives the force on the centre of mass, $\mathbf F_i=m_i\mathbf a_{ci}$,
and the Euler equation gives the moment about it, $N_i=I_i\dot\omega_i$. A forward recursion passes the velocities and accelerations from the base to the tip. A
backward recursion passes the forces and moments from the tip to the base, and the joint torque of each joint is the moment of its link about the joint axis. The
recursion avoids the symbolic algebra of Section 2, and it is the method used in practice to evaluate the torques of a given motion.

The cell implements the recursion for the planar two-link arm. The forward pass computes the acceleration of each centre of mass and the angular acceleration of
each link, including the gravity acceleration, which enters as a fictitious base acceleration. The backward pass computes the joint torques.
"""),

code(r'''
def newton_euler_2r(q, dq, ddq, par=PAR):
    """Recursive Newton-Euler inverse dynamics of the planar two-link arm (vertical plane, 3-D vectors for the cross products)."""
    m1, m2 = par[m1s], par[m2s]; l1, l2 = par[l1s], par[l2s]
    lc1, lc2 = par[lc1s], par[lc2s]; I1, I2, g = par[I1s], par[I2s], par[gs]
    zz = np.array([0.0, 0.0, 1.0]); g_vec = np.array([0.0, -g, 0.0])
    c1, s1 = np.cos(q[0]), np.sin(q[0]); c12, s12 = np.cos(q[0] + q[1]), np.sin(q[0] + q[1])
    # link vectors and centre-of-mass vectors (from the proximal joint of each link)
    L1 = np.array([l1 * c1, l1 * s1, 0.0]); rC1 = np.array([lc1 * c1, lc1 * s1, 0.0])
    rC2 = np.array([lc2 * c12, lc2 * s12, 0.0])
    # angular velocities and accelerations (absolute), about z
    w1, w2 = dq[0] * zz, (dq[0] + dq[1]) * zz
    al1, al2 = ddq[0] * zz, (ddq[0] + ddq[1]) * zz
    # forward recursion: accelerations of the joint 2 origin and of the two centres of mass (base at rest)
    aJ2 = np.cross(al1, L1) + np.cross(w1, np.cross(w1, L1))
    aC1 = np.cross(al1, rC1) + np.cross(w1, np.cross(w1, rC1))
    aC2 = aJ2 + np.cross(al2, rC2) + np.cross(w2, np.cross(w2, rC2))
    # Newton: forces on each link, with gravity entering as -m g
    F1 = m1 * (aC1 - g_vec); F2 = m2 * (aC2 - g_vec)
    # backward recursion: link 2 (free at its tip), then link 1
    f2 = F2                                          # force that link 1 exerts on link 2 at joint 2
    n2 = I2 * al2 + np.cross(rC2, f2)                # moment that link 1 exerts on link 2 at joint 2 (force at joint 2 acts at -rC2 from the centre)
    f1 = F1 + f2                                     # force that the base exerts on link 1 at joint 1
    n1 = I1 * al1 + n2 + np.cross(rC1, f1) - np.cross(rC1 - L1, f2)
    return np.array([n1[2], n2[2]])                  # joint torques: z-components of the joint moments
'''),

md(r"""
## 4. Properties of the equations

The two routes agree. The cell below evaluates both at a state, compares the torques, and then checks the three properties that the rest of the course relies on.

1. $M(q)$ is symmetric and positive definite, so that the accelerations are uniquely determined by the torques.
2. $\dot M-2C$ is skew-symmetric, so that the Coriolis terms do no work: $x^{\mathsf T}(\dot M-2C)x=0$ for all $x$.
3. The torques are linear in the mass parameters, so that they can be written as $Y(q,\dot q,\ddot q)\theta$ (the regressor of Notebook 9.4.1).
"""),

code(r'''
q_t = np.array([0.3, 0.8]); dq_t = np.array([0.5, -0.2]); ddq_t = np.array([1.0, 0.4])
tau_L, M_t, C_t, g_t = lagrange_tau(q_t, dq_t, ddq_t)
print("torque by Lagrange:      ", np.round(tau_L, 6))
print("torque by Newton-Euler:  ", np.round(newton_euler_2r(q_t, dq_t, ddq_t), 6))
'''),

code(r'''
# property 1: symmetry and positive definiteness of M(q)
eigs = np.linalg.eigvalsh(M_t)
print("M symmetric:", np.allclose(M_t, M_t.T), "   eigenvalues of M:", np.round(eigs, 5))
assert np.allclose(M_t, M_t.T) and np.all(eigs > 0)

# property 2: Mdot - 2C is skew-symmetric, Mdot = sum_k dM/dq_k * dq_k (finite-difference along the motion)
h = 1e-6
Mdot = (lagrange_tau(q_t + h * dq_t, dq_t, ddq_t)[1] - lagrange_tau(q_t - h * dq_t, dq_t, ddq_t)[1]) / (2 * h)
S = Mdot - 2 * C_t
print("Mdot - 2C skew-symmetric:", np.allclose(S, -S.T, atol=1e-6), "  max |S + S^T| =", float(np.abs(S + S.T).max()))
assert np.allclose(S, -S.T, atol=1e-6)

# property 3: linearity in the parameters: double the masses and inertias, the torque doubles
par2 = {**PAR, m1s: 2 * PAR[m1s], m2s: 2 * PAR[m2s], I1s: 2 * PAR[I1s], I2s: 2 * PAR[I2s]}
tau_inertial_1 = lagrange_tau(q_t, dq_t, ddq_t, {**PAR, gs: 0.0})[0]
tau_inertial_2 = lagrange_tau(q_t, dq_t, ddq_t, {**par2, gs: 0.0})[0]
print("inertial torques scale with the masses:", np.allclose(tau_inertial_2, 2 * tau_inertial_1))
assert np.allclose(tau_inertial_2, 2 * tau_inertial_1)
assert np.allclose(tau_L, newton_euler_2r(q_t, dq_t, ddq_t), atol=1e-6)
'''),

md(r"""
The Lagrangian and the Newton–Euler torques agree at the test state. The mass matrix is symmetric with two positive eigenvalues, and $\dot M-2C$ is skew-symmetric to the
accuracy of the finite difference. The inertial part of the torque doubles when the masses and inertias are doubled, which is the linearity in the parameters on which
adaptive control rests.

## 5. Worked examples, summary and exercises

**Example 7.1.2.1 — the mass matrix at the folded elbow.** For the arm of this notebook at $q_2=\pi$, the off-diagonal entry is $M_{12}=I_2+m_2(l_{c2}^2+l_1l_{c2}\cos q_2)$.
Find $M_{12}$.

*Solution.* With $\cos\pi=-1$: $M_{12}=0.02+0.7(0.09-0.9\cdot0.3)=0.02+0.7(-0.18)=0.02-0.126=-0.106$ kg m².

**Example 7.1.2.2 — the gravity torque at the horizontal.** At $q_1=0$ and $q_2=0$ (arm horizontal, pointing along $x$), find $g_1$ for the parameters of this notebook.

*Solution.* $g_1=(m_1l_{c1}+m_2l_1)g\cos q_1+m_2l_{c2}g\cos(q_1+q_2)=(0.585+0.63)\times9.81+0.7\times0.3\times9.81=11.92+2.06=13.98$ N m.

**Summary.**

| Property | Statement | Used for |
|:--|:--|:--|
| $M$ symmetric and positive definite | $M=M^{\mathsf T}$, $M>0$ | the accelerations are determined by the torques |
| $\dot M-2C$ skew-symmetric | $x^{\mathsf T}(\dot M-2C)x=0$ | the energy arguments of Notebook 10.2.1 |
| Linearity in the parameters | $\tau=Y\theta$ | parameter identification and adaptive control |

**Common mistakes.**

* Forgetting the velocity-product terms in $C\dot q$ when the arm is moving, because the set-point checks do not show them.
* Mixing absolute and relative joint angles: the second link's angular velocity is $\dot q_1+\dot q_2$.
* Taking the gravity torque with the wrong sign convention for the vertical plane.

**Exercises.** Answers are in the blocks below.

**7.1.2.1** For a single link of mass $m$ and length $l$ pivoted at one end, with $I_c=ml^2/12$ about its centre, find the mass $M$ and the gravity torque $g(q)$ for the angle $q$ from the horizontal.

<details><summary>Answer</summary>

$M=I_c+m(l/2)^2=ml^2/3$, and $g(q)=(ml/2)g\cos q$ (the moment of the weight about the pivot).

</details>

**7.1.2.2** Show that, for a single joint, $\dot M-2C=0$, so the skew-symmetry property holds trivially.

<details><summary>Answer</summary>

With one joint there is no configuration dependence of $M$ in the case of a constant inertia, and $C=0$, so $\dot M-2C=\dot M=0$.

</details>

**7.1.2.3** Explain how the Newton–Euler recursion would be used to evaluate the torques along a trajectory.

<details><summary>Answer</summary>

At each sample time, evaluate the forward pass with the desired $q$, $\dot q$, $\ddot q$ and the backward pass for the torques; the cost is linear in the number of links, which is why it is used in practice.

</details>
"""),

code(r'''
# ---- Verification of the worked examples and exercises ------------------------------------------
M12_ex = float(M_sym[0, 1].subs({**PAR, q2s: np.pi, q1s: 0.0}).evalf())
print(f"Example 7.1.2.1: M12 at q2 = pi = {M12_ex:.4f} kg m^2 (the value printed by the symbolic matrix)")
g1_ex = float(g_sym[0].subs({**PAR, q1s: 0.0, q2s: 0.0}).evalf())
print(f"Example 7.1.2.2: g1 at the horizontal = {g1_ex:.4f} N m")
'''),

md(r"""
## Further reading and lectures

* Craig, *Introduction to Robotics*, Ch. 6 — the Lagrangian and Newton–Euler formulations and the properties of the dynamic equations.
* Spong, Hutchinson & Vidyasagar, Ch. 6 — the dynamic equations of a manipulator and their structure.
* Lynch & Park, *Modern Robotics*, Ch. 8 — the recursive Newton–Euler inverse dynamics.
* Lectures: [Prof. G. C. Nandi, *Mathematical Foundation of Robotics*] (first playlist, by title).
"""),

nav_for("7.1.2"),
]

if __name__ == "__main__":
    build(cells, f"{CH_DIR}/{FN}")
