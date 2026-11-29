import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))   # repository root
from tools.nbbuild import md, code, SETUP, header, nav_for, build

COURSE = "Reinforcement and Imitation Learning"
CHAPTER = "Chapter 19.3 — Dynamic programming"
PATH = ("05-learning-and-embodied-ai/19-reinforcement-and-imitation-learning/"
        "03-dynamic-programming/19.3.1-dynamic-programming.ipynb")
YT = "https://www.youtube.com/watch?v="

cells = [
header(COURSE, CHAPTER, "19.3.1", "Dynamic Programming", PATH, [
    ("Level", "Foundation (undergraduate)"),
    ("Primary reading", "[Sutton and Barto](http://incompleteideas.net/book/the-book-2nd.html), Chapter 4"),
    ("Lectures", f"[David Silver, Lecture 3: Planning by Dynamic Programming]({YT}Nd1-UUMVfz4) · "
                 f"[DeepMind x UCL 4/13: Theoretical fundamentals of DP]({YT}XpbLq7rIJAA)"),
    ("Prerequisites", "Notebook 19.1.1"),
    ("Study time", "about 2 hours"),
], """\
When the model of a decision process is known, its value functions and optimal policy can be computed by repeatedly applying the
Bellman equations. This notebook derives policy evaluation, policy iteration and value iteration, proves why they converge, and
shows on the real two-joint arm how the optimal behaviour changes when its actuators are unreliable."""),

md(r"""
## Learning objectives

1. Evaluate a policy by iteration and prove convergence by contraction.
2. State and prove the policy improvement theorem.
3. Run policy iteration and value iteration and compare their costs.
4. Explain the effect of update order.
5. Explain how stochastic transitions change an optimal policy.

## Contents

1. [Bellman operators](#1.-Bellman-operators)
2. [Policy evaluation](#2.-Policy-evaluation)
3. [Policy iteration](#3.-Policy-iteration)
4. [Value iteration](#4.-Value-iteration)
5. [Order of updates](#5.-Order-of-updates)
6. [Noise changes the optimal policy](#6.-Noise-changes-the-optimal-policy)
7. [Cost and limits](#7.-Cost-and-limits)
8. [Worked examples](#8.-Worked-examples)
9. [Common mistakes, summary and exercises](#9.-Common-mistakes,-summary-and-exercises)
"""),

code(SETUP + r'''
from rgkit.diagrams import Diagram
from rgkit.rl_arm import ArmGrid
from matplotlib.patches import Circle

env = ArmGrid()                                   # the arm task of Notebook 19.1.1
S, A = env.n_states, env.n_actions

def q_from_v(env, V, gamma):
    return env.R + gamma * env.P @ V
'''),

md(r"""
## 1. Bellman operators

Write the right-hand sides of the Bellman equations as operators on value vectors $V\in\mathbb R^{|\mathcal S|}$:

$$
(T^\pi V)(s)=\sum_a\pi(a\mid s)\Big[R(s,a)+\gamma\sum_{s'}P(s'\mid s,a)V(s')\Big],\qquad
(T^*V)(s)=\max_a\Big[R(s,a)+\gamma\sum_{s'}P(s'\mid s,a)V(s')\Big].
$$

$V^\pi$ and $V^*$ are their fixed points.

> **Key result — contraction.** For $\gamma<1$ both operators shrink distances in the maximum norm:
> $\lVert TU-TV\rVert_\infty\le\gamma\lVert U-V\rVert_\infty$.

*Proof.* For $T^\pi$, each component of $T^\pi U-T^\pi V$ is $\gamma$ times an average of components of $U-V$, which cannot exceed
$\gamma\lVert U-V\rVert_\infty$ in magnitude. For $T^*$ use $\lvert\max_af(a)-\max_ag(a)\rvert\le\max_a\lvert f(a)-g(a)\rvert$. $\square$

By Banach's fixed-point theorem each operator has exactly one fixed point, and the iteration $V_{k+1}=TV_k$ converges to it from any
$V_0$, with error at most $\gamma^k\lVert V_0-V\rVert_\infty$.

## 2. Policy evaluation

$$
V_{k+1}=T^\pi V_k .
$$

For the uniformly random policy of Notebook 19.1.1:
"""),

code(r'''
uniform = np.full((S, A), 1 / A)
P_pi = np.einsum("sa,sat->st", uniform, env.P)
r_pi = np.sum(uniform * env.R, axis=1)

def evaluate_iteratively(gamma, tol=1e-8):
    V, changes = np.zeros(S), []
    while True:
        new = r_pi + gamma * P_pi @ V
        changes.append(np.max(np.abs(new - V)))
        V = new
        if changes[-1] < tol:
            return V, changes

fig, ax = plt.subplots(figsize=(6.4, 3.2))
sweeps = {}
for gamma in (0.9, 0.99):
    V, changes = evaluate_iteratively(gamma)
    sweeps[gamma] = len(changes)
    ax.semilogy(changes, label=rf"$\gamma={gamma}$: {len(changes)} sweeps")
    assert np.allclose(V, np.linalg.solve(np.eye(S) - gamma * P_pi, r_pi), atol=1e-5)
ax.set_xlabel("sweep"); ax.set_ylabel("largest change"); ax.legend(); plt.show()
assert sweeps == {0.9: 179, 0.99: 1844}
'''),

md(r"""
The slope of each line is $\log\gamma$. Ten times the horizon costs about ten times the sweeps.

## 3. Policy iteration

> **Key result — policy improvement.** If $\pi'$ satisfies $Q^\pi(s,\pi'(s))\ge V^\pi(s)$ for all $s$, then $V^{\pi'}\ge V^\pi$
> everywhere, strictly somewhere if some inequality is strict.

*Proof.* The condition is $T^{\pi'}V^\pi\ge V^\pi$. $T^{\pi'}$ is monotone (it averages with non-negative weights), so applying it
repeatedly gives $V^\pi\le T^{\pi'}V^\pi\le(T^{\pi'})^2V^\pi\le\dots\to V^{\pi'}$. $\square$

**Policy iteration** alternates evaluation and greedy improvement:
"""),

code(r'''
d = Diagram(figsize=(8.0, 2.3))
d.box("pi", 0, 0, "policy $\\pi_k$", w=2.0, kind="soft")
d.box("ev", 3.6, 0, "evaluate\n$V^{\\pi_k}=T^{\\pi_k}V^{\\pi_k}$", w=2.6)
d.box("im", 7.4, 0, "improve\n$\\pi_{k+1}=$ greedy($V^{\\pi_k}$)", w=2.9)
d.arrow("pi", "ev"); d.arrow("ev", "im")
d.arrow("im", "pi", "repeat until the policy stops changing", via=[(7.4, -1.1), (0, -1.1)], text_offset=(0, -0.22))
plt.show()
'''),

code(r'''
def policy_iteration(env, gamma):
    pol, history = np.zeros(S, int), []
    while True:
        pi = np.eye(A)[pol]
        V = np.linalg.solve(np.eye(S) - gamma * np.einsum("sa,sat->st", pi, env.P), np.sum(pi * env.R, axis=1))
        history.append((pol.copy(), V))
        Q = q_from_v(env, V, gamma)
        greedy = Q.argmax(axis=1)
        better = Q[np.arange(S), greedy] > Q[np.arange(S), pol] + 1e-9      # change only for a real gain
        if not better.any():
            return pol, V, history
        pol = np.where(better, greedy, pol)

pol_pi, V_pi, history = policy_iteration(env, 0.99)
fig, ax = plt.subplots(1, 3, figsize=(13, 3.5))
for a, k in zip(ax, (4, 19, len(history) - 1)):
    pol, V = history[k]
    env.plot(a, policy=pol, every=2, title=f"policy after {k} improvements: V(start) = {V[env.start]:.1f}")
plt.tight_layout(); plt.show()
values = np.array([V for _, V in history])
assert np.all(np.diff(values, axis=0) >= -1e-8)                      # monotone improvement in every state
print(f"{len(history)} evaluations, V(start) = {V_pi[env.start]:.3f}")
assert len(history) == 38 and np.isclose(V_pi[env.start], -27.502, atol=1e-3)
'''),

md(r"""
Good actions spread outwards from the goal. A finite MDP has finitely many deterministic policies and each step improves, so the
method stops after finitely many iterations, at a policy that is greedy for its own values and therefore optimal.

## 4. Value iteration

Evaluation need not be completed before improving. Applying $T^*$ directly is **value iteration**:

$$
V_{k+1}=T^*V_k .
$$
"""),

code(r'''
def value_iteration(env, gamma, tol=1e-8):
    V, changes = np.zeros(env.n_states), []
    while True:
        new = np.where(env.terminal, 0.0, q_from_v(env, V, gamma).max(axis=1))
        changes.append(np.max(np.abs(new - V)))
        V = new
        if changes[-1] < tol:
            return V, q_from_v(env, V, gamma).argmax(axis=1), changes

V_vi, pol_vi, changes = value_iteration(env, 0.99)
longest = env.steps_to_goal().max()
ratios = value_iteration(env, 0.9)[2]
print(f"{len(changes)} sweeps; longest shortest path = {longest} moves; "
      f"ratio of successive changes at gamma=0.9: {ratios[11] / ratios[10]:.3f}")
assert np.allclose(V_vi, V_pi, atol=1e-6) and len(changes) == 58 and longest == 57
assert np.isclose(ratios[11] / ratios[10], 0.9, atol=1e-6)
'''),

md(r"""
In this deterministic task value iteration is exact after as many sweeps as the longest shortest path (57), plus one that confirms
nothing changes. One sweep costs much less than one policy evaluation, but more sweeps are needed than policy iterations. In
between lies **modified policy iteration**: a few evaluation sweeps per improvement.

## 5. Order of updates

Sweeps need not update all states together. Updating **in place**, in any order that visits every state infinitely often, still
converges (asynchronous dynamic programming). The order matters greatly.
"""),

code(r'''
def in_place_value_iteration(env, gamma, order, v0, tol=1e-8):
    V, n = np.where(env.terminal, 0.0, v0), 0
    while True:
        worst = 0.0
        for s in order:
            if env.terminal[s]:
                continue
            v = np.max(env.R[s] + gamma * env.P[s] @ V)
            worst, V[s] = max(worst, abs(v - V[s])), v
        n += 1
        if worst < tol:
            return V, n

dist = env.steps_to_goal()
orders = {"grid order": range(S), "outwards from the goal": np.argsort(dist, kind="stable"),
          "inwards towards the goal": np.argsort(-dist, kind="stable")}
count = {}
for name, order in orders.items():
    for v0 in (0.0, -100.0):
        V, count[name, v0] = in_place_value_iteration(env, 0.99, order, v0)
        assert np.allclose(V, V_vi, atol=1e-6)
rows = ["| update order | sweeps from $V_0=0$ | sweeps from $V_0=-100$ |", "|:--|--:|--:|"]
rows += [f"| {name} | {count[name, 0.0]} | {count[name, -100.0]} |" for name in orders]
display(Markdown("\n".join(rows)))
assert [count[n, 0.0] for n in orders] == [58, 58, 58] and [count[n, -100.0] for n in orders] == [44, 2, 58]
'''),

md(r"""
The order matters only with a suitable start. From $V_0=0$ every order takes 58 sweeps: zero is **higher** than any true value
here, so the $\max$ keeps choosing successors that have not been updated yet. From a start below every true value, the $\max$ picks
the best successor already known, and sweeping outwards from the goal finishes in one sweep (plus one to confirm). This is the
idea behind **prioritised sweeping**, and behind Dijkstra's algorithm (Subject 15), which solves the deterministic shortest-path
case exactly.
"""),

md(r"""
## 6. Noise changes the optimal policy

Let the actuators be unreliable: with probability $p$ the executed move is drawn at random from the four. The same algorithm
solves the new MDP.
"""),

code(r'''
results = {}
for slip in (0.0, 0.2, 0.4):
    noisy = ArmGrid(slip=slip)
    V, pol, _ = value_iteration(noisy, 0.99)
    nominal = env.rollout(pol)                                    # the path this policy follows if nothing slips
    rng = np.random.default_rng(0)
    lengths, hits = [], []
    for _ in range(500):
        s, n, h = noisy.start, 0, 0
        while not noisy.goal[s] and n < 400:
            s, r, _ = noisy.step(s, int(pol[s]), rng)
            h += r == noisy.hit_reward
            n += 1
        lengths.append(n); hits.append(h)
    beside = sum((env.reward[s] == env.hit_reward).any() for s in nominal)      # path cells from which some move is refused
    results[slip] = dict(V=V[noisy.start], pol=pol, path=nominal, length=np.mean(lengths), hits=np.mean(hits), beside=int(beside))

rows = ["| slip $p$ | $V^*$(start) | mean moves | mean refused moves | cells of the nominal path beside the obstacle |", "|--:|--:|--:|--:|--:|"]
rows += [f"| {p} | {r['V']:.2f} | {r['length']:.1f} | {r['hits']:.3f} | {r['beside']} |" for p, r in results.items()]
display(Markdown("\n".join(rows)))
assert np.allclose([r["V"] for r in results.values()], [-27.50, -35.07, -46.25], atol=0.005)
assert results[0.4]["beside"] < results[0.2]["beside"] < results[0.0]["beside"]
'''),

code(r'''
def show_policy(slip=0.4):
    noisy = ArmGrid(slip=slip)
    pol = value_iteration(noisy, 0.99)[1]
    path = env.rollout(pol)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.0))
    env.plot(ax[0], path=path, title=f"joint space, slip = {slip:.1f}")
    tip = env.tip[path]
    ax[1].plot(tip[:, 0], tip[:, 1], "o-", ms=3, label="tool point")
    ax[1].add_patch(Circle(env.obstacle[:2], env.obstacle[2], color="tab:red", label="obstacle"))
    ax[1].add_patch(Circle(env.obstacle[:2], env.obstacle[2] + env.tool_radius, fill=False, ls="--", color="tab:red"))
    ax[1].plot(*env.target, "g*", ms=14, label="target")
    ax[1].set_aspect("equal"); ax[1].set_xlabel("x [m]"); ax[1].set_ylabel("z [m]"); ax[1].legend(fontsize=8)
    ax[1].set_title("tool path (dashed: where the weight disc would touch)", fontsize=10)
    plt.tight_layout(); plt.show()

interact(show_policy, slip=widgets.FloatSlider(value=0.4, min=0.0, max=0.6, step=0.1))
'''),

md(r"""
With noise, the optimal policy **keeps its distance** from the obstacle although nothing in the reward asks for clearance: a state
beside it is one random move away from a penalty. Caution is a property of the optimal solution of a stochastic problem, not an
added rule. A planner that assumes deterministic motion cannot show this.

## 7. Cost and limits

One sweep costs $O(|\mathcal S|^2|\mathcal A|)$ with a dense model, or $O(|\mathcal S||\mathcal A|b)$ if each pair has at most $b$
successors. The difficulty is $|\mathcal S|$: with 31 positions per joint a 2-joint arm has 961 states, a 6-joint arm $8.9\times10^8$
and a 7-joint arm $2.8\times10^{10}$, before velocities. This **curse of dimensionality** is why larger problems use sampling
(19.4), function approximation (19.5) or trajectory-based optimal control (Subject 11).

## 8. Worked examples

> **Example 19.3.1.1 — one backup.** A state has two actions. Action 1: reward $-1$, successor value $-5$. Action 2: reward $-2$,
> successors with value $0$ or $-6$ with probability 0.5 each. With $\gamma=0.9$: $Q_1=-1-4.5=-5.5$, $Q_2=-2+0.9(-3)=-4.7$, so
> $(T^*V)(s)=-4.7$.

> **Example 19.3.1.2 — sweeps needed.** To reduce the error by a factor $10^6$ with $\gamma=0.99$ takes at most
> $k\ge\ln10^6/(-\ln0.99)=1374.6$, so 1375 sweeps.
"""),

code(r'''
assert np.isclose(max(-1 + 0.9 * -5, -2 + 0.9 * (0.5 * 0 + 0.5 * -6)), -4.7)
assert int(np.ceil(np.log(1e6) / -np.log(0.99))) == 1375
assert 31 ** 2 == 961 and np.isclose(31 ** 6, 8.9e8, rtol=0.01) and np.isclose(31 ** 7, 2.75e10, rtol=0.01)
print("worked examples verified")
'''),

md(r"""
## 9. Common mistakes, summary and exercises

> **Common mistake.** Stopping value iteration when the change is small and calling the values exact. The error is bounded by
> $\gamma\,\delta/(1-\gamma)$ for a last change $\delta$: with $\gamma=0.99$, about $100\,\delta$.

> **Common mistake.** In policy iteration, switching between two equally good actions for ever. Change an action only when the gain
> is strictly positive.

> **Common mistake.** Forgetting that terminal states have value zero.

| Method | Update | Cost per iteration | Iterations |
|:--|:--|:--|:--|
| policy evaluation | $V\leftarrow T^\pi V$ | one sweep | $\propto 1/(1-\gamma)$ |
| policy iteration | evaluate, then greedy | linear solve | few, finite |
| value iteration | $V\leftarrow T^*V$ | one sweep | more |
| asynchronous | in place, any order | per state | depends on order and on $V_0$ |

## Exercises

**19.3.1.1** Show that $\lvert\max_af(a)-\max_ag(a)\rvert\le\max_a\lvert f(a)-g(a)\rvert$.

<details><summary>Answer</summary>

Let $a^\star$ maximise $f$. Then $\max f-\max g\le f(a^\star)-g(a^\star)\le\max_a\lvert f-g\rvert$. Exchange $f$ and $g$ for the
other sign.
</details>

**19.3.1.2** The last value-iteration change was $10^{-4}$ and $\gamma=0.95$. Bound the error of the values.

<details><summary>Answer</summary>

$\gamma\delta/(1-\gamma)=0.95\times10^{-4}/0.05=1.9\times10^{-3}$.
</details>

**19.3.1.3** Why does value iteration with $\gamma=1$ still converge on the arm task?

<details><summary>Answer</summary>

Every non-terminal state can reach the goal and every move costs reward, so any policy that does not terminate has value
$-\infty$ and is never preferred. This is a stochastic shortest-path problem, in which $T^*$ converges although it is not a
contraction in the plain maximum norm.
</details>

**19.3.1.4** An MDP has 10 states and 3 actions. How many deterministic policies are there?

<details><summary>Answer</summary>

$3^{10}=59\,049$. Policy iteration usually visits only a handful.
</details>
"""),

code(r'''
assert np.isclose(0.95 * 1e-4 / 0.05, 1.9e-3)
assert 3 ** 10 == 59049
V1 = value_iteration(env, 1.0)[0]
assert np.allclose(V1[~env.collides], -env.steps_to_goal()[~env.collides])
print("exercise answers verified")
'''),

md(r"""
## Further reading and lectures

* Sutton and Barto, Chapter 4. D. Bertsekas, *Dynamic Programming and Optimal Control*, for the shortest-path theory.
* """ + f"[David Silver, Lecture 3]({YT}Nd1-UUMVfz4) · [DeepMind x UCL 3/13]({YT}zSOMeug_i_M) and "
        f"[4/13]({YT}XpbLq7rIJAA) · [Pieter Abbeel, L1]({YT}2GwBez0D20A)." + r"""
"""),

nav_for("19.3.1"),
]

if __name__ == "__main__":
    build(cells, PATH)
