import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))   # repository root
from tools.nbbuild import md, code, SETUP, header, nav_for, build

COURSE = "Reinforcement and Imitation Learning"
CHAPTER = "Chapter 19.1 — Decision processes and Bellman equations"
PATH = ("05-learning-and-embodied-ai/19-reinforcement-and-imitation-learning/"
        "01-decision-processes-and-bellman-equations/19.1.1-the-reinforcement-learning-problem.ipynb")
YT = "https://www.youtube.com/watch?v="

cells = [
header(COURSE, CHAPTER, "19.1.1", "The Reinforcement Learning Problem", PATH, [
    ("Level", "Foundation (undergraduate)"),
    ("Primary reading", "[Sutton and Barto, *Reinforcement Learning*, 2nd ed.](http://incompleteideas.net/book/the-book-2nd.html), Chapter 3"),
    ("Lectures", f"[David Silver, Lecture 2: Markov Decision Process]({YT}lfHX2hHRMVQ) · "
                 f"[DeepMind x UCL 3/13: MDPs and Dynamic Programming]({YT}zSOMeug_i_M) · "
                 f"[Pieter Abbeel, L1: MDPs, exact solution methods]({YT}2GwBez0D20A)"),
    ("Prerequisites", "probability and linear algebra (Subject 1)"),
    ("Study time", "about 2 hours"),
], """\
Reinforcement learning is the problem of choosing actions to collect as much reward as possible when the consequences unfold over
time. This notebook states the problem as a Markov decision process, defines returns and value functions, and derives the Bellman
equations on which almost every algorithm rests. The running example is a real two-joint arm that must reach a target without
touching an obstacle."""),

md(r"""
## Learning objectives

1. State a robot task as a Markov decision process.
2. Compute discounted returns and explain the role of the discount factor.
3. Define policies and value functions and derive the Bellman expectation equation.
4. Solve the Bellman equation of a policy as a linear system.
5. State the Bellman optimality equation and read an optimal policy from it.

## Contents

1. [Agent and environment](#1.-Agent-and-environment)
2. [Markov decision processes](#2.-Markov-decision-processes)
3. [The arm reaching task](#3.-The-arm-reaching-task)
4. [Returns and discounting](#4.-Returns-and-discounting)
5. [Policies and value functions](#5.-Policies-and-value-functions)
6. [Optimality](#6.-Optimality)
7. [Worked examples](#7.-Worked-examples)
8. [Common mistakes, summary and exercises](#8.-Common-mistakes,-summary-and-exercises)
"""),

code(SETUP + r'''
from rgkit.diagrams import Diagram
from rgkit.rl_arm import ArmGrid, ACTION_NAMES
from rgkit import robots

env = ArmGrid()
display(Markdown(robots.describe("2r")))
'''),

md(r"""
## 1. Agent and environment

At each time step $t$ the **agent** observes the state $s_t$ of its **environment**, chooses an action $a_t$, and receives a reward
$r_{t+1}$ and the next state $s_{t+1}$. The aim is to maximise the reward accumulated over the future, not the next reward alone.
"""),

code(r'''
d = Diagram(figsize=(7.5, 2.6))
d.box("agent", 0, 1.0, "agent\n(policy $\\pi$)", w=2.4, h=0.9, kind="soft")
d.box("env", 5, 1.0, "environment\n(robot and world)", w=2.8, h=0.9)
d.arrow("agent", "env", "action $a_t$", via=[(0, 2.1), (5, 2.1)])
d.arrow("env", "agent", "state $s_{t+1}$, reward $r_{t+1}$", via=[(5, -0.1), (0, -0.1)], text_offset=(0, -0.22))
plt.show()
'''),

md(r"""
Two features separate this from supervised learning: nobody says which action was correct, only how good the outcome was; and an
action changes which states are seen later. When the model of the environment is known, the same problem is **optimal control**
(Subject 11); reinforcement learning also covers the case where it is not.

## 2. Markov decision processes

A (finite, discounted) **Markov decision process** (MDP) is the tuple $(\mathcal S,\mathcal A,P,R,\gamma)$.

| Symbol | Meaning |
|:--|:--|
| $\mathcal S$ | finite set of states |
| $\mathcal A$ | finite set of actions |
| $P(s'\mid s,a)$ | probability of moving to $s'$ when $a$ is taken in $s$ |
| $R(s,a)$ | expected reward of taking $a$ in $s$ |
| $\gamma\in[0,1]$ | discount factor |

> **Key property — Markov.** $\Pr(s_{t+1}\mid s_t,a_t,s_{t-1},a_{t-1},\dots)=\Pr(s_{t+1}\mid s_t,a_t)$. The state must summarise
> everything about the past that affects the future.

Whether a quantity is a state is a modelling choice. Joint angles alone are a Markov state for a position-controlled arm that
settles before the next command; for a torque-controlled arm the velocities must be included.

## 3. The arm reaching task

The robot is the **Dynamixel 2R** arm, hanging from its base and moving in a vertical plane, with the 985 g weight of the model at
its tool end. The two joint ranges of the model, $\pm110^\circ$ and $\pm150^\circ$, are divided in $10^\circ$ steps.

* **States:** the $23\times31=713$ grid configurations $(q_1,q_2)$.
* **Actions:** move one joint by one step: $q_1^+,q_1^-,q_2^+,q_2^-$.
* **Reward:** $-1$ per move. A move that would make a link or the weight touch the obstacle is refused and costs $-10$.
* **Goal:** the tool within 3 cm of the target. Reaching it ends the episode.

Because every move costs reward, the best behaviour reaches the goal in as few moves as possible.
"""),

code(r'''
goal_state = int(np.flatnonzero(env.goal)[0])
fig, ax = plt.subplots(1, 3, figsize=(12, 3.6), gridspec_kw={"width_ratios": [1, 1, 1.35]})
for a, s, title in ((ax[0], env.start, "start"), (ax[1], goal_state, "a goal configuration")):
    a.imshow(env.render(env.q_of(s))); a.axis("off"); a.set_title(title)
env.plot(ax[2], title="joint space: obstacle (black), goal (green), start (star)")
plt.tight_layout(); plt.show()
print(f"{env.n_states} states, {env.collides.sum()} in collision, {env.goal.sum()} goal states")
assert (env.n_states, env.collides.sum(), env.goal.sum()) == (713, 97, 8)
'''),

md(r"""
A disc in the workspace (red) becomes an irregular band in joint space (black). The straight line from start to goal in joint space
crosses it, so the arm has to go round. The 97 colliding configurations are never occupied, so they are left out of the decision
process.

## 4. Returns and discounting

The **return** from time $t$ is the discounted sum of future rewards:

$$
G_t=r_{t+1}+\gamma r_{t+2}+\gamma^2 r_{t+3}+\dots=r_{t+1}+\gamma G_{t+1}.
$$

For $\gamma<1$ the sum is finite for bounded rewards, and a reward $k$ steps ahead is weighted by $\gamma^k$. The quantity
$1/(1-\gamma)$ is a useful **effective horizon**: 10 steps for $\gamma=0.9$, 100 for $\gamma=0.99$. In **episodic** tasks that always
terminate, $\gamma=1$ is also allowed.

A path of $n$ moves, each of reward $-1$, has return $-(1-\gamma^n)/(1-\gamma)$ from its start. As $\gamma$ falls, long and short
paths become harder to tell apart.
"""),

code(r'''
n = np.arange(0, 121)
fig, ax = plt.subplots(figsize=(6.4, 3.0))
for g in (0.9, 0.95, 0.99, 1.0):
    ax.plot(n, -n if g == 1 else -(1 - g ** n) / (1 - g), label=rf"$\gamma={g}$")
ax.set_xlabel("moves to the goal"); ax.set_ylabel("return"); ax.legend(); plt.show()
'''),

md(r"""
## 5. Policies and value functions

A **policy** $\pi(a\mid s)$ gives the probability of each action in each state; a deterministic policy is a function $a=\pi(s)$.
The **state value** and **action value** of a policy are expected returns:

$$
V^\pi(s)=\mathbb E_\pi[G_t\mid s_t=s],\qquad Q^\pi(s,a)=\mathbb E_\pi[G_t\mid s_t=s,a_t=a],\qquad
V^\pi(s)=\sum_a\pi(a\mid s)\,Q^\pi(s,a).
$$

Substituting $G_t=r_{t+1}+\gamma G_{t+1}$ and using the Markov property gives a self-consistency condition:

> **Key result — Bellman expectation equation.**
> $$
> V^\pi(s)=\sum_a\pi(a\mid s)\Big[R(s,a)+\gamma\sum_{s'}P(s'\mid s,a)\,V^\pi(s')\Big].
> $$

It is linear in the unknowns. With $P_\pi(s,s')=\sum_a\pi(a\mid s)P(s'\mid s,a)$ and $r_\pi(s)=\sum_a\pi(a\mid s)R(s,a)$ it reads
$V^\pi=r_\pi+\gamma P_\pi V^\pi$, so $V^\pi=(I-\gamma P_\pi)^{-1}r_\pi$. The inverse exists for $\gamma<1$ because the spectral radius
of $\gamma P_\pi$ is at most $\gamma$. Terminal states have value zero.

Below, the value of the **uniformly random** policy.
"""),

code(r'''
def evaluate(env, policy, gamma):
    """Solve V = r_pi + gamma P_pi V for a stochastic policy given as an (n_states, n_actions) array."""
    P_pi = np.einsum("sa,sat->st", policy, env.P)
    r_pi = np.sum(policy * env.R, axis=1)
    return np.linalg.solve(np.eye(env.n_states) - gamma * P_pi, r_pi)

uniform = np.full((env.n_states, env.n_actions), 1 / env.n_actions)
fig, ax = plt.subplots(1, 2, figsize=(11.5, 3.8))
for a, g in zip(ax, (0.9, 0.99)):
    V = evaluate(env, uniform, g)
    env.plot(a, values=V, title=rf"random policy, $\gamma={g}$: V(start) = {V[env.start]:.1f}")
plt.tight_layout(); plt.show()
print([round(float(evaluate(env, uniform, g)[env.start]), 3) for g in (0.9, 0.99)])
assert np.isclose(evaluate(env, uniform, 0.9)[env.start], -10.065, atol=0.002)
assert np.isclose(evaluate(env, uniform, 0.99)[env.start], -111.8, atol=0.05)
'''),

md(r"""
With $\gamma=0.9$ the value saturates near $-1/(1-\gamma)=-10$ over most of the space: the random policy rarely reaches the goal
within the horizon, and the values carry little information about its direction. With $\gamma=0.99$ the structure of the task shows.
The value at the start, $-111.8$, also includes the penalty for repeatedly bumping into the obstacle.

## 6. Optimality

The **optimal value functions** are the best over all policies, $V^*(s)=\max_\pi V^\pi(s)$ and $Q^*(s,a)=\max_\pi Q^\pi(s,a)$. For a
finite MDP with $\gamma<1$ there is a deterministic policy that attains them in every state at once.

> **Key result — Bellman optimality equation.**
> $$
> V^*(s)=\max_a\Big[R(s,a)+\gamma\sum_{s'}P(s'\mid s,a)\,V^*(s')\Big],\qquad
> \pi^*(s)\in\arg\max_a Q^*(s,a).
> $$

The $\max$ makes it nonlinear, so it is solved by iteration (Chapter 19.3). Here repeated substitution is enough.
"""),

code(r'''
def optimal(env, gamma, sweeps=200):
    V = np.zeros(env.n_states)
    for _ in range(sweeps):
        Q = env.R + gamma * env.P @ V
        V = np.where(env.terminal, 0.0, Q.max(axis=1))
    return V, Q

gamma = 0.99
V_star, Q_star = optimal(env, gamma)
pi_star = Q_star.argmax(axis=1)
path = env.rollout(pi_star)
residual = np.abs(V_star - np.where(env.terminal, 0, (env.R + gamma * env.P @ V_star).max(axis=1))).max()
fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.0))
env.plot(ax[0], values=V_star, path=path, title=rf"$V^*$ and the optimal path ($\gamma={gamma}$)")
env.plot(ax[1], policy=pi_star, path=path, title="optimal action in every state")
plt.tight_layout(); plt.show()
print(f"V*(start) = {V_star[env.start]:.3f}, moves = {len(path) - 1}, Bellman residual = {residual:.1e}")
assert np.isclose(V_star[env.start], -27.502, atol=1e-3) and len(path) - 1 == 32 == env.steps_to_goal()[env.start]
'''),

md(r"""
The optimal path takes 32 moves, the same as a breadth-first search of the joint-space graph, and
$V^*(\text{start})=-(1-0.99^{32})/0.01=-27.50$. The path on the real model:
"""),

code(r'''
frames = [0, 8, 16, 24, 32]
filmstrip([env.render(env.q_of(path[k]), 300, 300) for k in frames], [f"move {k}" for k in frames])
'''),

md(r"""
## 7. Worked examples

> **Example 19.1.1.1 — a return.** Rewards $-1,-1,-10,-1$ followed by termination, with $\gamma=0.9$:
> $G_0=-1-0.9-8.1-0.729=-10.73$.

> **Example 19.1.1.2 — solving a Bellman equation by hand.** One state $s$ and a terminal state. The only action reaches the terminal
> state with probability 0.2 (reward 0) and otherwise stays (reward $-1$). With $\gamma=1$:
> $V=0.2\cdot0+0.8\,(-1+V)$, so $0.2V=-0.8$ and $V=-4$: the expected number of failed attempts before success.

> **Example 19.1.1.3 — discount and horizon.** For the 32-move path, $V^*(\text{start})$ is $-9.66$ for $\gamma=0.9$, $-27.50$ for
> $\gamma=0.99$ and $-32$ for $\gamma=1$.
"""),

code(r'''
assert np.isclose(np.sum(np.array([-1, -1, -10, -1]) * 0.9 ** np.arange(4)), -10.73, atol=0.005)
assert np.isclose(-0.8 / 0.2, -4.0)
for g, want in ((0.9, -9.66), (0.99, -27.50)):
    assert np.isclose(-(1 - g ** 32) / (1 - g), want, atol=0.005)
    assert np.isclose(optimal(env, g)[0][env.start], want, atol=0.005)
print("worked examples verified")
'''),

md(r"""
## 8. Common mistakes, summary and exercises

> **Common mistake.** Treating the reward as a description of *how* to do the task. The agent maximises exactly what is written; a
> reward for being near the target, instead of reaching it, can be collected for ever by hovering.

> **Common mistake.** Choosing a state that is not Markov, such as one camera image for a moving object, and expecting a policy of
> that state to be optimal.

> **Common mistake.** Confusing $R(s,a)$, one step of reward, with $V(s)$, the whole future.

| Item | Result |
|:--|:--|
| return | $G_t=r_{t+1}+\gamma G_{t+1}$ |
| policy values | $V^\pi=(I-\gamma P_\pi)^{-1}r_\pi$ |
| optimality | $V^*(s)=\max_a[R(s,a)+\gamma\sum_{s'}P(s'\mid s,a)V^*(s')]$ |
| optimal policy | greedy with respect to $Q^*$ |

| If | then use |
|:--|:--|
| $P$ and $R$ are known and the state space is small | dynamic programming (19.3) |
| only samples are available | Monte Carlo and temporal-difference methods (19.4) |
| the state space is large or continuous | function approximation and deep RL (19.5 onwards) |

## Exercises

**19.1.1.1** How many steps ahead does the weight $\gamma^k$ fall below one half for $\gamma=0.99$?

<details><summary>Answer</summary>

$k>\ln 0.5/\ln 0.99=68.97$, so at $k=69$.
</details>

**19.1.1.2** Two states A and B. In A, action *stay* gives reward 0 and stays; action *go* gives reward 1 and moves to B. B gives
reward 0 for ever. With $\gamma=0.9$, find $V^*(A)$. What changes if *stay* gives reward $0.2$?

<details><summary>Answer</summary>

Going gives 1; staying for ever gives 0. So $V^*(A)=1$. With reward 0.2, staying for ever gives $0.2/(1-0.9)=2>1$, so
$V^*(A)=2$ and the optimal action changes.
</details>

**19.1.1.3** Show that adding a constant $c$ to every reward of a **continuing** task adds $c/(1-\gamma)$ to every $V^\pi$. Why can
the same change alter the optimal policy of the arm task?

<details><summary>Answer</summary>

$G_t'=\sum_k\gamma^k(r_{t+k+1}+c)=G_t+c/(1-\gamma)$, the same for all policies, so their order is unchanged. In an episodic task the
number of terms depends on the policy. With $c=+2$ every move would be rewarded and the arm would avoid the goal.
</details>

**19.1.1.4** Compute $V^*(\text{start})$ of the arm for $\gamma=0.95$.

<details><summary>Answer</summary>

$-(1-0.95^{32})/0.05=-16.13$.
</details>

**19.1.1.5** The arm is now torque controlled and a command lasts 20 ms. Is $(q_1,q_2)$ a Markov state?

<details><summary>Answer</summary>

No. The motion over the next 20 ms depends on the joint velocities, which the angles do not determine. The state must be
$(q,\dot q)$, and any significant actuator delay must be added as well.
</details>
"""),

code(r'''
assert int(np.ceil(np.log(0.5) / np.log(0.99))) == 69
assert np.isclose(0.2 / (1 - 0.9), 2.0)
assert np.isclose(optimal(env, 0.95)[0][env.start], -16.13, atol=0.005)
print("exercise answers verified")
'''),

md(r"""
## Further reading and lectures

* Sutton and Barto, Chapter 3 (finite Markov decision processes).
* """ + f"[David Silver, Lecture 1]({YT}2pWv7GOvuf0) and [Lecture 2]({YT}lfHX2hHRMVQ) · "
        f"[DeepMind x UCL 1/13]({YT}TCCjZe0y4Qc) · [Berkeley CS 185/285 Lecture 4]({YT}FcpIul7rAEE)." + r"""
* The full playlists are on the [subject page](../README.md).
"""),

nav_for("19.1.1"),
]

if __name__ == "__main__":
    build(cells, PATH)
