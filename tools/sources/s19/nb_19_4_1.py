import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))   # repository root
from tools.nbbuild import md, code, SETUP, header, nav_for, build

COURSE = "Reinforcement and Imitation Learning"
CHAPTER = "Chapter 19.4 — Model-free prediction and control"
PATH = ("05-learning-and-embodied-ai/19-reinforcement-and-imitation-learning/"
        "04-model-free-prediction-and-control/19.4.1-learning-without-a-model.ipynb")
YT = "https://www.youtube.com/watch?v="

cells = [
header(COURSE, CHAPTER, "19.4.1", "Learning without a Model", PATH, [
    ("Level", "Foundation (undergraduate)"),
    ("Primary reading", "[Sutton and Barto](http://incompleteideas.net/book/the-book-2nd.html), Chapters 5 to 7"),
    ("Lectures", f"[David Silver, Lecture 4]({YT}PnHCvfgC_ZA) and [Lecture 5]({YT}0g4j2k_Ggc4) · "
                 f"[DeepMind x UCL 5/13]({YT}eaWfWoVUTEw), [6/13]({YT}t9uf9cuogBo), [11/13]({YT}u84MFu1nG4g)"),
    ("Prerequisites", "Notebooks 19.1.1 and 19.3.1"),
    ("Study time", "about 2.5 hours"),
], """\
Without a model, an agent learns from the transitions it experiences. This notebook develops Monte Carlo and temporal-difference
prediction, then SARSA, Q-learning and Expected SARSA for control, and compares them on the two-joint arm task, whose exact
solution is known from dynamic programming."""),

md(r"""
## Learning objectives

1. Estimate a value function from sampled episodes by Monte Carlo and temporal-difference methods.
2. Explain the trade-off between multi-step and one-step targets.
3. State SARSA, Q-learning and Expected SARSA and classify them as on- or off-policy.
4. Explain the role of exploration and of initial values.
5. Compare learned policies with the optimal one.

## Contents

1. [From a model to samples](#1.-From-a-model-to-samples)
2. [Monte Carlo and temporal-difference prediction](#2.-Monte-Carlo-and-temporal-difference-prediction)
3. [Control](#3.-Control)
4. [Learning the arm task](#4.-Learning-the-arm-task)
5. [Exploration and initial values](#5.-Exploration-and-initial-values)
6. [Convergence](#6.-Convergence)
7. [Worked examples](#7.-Worked-examples)
8. [Common mistakes, summary and exercises](#8.-Common-mistakes,-summary-and-exercises)
"""),

code(SETUP + r'''
from rgkit.diagrams import Diagram
from rgkit.rl_arm import ArmGrid
from rgkit import robots

env = ArmGrid()                                          # the arm task of Notebook 19.1.1 (real Dynamixel 2R model)
GAMMA = 0.99
V = np.zeros(env.n_states)
for _ in range(100):                                     # exact solution, for reference (Notebook 19.3.1)
    Q_star = env.R + GAMMA * env.P @ V
    V = np.where(env.terminal, 0.0, Q_star.max(axis=1))
display(Markdown(robots.describe("2r")))
'''),

md(r"""
## 1. From a model to samples

Dynamic programming needed $P(s'\mid s,a)$. Here the learner only calls the environment: it gives $s$ and $a$ and receives one
sample $(r,s')$. Two problems arise: **prediction**, estimating $V^\pi$ for a given policy, and **control**, finding a good policy.

## 2. Monte Carlo and temporal-difference prediction

Both move the estimate towards a **target** with step size $\alpha$:

$$
V(s_t)\leftarrow V(s_t)+\alpha\,\big[\text{target}-V(s_t)\big].
$$

| Method | Target | Property |
|:--|:--|:--|
| Monte Carlo | $G_t$, the return observed to the end of the episode | unbiased, high variance, waits for the end |
| TD(0) | $r_{t+1}+\gamma V(s_{t+1})$ | biased by the current estimate, low variance, learns at once |
| $n$-step TD | $r_{t+1}+\dots+\gamma^{n-1}r_{t+n}+\gamma^nV(s_{t+n})$ | between the two |

The **TD error** is $\delta_t=r_{t+1}+\gamma V(s_{t+1})-V(s_t)$. Updating towards an estimate is called **bootstrapping**.
"""),

code(r'''
d = Diagram(figsize=(10, 2.4), fontsize=9)
for row, (label, upto) in enumerate((("TD(0)", 1), ("3-step", 3), ("Monte Carlo", 5))):
    y = -0.8 * row
    d.label(-1.4, y, label)
    for k in range(6):
        d.box(f"{row}-{k}", 1.3 * k, y, "end" if k == 5 else f"$s_{{t+{k}}}$" if k else "$s_t$", w=0.75, h=0.5,
              kind="soft" if k <= upto else "note")
        if k:
            d.arrow(f"{row}-{k - 1}", f"{row}-{k}", f"$r_{{{k}}}$" if k <= upto else "", color="#1f3b63" if k <= upto else "#bbbbbb")
plt.show()
'''),

md(r"""
Green states and dark rewards enter the target; an $n$-step target stops after $n$ rewards and uses $V$ there.

To compare them, evaluate a fixed policy whose true value is computable: the optimal policy with a random move 20 % of the time.
"""),

code(r'''
eps = 0.2
pi = np.full((env.n_states, 4), eps / 4)
pi[np.arange(env.n_states), Q_star.argmax(axis=1)] += 1 - eps
V_pi = np.linalg.solve(np.eye(env.n_states) - GAMMA * np.einsum("sa,sat->st", pi, env.P), np.sum(pi * env.R, axis=1))

def episode(rng):
    s, states, rewards = env.start, [env.start], []
    while True:
        s, r, done = env.step(s, int(rng.choice(4, p=pi[s])), rng)
        states.append(s); rewards.append(r)
        if done or len(rewards) >= 2000:
            return states, rewards

def n_step(n, alpha, episodes, seed):
    """Error of V(start) after each episode. n = 0 means Monte Carlo."""
    rng, V, errors = np.random.default_rng(seed), np.zeros(env.n_states), []
    for _ in range(episodes):
        states, rewards = episode(rng)
        T = len(rewards)
        for t in range(T):
            k = min(T, t + n) if n else T
            G = sum(GAMMA ** (i - t) * rewards[i] for i in range(t, k))
            if k < T:
                G += GAMMA ** (k - t) * V[states[k]]
            V[states[t]] += alpha * (G - V[states[t]])
        errors.append(abs(V[env.start] - V_pi[env.start]))
    return np.array(errors)

curves = {n: np.mean([n_step(n, 0.1, 300, seed) for seed in range(10)], axis=0) for n in (1, 5, 20, 0)}
fig, ax = plt.subplots(figsize=(6.6, 3.4))
for n, e in curves.items():
    ax.plot(e, label="Monte Carlo" if n == 0 else f"{n}-step TD")
ax.set_xlabel("episode"); ax.set_ylabel("error of V(start)"); ax.set_title(f"true value {V_pi[env.start]:.2f}, mean of 10 runs", fontsize=10)
ax.legend(); plt.show()
final = {n: float(e[-1]) for n, e in curves.items()}
print({("MC" if n == 0 else n): round(v, 2) for n, v in final.items()})
assert final[1] > final[5] > final[20] > final[0]
assert np.allclose([final[1], final[5], final[20], final[0]], [21.14, 3.63, 1.56, 1.23], atol=0.01)
'''),

md(r"""
After 300 episodes the error is 21.1 for TD(0), 3.6 for 5-step, 1.6 for 20-step and 1.2 for Monte Carlo. One-step bootstrapping is
slow here because information travels back only one state per visit along a path of 30 or more moves. This ordering is a property of
this task, not a law: with short episodes and noisy returns, TD often wins. **Eligibility traces**, TD($\lambda$), blend all $n$.

## 3. Control

Control methods learn $Q(s,a)$, since without a model $V$ alone does not say which action to take. They explore with an
**$\varepsilon$-greedy** policy: a random action with probability $\varepsilon$, otherwise a best one.

> **Key result — three one-step control updates.** $Q(s,a)\leftarrow Q(s,a)+\alpha\,[\,r+\gamma\,y-Q(s,a)\,]$ with
>
> * **SARSA** (on-policy): $y=Q(s',a')$ for the action $a'$ actually taken next;
> * **Q-learning** (off-policy): $y=\max_bQ(s',b)$;
> * **Expected SARSA**: $y=\sum_b\pi(b\mid s')\,Q(s',b)$.

**On-policy** methods learn the value of the policy that generates the data. **Off-policy** methods learn about a different one:
Q-learning explores with $\varepsilon$-greedy but learns the values of the greedy policy, $Q^*$.
"""),

code(r'''
def eps_greedy(Q, s, eps, rng):
    if rng.random() < eps:
        return int(rng.integers(4))
    return int(rng.choice(np.flatnonzero(Q[s] == Q[s].max())))

def learn(kind, episodes, alpha=0.5, eps=0.1, seed=0, q0=0.0, max_steps=1000):
    rng = np.random.default_rng(seed)
    Q = np.full((env.n_states, 4), q0)
    lengths, returns = [], []
    for _ in range(episodes):
        s = env.start
        a = eps_greedy(Q, s, eps, rng)
        n, G = 0, 0.0
        while n < max_steps:
            s2, r, done = env.step(s, a, rng)
            a2 = eps_greedy(Q, s2, eps, rng)
            n, G = n + 1, G + r
            if kind == "q":
                y = Q[s2].max()
            elif kind == "sarsa":
                y = Q[s2, a2]
            else:
                y = (1 - eps) * Q[s2].max() + eps * Q[s2].mean()
            Q[s, a] += alpha * (r + (0 if done else GAMMA * y) - Q[s, a])
            s, a = s2, a2
            if done:
                break
        lengths.append(n); returns.append(G)
    return Q, np.array(lengths), np.array(returns)
'''),

md(r"""
## 4. Learning the arm task

Each method learns for 1000 episodes with $\alpha=0.5$, $\varepsilon=0.1$ and $Q_0=0$, five times with different random seeds.
Episodes are cut off after 1000 moves.
"""),

code(r'''
names = {"q": "Q-learning", "sarsa": "SARSA", "expected": "Expected SARSA"}
runs = {k: [learn(k, 1000, seed=seed) for seed in range(5)] for k in names}

fig, ax = plt.subplots(figsize=(7.0, 3.5))
for k, name in names.items():
    mean = np.mean([r[1] for r in runs[k]], axis=0)
    ax.semilogy(np.convolve(mean, np.ones(20) / 20, mode="valid"), label=name)
ax.axhline(32, color="black", ls="--", lw=1, label="optimal (32)")
ax.set_xlabel("episode"); ax.set_ylabel("moves per episode (20-episode mean)"); ax.legend(); plt.show()

summary = {}
for k, name in names.items():
    paths = [env.rollout(r[0].argmax(axis=1), max_steps=300) for r in runs[k]]
    lengths = np.array([r[1][-100:] for r in runs[k]])
    returns = np.array([r[2][-100:] for r in runs[k]])
    summary[k] = dict(online=lengths.mean(), refused=((-returns - lengths) / 9).mean(), greedy=[len(p) - 1 for p in paths],
                      beside=np.mean([sum((env.reward[s] == env.hit_reward).any() for s in p) for p in paths]), path=paths[0])
rows = ["| method | moves per episode, last 100 | refused moves per episode | greedy path length (5 runs) | path cells beside the obstacle |",
        "|:--|--:|--:|:--|--:|"]
rows += [f"| {names[k]} | {s['online']:.1f} | {s['refused']:.2f} | {s['greedy']} | {s['beside']:.1f} |" for k, s in summary.items()]
display(Markdown("\n".join(rows)))
assert summary["q"]["greedy"] == [32] * 5 == summary["expected"]["greedy"]
assert min(summary["sarsa"]["greedy"]) > 32 and summary["sarsa"]["beside"] < summary["q"]["beside"]
assert np.allclose([summary[k]["online"] for k in names], [40.5, 54.0, 40.4], atol=0.05)
'''),

code(r'''
fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
for a, k in zip(ax, names):
    env.plot(a, path=summary[k]["path"], title=f"{names[k]}: greedy path, {len(summary[k]['path']) - 1} moves")
plt.tight_layout(); plt.show()
path = summary["q"]["path"]
filmstrip([env.render(env.q_of(path[k]), 300, 300) for k in range(0, len(path), 8)], [f"move {k}" for k in range(0, len(path), 8)])
'''),

md(r"""
Q-learning and Expected SARSA recover an optimal 32-move path in every run. SARSA's greedy paths are longer, 34 to 40 moves, and
pass beside the obstacle far less often. SARSA values the policy it is **running**, including its random moves, and near the
obstacle those cost $-10$; so it learns to stay away. Q-learning values the greedy policy and cuts close, and therefore bumps the
obstacle more often **while learning**. On a real robot, where a bump costs something, that difference matters.

## 5. Exploration and initial values
"""),

code(r'''
rows = ["| $\\varepsilon$ | moves per episode, last 100 | greedy path (3 runs) |", "|--:|--:|:--|"]
online = {}
for e in (0.01, 0.1, 0.3):
    res = [learn("q", 1000, eps=e, seed=seed) for seed in range(3)]
    online[e] = np.mean([r[1][-100:].mean() for r in res])
    greedy = [len(env.rollout(r[0].argmax(axis=1), max_steps=300)) - 1 for r in res]
    assert greedy == [32, 32, 32]
    rows.append(f"| {e} | {online[e]:.1f} | {greedy} |")
display(Markdown("\n".join(rows)))
assert np.allclose([online[0.01], online[0.3]], [32.6, 53.5], atol=0.05)

Q_pess, lengths_pess, _ = learn("q", 100, q0=-200.0, seed=0)
print(f"initial value -200: episodes that reached the goal in 100 tries: {int((lengths_pess < 1000).sum())}")
assert (lengths_pess == 1000).all()
'''),

md(r"""
Even $\varepsilon=0.01$ finds the optimal path, because $Q_0=0$ is **optimistic**: every true value is negative, so each untried
action looks better than the tried ones and gets tried. With the **pessimistic** start $Q_0=-200$, an action that has been tried
looks better than every untried one, the greedy choice repeats it, and the goal is never reached in these 100 episodes. Initial values
are part of the exploration strategy (Chapter 19.2).

## 6. Convergence

For finite MDPs, tabular Q-learning converges to $Q^*$ with probability 1 if every state–action pair is visited infinitely often
and the step sizes satisfy the **Robbins–Monro** conditions

$$
\sum_k\alpha_k=\infty,\qquad\sum_k\alpha_k^2<\infty
$$

(Watkins and Dayan, 1992). SARSA converges to $Q^*$ if in addition its policy becomes greedy in the limit. A constant $\alpha$ does
not meet the second condition; it keeps tracking, which is useful when the world changes. These results do **not** carry over to
function approximation: off-policy learning, bootstrapping and approximation together can diverge, the **deadly triad** (19.5).

## 7. Worked examples

> **Example 19.4.1.1 — a Q-learning update.** $Q(s,a)=-5$, $r=-1$, $\max_bQ(s',b)=-3$, $\gamma=0.99$, $\alpha=0.5$:
> target $=-1+0.99(-3)=-3.97$, new value $=-5+0.5(1.03)=-4.485$.

> **Example 19.4.1.2 — SARSA for the same transition,** where the next action taken has $Q(s',a')=-7$: target $=-7.93$, new value
> $=-6.465$. The same experience raises the Q-learning estimate and lowers the SARSA one.
"""),

code(r'''
assert np.isclose(-5 + 0.5 * (-1 + 0.99 * -3 - -5), -4.485)
assert np.isclose(-5 + 0.5 * (-1 + 0.99 * -7 - -5), -6.465)
print("worked examples verified")
'''),

md(r"""
## 8. Common mistakes, summary and exercises

> **Common mistake.** Bootstrapping from a terminal state. The target of the last transition is $r$ alone.

> **Common mistake.** Treating a time-limit cut-off as a terminal state. The episode stopped, but the state still has a value.

> **Common mistake.** Comparing methods on one random seed. Report several seeds and the spread.

> **Common mistake.** Judging the learned policy by the returns seen during training; evaluate the policy you will deploy.

| Method | Target | Policy learned about |
|:--|:--|:--|
| Monte Carlo | observed return | the behaviour policy |
| TD(0) | $r+\gamma V(s')$ | the behaviour policy |
| SARSA | $r+\gamma Q(s',a')$ | on-policy |
| Q-learning | $r+\gamma\max_bQ(s',b)$ | greedy (off-policy) |
| Expected SARSA | $r+\gamma\,\mathbb E_\pi Q(s',\cdot)$ | either |

## Exercises

**19.4.1.1** With $V$ held fixed, show that $G_t-V(s_t)=\sum_{k\ge0}\gamma^k\delta_{t+k}$ for an episode that terminates.

<details><summary>Answer</summary>

$\sum_k\gamma^k\delta_{t+k}=\sum_k\gamma^k r_{t+k+1}+\sum_k\gamma^{k+1}V(s_{t+k+1})-\sum_k\gamma^kV(s_{t+k})$. The last two sums
telescope to $-V(s_t)$, the terminal value being zero.
</details>

**19.4.1.2** Does $\alpha_k=1/k$ satisfy the Robbins–Monro conditions? Does $\alpha_k=1/k^2$?

<details><summary>Answer</summary>

$1/k$ does: the harmonic series diverges and $\sum1/k^2$ converges. $1/k^2$ does not: $\sum1/k^2$ is finite, so learning can stop
before reaching the answer.
</details>

**19.4.1.3** Why is Q-learning off-policy even when it behaves $\varepsilon$-greedily?

<details><summary>Answer</summary>

Its target uses $\max_bQ(s',b)$, the value of the greedy policy, whatever action the behaviour policy takes next.
</details>

**19.4.1.4** Under an $\varepsilon$-greedy policy with $\varepsilon=0.2$, $Q(s',\cdot)=(-4,-6,-6,-8)$. Compute the Expected SARSA
value $y$.

<details><summary>Answer</summary>

$y=0.8(-4)+0.2\cdot\tfrac14(-24)=-3.2-1.2=-4.4$.
</details>
"""),

code(r'''
q = np.array([-4.0, -6, -6, -8])
assert np.isclose(0.8 * q.max() + 0.2 * q.mean(), -4.4)
print("exercise answers verified")
'''),

md(r"""
## Further reading and lectures

* Sutton and Barto, Chapters 5, 6, 7 and 12. C. Watkins and P. Dayan, *Q-learning*, Machine Learning, 1992.
* """ + f"[David Silver, Lecture 4]({YT}PnHCvfgC_ZA), [Lecture 5]({YT}0g4j2k_Ggc4) · "
        f"[DeepMind x UCL 2/13: exploration and control]({YT}aQJP3Z2Ho8U) · [Berkeley CS 185/285, Lecture 7]({YT}PCOyNjwyFvk)." + r"""
"""),

nav_for("19.4.1"),
]

if __name__ == "__main__":
    build(cells, PATH)
