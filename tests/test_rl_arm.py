import numpy as np
import pytest

pytest.importorskip("mujoco")
from rgkit.rl_arm import ArmGrid  # noqa: E402


@pytest.fixture(scope="module")
def env():
    return ArmGrid()


def value_iteration(env, gamma=1.0, sweeps=2000):
    V = np.zeros(env.n_states)
    for _ in range(sweeps):
        Q = env.R + gamma * env.P @ V
        new = np.where(env.terminal, 0.0, Q.max(axis=1))
        if np.max(np.abs(new - V)) < 1e-10:
            return new, Q
        V = new
    return V, Q


def test_transition_probabilities_and_rewards(env):
    totals = env.P.sum(axis=2)
    assert np.allclose(totals[~env.terminal], 1.0) and np.allclose(totals[env.terminal], 0.0)
    assert set(np.unique(env.reward)) <= {env.step_reward, env.hit_reward}
    assert not env.collides[env.next_state[~env.collides]].any()


def test_optimal_value_equals_minus_shortest_path_length(env):
    V, Q = value_iteration(env)
    steps = env.steps_to_goal()
    free = ~env.collides
    assert (steps[free] >= 0).all()
    assert np.allclose(V[free], -steps[free])
    path = env.rollout(Q.argmax(axis=1))
    assert env.goal[path[-1]] and len(path) - 1 == steps[env.start]
    assert not env.collides[path].any()


def test_slip_gives_stochastic_transitions_that_sum_to_one():
    env = ArmGrid(slip=0.2)
    assert np.allclose(env.P.sum(axis=2)[~env.terminal], 1.0)
    assert (env.P.max(axis=2)[~env.terminal] < 1.0).any()
    rng = np.random.default_rng(0)
    outcomes = {env.step(env.start, 0, rng)[0] for _ in range(300)}
    assert len(outcomes) > 1
