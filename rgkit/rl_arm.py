"""A grid-world Markov decision process on the joint space of the real Dynamixel 2R arm.

The states are joint angles on a grid, the actions move one joint by one grid step, and an obstacle in the plane of
motion is tested against the two links of the model. Used by the reinforcement learning notebooks (Subject 19).
"""

from __future__ import annotations

from collections import deque

import numpy as np

from . import robots

__all__ = ["ArmGrid", "ACTIONS", "ACTION_NAMES"]

ACTIONS = ((1, 0), (-1, 0), (0, 1), (0, -1))
ACTION_NAMES = ("q1+", "q1-", "q2+", "q2-")


def _segment_distance(p, a, b):
    ab = b - a
    t = np.clip(np.dot(p - a, ab) / np.dot(ab, ab), 0.0, 1.0)
    return float(np.linalg.norm(p - (a + t * ab)))


class ArmGrid:
    """The 2R arm reaching task.

    Parameters give the grid size, the target of the tool point and the obstacle disc ``(x, z, radius)`` in the
    plane of motion, and the rewards. With probability ``slip`` the executed action is drawn uniformly instead of the
    chosen one. A move into a colliding configuration is refused: the arm stays and receives ``hit_reward``.
    Reaching the target ends the episode.
    """

    def __init__(self, n1=23, n2=31, target=(0.30, 0.45), tol=0.03, obstacle=(0.17, 0.33, 0.04),
                 link_radius=0.02, slip=0.0, step_reward=-1.0, hit_reward=-10.0, start=(-60.0, -30.0)):
        from . import mujoco_utils as mju

        mj = mju.mujoco
        self.model, self.data = robots.load_robot("2r")
        self.q1 = np.linspace(*self.model.jnt_range[0], n1)
        self.q2 = np.linspace(*self.model.jnt_range[1], n2)
        self.shape = (n1, n2)
        self.n_states, self.n_actions = n1 * n2, len(ACTIONS)
        self.target = np.array(target, float)
        self.obstacle = np.array(obstacle, float)
        self.slip, self.step_reward, self.hit_reward = float(slip), float(step_reward), float(hit_reward)

        end = self.model.site("end").id
        weight = [g for g in range(self.model.ngeom) if self.model.geom_dataid[g] >= 0
                  and "weight" in mj.mj_id2name(self.model, mj.mjtObj.mjOBJ_MESH, self.model.geom_dataid[g])]
        self.tool_radius = float(self.model.geom_size[weight].max())     # the weight disc carried at the tool point
        self.tip = np.zeros((self.n_states, 2))          # tool point (x, z) of every state
        self.collides = np.zeros(self.n_states, bool)
        for s in range(self.n_states):
            self.data.qpos[:] = self.q_of(s)
            mj.mj_kinematics(self.model, self.data)
            mj.mj_comPos(self.model, self.data)
            shoulder, elbow = (self.data.xanchor[k][[0, 2]].copy() for k in (0, 1))
            tip = self.data.site_xpos[end][[0, 2]].copy()
            self.tip[s] = tip
            links = min(_segment_distance(self.obstacle[:2], shoulder, elbow),
                        _segment_distance(self.obstacle[:2], elbow, tip)) - link_radius
            tool = float(np.linalg.norm(self.obstacle[:2] - tip)) - self.tool_radius
            self.collides[s] = min(links, tool) < self.obstacle[2]
        self.goal = (np.linalg.norm(self.tip - self.target, axis=1) <= tol) & ~self.collides
        if not self.goal.any():
            raise ValueError("no collision-free grid state reaches the target")
        q_start = np.radians(start)
        self.start = self.index(int(np.argmin(abs(self.q1 - q_start[0]))), int(np.argmin(abs(self.q2 - q_start[1]))))
        if self.collides[self.start]:
            raise ValueError("the start state collides")

        # deterministic outcome of each (state, action), then the transition probabilities with slip
        self.next_state = np.zeros((self.n_states, self.n_actions), int)
        self.reward = np.zeros((self.n_states, self.n_actions))
        for s in range(self.n_states):
            i, j = divmod(s, n2)
            for a, (di, dj) in enumerate(ACTIONS):
                t = self.index(min(max(i + di, 0), n1 - 1), min(max(j + dj, 0), n2 - 1))
                hit = self.collides[t]
                self.next_state[s, a] = s if hit else t
                self.reward[s, a] = self.hit_reward if hit else self.step_reward
        mix = (1 - self.slip) * np.eye(self.n_actions) + self.slip / self.n_actions     # chosen -> executed
        self.R = self.reward @ mix.T
        self.P = np.zeros((self.n_states, self.n_actions, self.n_states))
        rows = np.arange(self.n_states)
        for chosen in range(self.n_actions):
            for done in range(self.n_actions):
                np.add.at(self.P[:, chosen, :], (rows, self.next_state[:, done]), mix[chosen, done])
        # goal states end an episode; colliding states can never be entered. Neither has a successor, so both have value 0.
        self.terminal = self.goal | self.collides
        self.P[self.terminal] = 0.0
        self.R[self.terminal] = 0.0

    # ── indexing ─────────────────────────────────────────────────────────────
    def index(self, i, j):
        return i * self.shape[1] + j

    def q_of(self, s):
        i, j = divmod(int(s), self.shape[1])
        return np.array([self.q1[i], self.q2[j]])

    # ── sampling interface ───────────────────────────────────────────────────
    def step(self, s, a, rng):
        """Sample one transition: ``(next_state, reward, done)``."""
        if self.slip and rng.random() < self.slip:
            a = rng.integers(self.n_actions)
        t = int(self.next_state[s, a])
        return t, float(self.reward[s, a]), bool(self.goal[t])

    def rollout(self, policy, s=None, max_steps=200, rng=None):
        """Follow ``policy`` (action per state) from ``s``; return the visited states."""
        rng = rng or np.random.default_rng(0)
        s = self.start if s is None else s
        path = [s]
        while not self.goal[s] and len(path) <= max_steps:
            s, _, _ = self.step(s, int(policy[s]), rng)
            path.append(s)
        return path

    def steps_to_goal(self):
        """Fewest moves from every state to the goal set (breadth-first search); -1 where unreachable."""
        dist = np.full(self.n_states, -1)
        dist[self.goal] = 0
        queue = deque(np.flatnonzero(self.goal))
        back = [[] for _ in range(self.n_states)]
        for s in range(self.n_states):
            for t in self.next_state[s]:
                if t != s:
                    back[t].append(s)
        while queue:
            t = queue.popleft()
            for s in back[t]:
                if dist[s] < 0 and not self.collides[s]:
                    dist[s] = dist[t] + 1
                    queue.append(s)
        return dist

    # ── pictures ─────────────────────────────────────────────────────────────
    def plot(self, ax, values=None, policy=None, path=None, title="", every=1):
        """Draw the joint space: obstacle cells black, goal green, start as a star."""
        import matplotlib.pyplot as plt

        n1, n2 = self.shape
        d1, d2 = np.degrees(self.q1), np.degrees(self.q2)
        h1, h2 = (d1[1] - d1[0]) / 2, (d2[1] - d2[0]) / 2
        extent = (d1[0] - h1, d1[-1] + h1, d2[0] - h2, d2[-1] + h2)
        blank = np.ones((n2, n1, 3))
        if values is not None:
            v = np.where(self.collides, np.nan, values).reshape(n1, n2).T
            image = ax.imshow(v, origin="lower", extent=extent, aspect="auto", cmap="viridis")
            plt.colorbar(image, ax=ax, shrink=0.85)
        else:
            ax.imshow(blank, origin="lower", extent=extent, aspect="auto")
        paint = np.zeros((n2, n1, 4))
        paint[self.collides.reshape(n1, n2).T] = (0.1, 0.1, 0.1, 1.0)
        paint[self.goal.reshape(n1, n2).T] = (0.2, 0.8, 0.3, 1.0)
        ax.imshow(paint, origin="lower", extent=extent, aspect="auto")
        if policy is not None:
            for i in range(0, n1, every):
                for j in range(0, n2, every):
                    s = self.index(i, j)
                    if not (self.collides[s] or self.goal[s]):
                        di, dj = ACTIONS[int(policy[s])]
                        ax.annotate("", xy=(d1[i] + 0.8 * di * h1, d2[j] + 0.8 * dj * h2),
                                    xytext=(d1[i] - 0.8 * di * h1, d2[j] - 0.8 * dj * h2),
                                    arrowprops=dict(arrowstyle="->", lw=0.6, color="0.25" if values is None else "white"))
        if path is not None:
            q = np.degrees([self.q_of(s) for s in path])
            ax.plot(q[:, 0], q[:, 1], color="tab:red", lw=2)
        q0 = np.degrees(self.q_of(self.start))
        ax.plot(q0[0], q0[1], marker="*", color="tab:red", ms=14, mec="white")
        ax.set_xlabel("q1 [deg]")
        ax.set_ylabel("q2 [deg]")
        ax.set_title(title, fontsize=10)
        ax.grid(False)

    def render(self, q, width=360, height=360):
        """Image of the real arm at joint angles ``q`` with the obstacle (red) and the target (green)."""
        from . import mujoco_utils as mju

        mj = mju.mujoco
        self.data.qpos[:] = q
        mj.mj_forward(self.model, self.data)
        renderer = mj.Renderer(self.model, height=height, width=width)
        camera = mj.MjvCamera()
        mj.mjv_defaultFreeCamera(self.model, camera)
        camera.azimuth, camera.elevation, camera.distance = 90, 0, 1.25
        camera.lookat[:] = (-0.02, 0.0, 0.42)
        renderer.update_scene(self.data, camera=camera)

        def add(kind, size, pos, mat, rgba):
            scene = renderer.scene
            mj.mjv_initGeom(scene.geoms[scene.ngeom], kind, np.array(size, float), np.array(pos, float),
                            np.array(mat, float).ravel(), np.array(rgba, np.float32))
            scene.ngeom += 1

        along_y = [[1, 0, 0], [0, 0, -1], [0, 1, 0]]     # cylinder axis perpendicular to the plane of motion
        ox, oz, radius = self.obstacle
        add(mj.mjtGeom.mjGEOM_CYLINDER, [radius, 0.03, 0], [ox, 0.0, oz], along_y, [0.85, 0.2, 0.2, 1])
        add(mj.mjtGeom.mjGEOM_SPHERE, [0.015, 0, 0], [self.target[0], 0.0, self.target[1]], np.eye(3), [0.1, 0.75, 0.2, 1])
        image = renderer.render().copy()
        renderer.close()
        return image
