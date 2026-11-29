import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from rgkit.diagrams import Diagram


def test_edge_points_lie_on_node_boundaries():
    d = Diagram()
    d.box("r", 0, 0, "block", w=2.0, h=1.0)
    d.box("e", 5, 0, "state", w=2.0, h=1.0, kind="state")
    d.box("m", 0, 5, "?", w=2.0, h=1.0, kind="decision")
    assert np.allclose(d.edge_point("r", (10, 0)), (1.0, 0.0))
    assert np.allclose(d.edge_point("r", (0, 10)), (0.0, 0.5))
    x, y = d.edge_point("e", (8, 3)) - np.array([5.0, 0.0])
    assert np.isclose((x / 1.0) ** 2 + (y / 0.5) ** 2, 1.0)
    x, y = d.edge_point("m", (3, 7)) - np.array([0.0, 5.0])
    assert np.isclose(abs(x) / 1.0 + abs(y) / 0.5, 1.0)
    plt.close("all")


def test_arrow_starts_and_ends_on_boundaries_and_follows_waypoints():
    d = Diagram()
    d.box("a", 0, 0, w=2.0, h=1.0)
    d.box("b", 6, 0, w=2.0, h=1.0)
    straight = d.arrow("a", "b", "u")
    assert np.allclose(straight[0], (1.0, 0.0)) and np.allclose(straight[-1], (5.0, 0.0))
    loop = d.arrow("b", "a", via=[(6, -2), (0, -2)])
    assert len(loop) == 4
    assert np.allclose(loop[0], (6.0, -0.5)) and np.allclose(loop[-1], (0.0, -0.5))
    assert d.ax.get_ylim()[0] <= -2.0
    plt.close("all")
