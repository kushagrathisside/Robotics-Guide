"""Block diagrams, flowcharts and graphs drawn with matplotlib, in one style for every notebook.

>>> d = Diagram()
>>> d.box("c", 2, 0, "controller")
>>> d.box("p", 5, 0, "plant")
>>> d.arrow("c", "p", "u")
"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Ellipse, FancyBboxPatch, Polygon

__all__ = ["Diagram"]

EDGE = "#1f3b63"
FILLS = {"block": "#eaf1fb", "soft": "#eaf6ee", "state": "#fff6e0", "decision": "#fdeeee", "note": "#f4f4f4"}


class Diagram:
    """A canvas on which boxes are placed by their centre and joined by arrows."""

    def __init__(self, figsize=(9.0, 3.2), ax=None, fontsize=10):
        if ax is None:
            _, ax = plt.subplots(figsize=figsize)
        self.ax = ax
        self.fontsize = fontsize
        self.nodes = {}
        ax.set_aspect("equal")
        ax.axis("off")

    # ── nodes ────────────────────────────────────────────────────────────────
    def box(self, key, x, y, text="", w=1.9, h=0.8, kind="block"):
        """Add a node. ``kind`` is block, soft (rounded), state (ellipse), decision (diamond) or note."""
        fill = FILLS[kind]
        if kind == "state":
            patch, shape = Ellipse((x, y), w, h, fc=fill, ec=EDGE, lw=1.1), "ellipse"
        elif kind == "decision":
            patch = Polygon([(x - w / 2, y), (x, y + h / 2), (x + w / 2, y), (x, y - h / 2)], fc=fill, ec=EDGE, lw=1.1)
            shape = "diamond"
        else:
            rounding = 0.22 if kind == "soft" else 0.06
            patch = FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle=f"round,pad=0,rounding_size={rounding}",
                                   fc=fill, ec=EDGE, lw=1.1)
            shape = "rect"
        self.ax.add_patch(patch)
        self.ax.text(x, y, text, ha="center", va="center", fontsize=self.fontsize, zorder=3)
        self.nodes[key] = (np.array([x, y], float), w, h, shape)
        self._grow(x - w / 2, y - h / 2, x + w / 2, y + h / 2)
        return key

    def sum(self, key, x, y, r=0.22, signs=None):
        """Add a summing junction. ``signs`` maps a side ('left', 'right', 'top', 'bottom') to '+' or '−'."""
        self.ax.add_patch(Circle((x, y), r, fc="white", ec=EDGE, lw=1.1))
        offsets = {"left": (-1.7, 0.9), "right": (1.7, 0.9), "top": (0.9, 1.7), "bottom": (0.9, -1.7)}
        for side, sign in (signs or {}).items():
            dx, dy = offsets[side]
            self.ax.text(x + dx * r, y + dy * r, sign, ha="center", va="center", fontsize=self.fontsize)
        self.nodes[key] = (np.array([x, y], float), 2 * r, 2 * r, "ellipse")
        self._grow(x - 2 * r, y - 2 * r, x + 2 * r, y + 2 * r)
        return key

    # ── geometry ─────────────────────────────────────────────────────────────
    def edge_point(self, key, towards):
        """Point where the segment from the centre of ``key`` to ``towards`` leaves the node."""
        c, w, h, shape = self.nodes[key]
        d = np.asarray(towards, float) - c
        if np.allclose(d, 0):
            return c
        a, b = w / 2, h / 2
        if shape == "ellipse":
            s = 1.0 / np.hypot(d[0] / a, d[1] / b)
        elif shape == "diamond":
            s = 1.0 / (abs(d[0]) / a + abs(d[1]) / b)
        else:
            s = min(a / abs(d[0]) if d[0] else np.inf, b / abs(d[1]) if d[1] else np.inf)
        return c + s * d

    def _point(self, p):
        return self.nodes[p][0] if isinstance(p, str) else np.asarray(p, float)

    # ── connections ──────────────────────────────────────────────────────────
    def arrow(self, a, b, text="", via=(), dashed=False, color=EDGE, head=True, text_offset=(0.0, 0.18), curve=0.0):
        """Join two nodes or points, optionally through the waypoints ``via``. Returns the polyline drawn."""
        pts = [self._point(a)] + [np.asarray(v, float) for v in via] + [self._point(b)]
        if isinstance(a, str):
            pts[0] = self.edge_point(a, pts[1])
        if isinstance(b, str):
            pts[-1] = self.edge_point(b, pts[-2])
        style = dict(color=color, lw=1.2, ls="--" if dashed else "-")
        for p, q in zip(pts[:-2], pts[1:-1]):
            self.ax.plot([p[0], q[0]], [p[1], q[1]], **style)
        self.ax.annotate("", xy=pts[-1], xytext=pts[-2],
                         arrowprops=dict(arrowstyle="-|>" if head else "-", color=color, lw=1.2,
                                         ls="--" if dashed else "-", shrinkA=0, shrinkB=0,
                                         connectionstyle=f"arc3,rad={curve}"))
        if text:
            k = (len(pts) - 1) // 2
            m = (pts[k] + pts[k + 1]) / 2 + np.asarray(text_offset)
            self.ax.text(m[0], m[1], text, ha="center", va="center", fontsize=self.fontsize - 0.5, color=color)
        for p in pts:
            self._grow(p[0], p[1], p[0], p[1])
        return pts

    def label(self, x, y, text, **kw):
        kw.setdefault("fontsize", self.fontsize)
        kw.setdefault("ha", "center")
        kw.setdefault("va", "center")
        self.ax.text(x, y, text, **kw)
        self._grow(x - 0.3, y - 0.2, x + 0.3, y + 0.2)

    # ── limits ───────────────────────────────────────────────────────────────
    def _grow(self, x0, y0, x1, y1):
        if not hasattr(self, "_lim"):
            self._lim = [x0, y0, x1, y1]
        else:
            lim = self._lim
            self._lim = [min(lim[0], x0), min(lim[1], y0), max(lim[2], x1), max(lim[3], y1)]
        pad = 0.25
        self.ax.set_xlim(self._lim[0] - pad, self._lim[2] + pad)
        self.ax.set_ylim(self._lim[1] - pad, self._lim[3] + pad)
