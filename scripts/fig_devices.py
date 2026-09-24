"""Teaching figure: the three devices as they are built, with the gain fiber shaded by the
signal power the model computes along it. Run: .venv/bin/python scripts/fig_devices.py"""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch, Polygon
from matplotlib.colors import LinearSegmentedColormap
from fiberlaser import Fiber, Model

OUT = Path(__file__).resolve().parents[1] / "docs" / "img"
plt.rcParams.update({"font.size": 10, "savefig.dpi": 170})
BLUE, RED, GREY, ORANGE = "#1b3a5b", "#b03a2e", "#777777", "#d98200"
CMAP = LinearSegmentedColormap.from_list("sig", ["#f4f4f4", "#f2c9c4", RED])

F = Fiber()
L, PP, SEED = 12.0, 1500.0, 20.0
m = Model(F)
cases = [
    ("(a) amplifier, co-pumped", m.amplifier(L, PP, SEED), "co"),
    ("(b) amplifier, counter-pumped", m.amplifier(L, PP, SEED, counter=True), "counter"),
    ("(c) oscillator", m.oscillator(L, PP), "osc"),
]


def box(ax, x, w, label, color=BLUE, y=0.0, h=0.8, fs=8.5):
    ax.add_patch(Rectangle((x, y - h / 2), w, h, fc="white", ec=color, lw=1.4))
    ax.text(x + w / 2, y, label, ha="center", va="center", fontsize=fs, color=color)


def arrow(ax, p0, p1, color, lw=1.6):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=11, color=color, lw=lw))


def grating(ax, x, label):
    for i in range(7):
        ax.plot([x + 0.08 * i, x + 0.08 * i], [-0.28, 0.28], color=ORANGE, lw=1.3)
    ax.text(x + 0.25, -0.62, label, ha="center", va="top", fontsize=8.5, color=ORANGE)


def pumps(ax, xc, label="pump diodes\n976 nm, 1.5 kW"):
    for dx in (-0.35, 0.0, 0.35):
        ax.add_patch(Rectangle((xc + dx - 0.13, 1.25), 0.26, 0.32, fc="#dde6f0", ec=BLUE, lw=1))
        ax.plot([xc + dx, xc], [1.25, 0.42], color=BLUE, lw=1)
    ax.text(xc, 1.7, label, ha="center", va="bottom", fontsize=8.5, color=BLUE)


def gain_fiber(ax, x0, x1, sol):
    s = sol.sig_fwd + sol.sig_bwd
    s = s / s.max()
    zz = np.linspace(0, 1, 200)
    vals = np.interp(zz, sol.z / sol.z[-1], s)
    ax.imshow(vals[None, :], extent=(x0, x1, -0.2, 0.2), aspect="auto", cmap=CMAP, vmin=0, vmax=1,
              zorder=1)
    ax.add_patch(Rectangle((x0, -0.2), x1 - x0, 0.4, fc="none", ec="k", lw=1, zorder=2))
    ax.text((x0 + x1) / 2, -0.55, "12 m Yb-doped fiber (shade = signal power)", ha="center",
            va="top", fontsize=8.5)


fig, axes = plt.subplots(3, 1, figsize=(11, 7.6))
for ax, (title, sol, kind) in zip(axes, cases):
    ax.set_xlim(0, 13.2); ax.set_ylim(-1.2, 2.9); ax.axis("off")
    ax.text(0, 2.85, title, fontsize=11, fontweight="bold", va="top")
    if kind == "co":
        box(ax, 0.0, 1.3, "seed laser\n20 W, 1080 nm", RED)
        box(ax, 1.7, 1.0, "isolator", GREY)
        box(ax, 3.1, 1.2, "pump\ncombiner"); pumps(ax, 3.7)
        gain_fiber(ax, 4.7, 10.5, sol)
        arrow(ax, (1.3, 0), (1.7, 0), RED); arrow(ax, (2.7, 0), (3.1, 0), RED)
        arrow(ax, (4.3, 0), (4.7, 0), RED); arrow(ax, (10.5, 0), (12.6, 0), RED, 2.6)
        ax.text(12.9, 0, f"{sol.p_out:.0f} W", va="center", fontsize=10, color=RED)
        ax.text(7.6, 0.75, "pump and signal travel together  →", ha="center", fontsize=8.5, color=BLUE)
    elif kind == "counter":
        box(ax, 0.0, 1.3, "seed laser\n20 W, 1080 nm", RED)
        box(ax, 1.7, 1.0, "isolator", GREY)
        gain_fiber(ax, 3.1, 8.9, sol)
        box(ax, 9.3, 1.2, "pump\ncombiner"); pumps(ax, 9.9)
        arrow(ax, (1.3, 0), (1.7, 0), RED); arrow(ax, (2.7, 0), (3.1, 0), RED)
        arrow(ax, (8.9, 0), (9.3, 0), RED); arrow(ax, (10.5, 0), (12.6, 0), RED, 2.6)
        ax.text(12.9, 0, f"{sol.p_out:.0f} W", va="center", fontsize=10, color=RED)
        ax.text(6.0, 0.75, "←  pump travels against the signal", ha="center", fontsize=8.5, color=BLUE)
    else:
        box(ax, 0.8, 1.2, "pump\ncombiner"); pumps(ax, 1.4)
        grating(ax, 2.35, "HR grating\n99 %")
        gain_fiber(ax, 3.1, 8.9, sol)
        grating(ax, 9.1, "OC grating\n10 %")
        arrow(ax, (2.0, 0), (2.3, 0), BLUE); arrow(ax, (9.7, 0), (12.6, 0), RED, 2.6)
        ax.text(12.9, 0, f"{sol.p_out:.0f} W", va="center", fontsize=10, color=RED)
        ax.annotate("", xy=(3.4, 0.55), xytext=(8.6, 0.55),
                    arrowprops=dict(arrowstyle="<|-|>", color=RED, lw=1.3))
        ax.text(6.0, 0.72, "light runs back and forth between the gratings; no seed", ha="center",
                fontsize=8.5, color=RED)
fig.tight_layout()
fig.savefig(OUT / "fig_devices.png")
for title, sol, _ in cases:
    print(title, round(sol.p_out), "W")
