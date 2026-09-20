"""Two teaching figures: (A) how ytterbium turns 976 nm into 1080 nm, (B) how a fiber Bragg
grating reflects one colour. Run: .venv/bin/python scripts/explain_figs.py"""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch, Polygon

OUT = Path(__file__).resolve().parents[1] / "docs" / "img"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.dpi": 170, "figure.constrained_layout.use": True})
BLUE, RED, GREEN, GREY, ORANGE, PURPLE = "#1b3a5b", "#b03a2e", "#2e7d32", "#777777", "#d98200", "#6a3d9a"


def arrow(ax, p0, p1, color, lw=2.0, style="-|>", ls="-"):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle=style, mutation_scale=12, color=color, lw=lw, ls=ls))


def fig_a_ytterbium():
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(13, 4.6), gridspec_kw={"width_ratios": [1.25, 1.35, 0.8]})

    # (a) level diagram. Stark sublevels of Yb3+ in silica glass, approximate (host dependent), in cm^-1
    ground = [0, 600, 1060, 1490]
    excited = [10260, 11000, 11630]
    a.set_title("(a) the levels of Yb³⁺ in glass")
    a.set_xlim(0, 12.5); a.set_ylim(-1700, 13200); a.set_xticks([]); a.spines["bottom"].set_visible(False)
    a.set_ylabel("energy (cm⁻¹)")
    for e in ground:
        a.plot([0.6, 7.2], [e, e], color="k", lw=1.6)
    for e in excited:
        a.plot([0.6, 7.2], [e, e], color="k", lw=1.6)
    a.text(9.6, 700, "ground\nmanifold\n²F₇/₂", va="center", fontsize=9.5)
    a.text(9.6, 10950, "excited\nmanifold\n²F₅/₂", va="center", fontsize=9.5)
    # thermal population of the ground sublevels at 300 K (kT = 208 cm^-1)
    pop = np.exp(-np.array(ground) / 208.0); pop /= pop.sum()
    for e, p in zip(ground, pop):
        a.text(7.4, e, f"{100 * p:.1f} %", ha="left", va="center", fontsize=8.5, color=GREY)
    a.text(7.4, -1000, "share of ions\nat 300 K", ha="left", va="center", fontsize=8, color=GREY)
    arrow(a, (1.4, 0), (1.4, 10260), BLUE); a.text(1.55, 4200, "pump\n976 nm", color=BLUE, fontsize=9.5, va="center")
    arrow(a, (4.3, 11000), (4.3, 10300), GREY, lw=1.2, ls=":"); a.text(4.45, 12150, "fast relaxation\n(picoseconds, heat)", color=GREY, fontsize=8.5, va="center")
    arrow(a, (3.6, 0), (3.6, 11000), ORANGE, lw=1.4); a.text(3.75, 8200, "915", color=ORANGE, fontsize=9, ha="left")
    arrow(a, (5.6, 10260), (5.6, 1060), RED); a.text(5.75, 5600, "laser 1080 nm,\nends on the third\nsublevel (0.6 %)", color=RED, fontsize=9, va="center")
    arrow(a, (6.6, 1060), (6.6, 40), GREY, lw=1.2, ls=":"); a.text(4.0, -1000, "relaxation to the bottom (heat)", color=GREY, fontsize=8.5, ha="center")

    # (b) cross sections: SCHEMATIC shapes pinned to the model's table values
    wl = np.linspace(850, 1150, 1200)
    g = lambda c0, w, h: h * np.exp(-0.5 * ((wl - c0) / w) ** 2)
    sig_a = g(976, 3.2, 2.35) + g(915, 22, 0.78) + g(950, 14, 0.22) + g(1010, 22, 0.06)
    sig_e = g(976, 3.2, 2.35) + g(1028, 17, 0.62) + g(1075, 30, 0.27) + g(925, 20, 0.03)
    b.plot(wl, sig_a, color=BLUE, label="absorption"); b.plot(wl, sig_e, color=RED, label="emission")
    b.set_title("(b) cross sections (schematic, after Paschotta 1997)")
    b.set_xlabel("wavelength (nm)"); b.set_ylabel("cross section (10⁻²⁴ m²)"); b.set_ylim(0, 3.4); b.grid(alpha=0.3)
    for x, lab, col, y in ((915, "915\npump", ORANGE, 1.25), (976, "976\npump", BLUE, 2.95), (1080, "1080\nlaser", RED, 0.85)):
        b.axvline(x, color=col, lw=0.8, ls=":"); b.text(x, y, lab, ha="center", fontsize=8.5, color=col,
                                                        bbox=dict(fc="white", ec="none", pad=1.5))
    b.legend(loc="upper right", frameon=False)
    b.text(1150, 2.05, "at 1080 nm absorption is about\n100 times weaker than emission:\nthe lower laser level is nearly empty", ha="right", fontsize=8.5, color=GREY,
           bbox=dict(fc="white", ec="none", pad=2))

    # (c) energy accounting
    c.set_title("(c) where the energy goes")
    ep, es = 1239.84 / 976, 1239.84 / 1080
    c.bar([0], [ep], width=0.55, color=BLUE)
    c.bar([1], [es], width=0.55, color=RED); c.bar([1], [ep - es], bottom=[es], width=0.55, color=ORANGE)
    c.text(0, ep / 2, f"pump\nphoton\n{ep:.3f} eV", ha="center", va="center", color="white", fontsize=9)
    c.text(1, es / 2, f"laser\nphoton\n{es:.3f} eV", ha="center", va="center", color="white", fontsize=9)
    c.text(1.34, es + (ep - es) / 2, f"heat\n{100 * (1 - es / ep):.1f} %", ha="left", va="center", color=ORANGE, fontsize=9.5)
    c.set_xlim(-0.5, 2.0); c.set_xticks([0, 1]); c.set_xticklabels(["in", "out"]); c.set_ylabel("energy per photon (eV)"); c.set_ylim(0, 1.45)
    fig.savefig(OUT / "explain_a_ytterbium.png"); plt.close(fig)


def fbg_reflectivity(wl, wl_b, n_eff, kappa, length):
    delta = 2 * np.pi * n_eff * (1 / wl - 1 / wl_b)
    s2 = kappa ** 2 - delta ** 2
    r = np.empty_like(wl)
    pos = s2 > 0
    s = np.sqrt(s2[pos]); r[pos] = np.sinh(s * length) ** 2 / (np.cosh(s * length) ** 2 - delta[pos] ** 2 / kappa ** 2)
    q = np.sqrt(-s2[~pos]); r[~pos] = np.sin(q * length) ** 2 / (delta[~pos] ** 2 / kappa ** 2 - np.cos(q * length) ** 2)
    return r


def fig_b_grating():
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(13, 4.4), gridspec_kw={"width_ratios": [1.3, 1.2, 1.0]})
    n_eff, wl_b = 1.4509, 1080e-9
    period = wl_b / (2 * n_eff)

    # (a) the grating inside the core
    a.set_title("(a) a grating written into the core"); a.set_axis_off(); a.set_xlim(0, 100); a.set_ylim(0, 60)
    a.add_patch(Rectangle((4, 16), 92, 28, fc="#dbe7f3", ec=GREY)); a.text(6, 46.5, "cladding", fontsize=8.5, color=GREY)
    a.add_patch(Rectangle((4, 26), 92, 8, fc="#f6d5d0", ec="none")); a.text(6, 22.5, "core", fontsize=8.5, color=RED)
    for i in range(9):
        a.add_patch(Rectangle((30 + 4.8 * i, 26), 2.4, 8, fc=RED, ec="none", alpha=0.75))
    a.annotate("", (34.8, 37), (30, 37), arrowprops=dict(arrowstyle="|-|", color="k", lw=0.9, mutation_scale=3))
    a.text(30, 40, f"period Λ = {period * 1e9:.0f} nm", fontsize=9, ha="left")
    arrow(a, (6, 30), (28, 30), BLUE); a.text(8, 11, "light in,\nall colours of the gain", fontsize=8.5, color=BLUE)
    for i, x in enumerate((33, 42, 51, 60)):
        arrow(a, (x, 28.2), (x - 7, 28.2), RED, lw=1.0)
    arrow(a, (74, 30), (95, 30), GREY); a.text(72, 11, "everything else\npasses through", fontsize=8.5, color=GREY)
    a.text(50, 53, "each period reflects less than a thousandth of the\nwave's amplitude; 8000 of them (3 mm) add up in phase\nonly when λ = 2 · n_eff · Λ",
           ha="center", fontsize=9)
    a.text(38, 5, "reflected: 1080 nm only", fontsize=8.5, color=RED)

    # (b) reflection spectra from coupled-mode theory
    wl = np.linspace(1078.2e-9, 1081.8e-9, 3000)
    for label, target, length, col in (("high reflector, 99 %, 3 mm long", 0.99, 3e-3, RED), ("output coupler, 10 %, 1 mm long", 0.10, 1e-3, BLUE)):
        kappa = np.arctanh(np.sqrt(target)) / length
        dn = kappa * wl_b / np.pi
        b.plot(wl * 1e9, 100 * fbg_reflectivity(wl, wl_b, n_eff, kappa, length), color=col, label=f"{label}\nindex step Δn = {dn:.1e}")
    b.set_title("(b) what each grating reflects"); b.set_xlabel("wavelength (nm)"); b.set_ylabel("reflectivity (%)")
    b.set_ylim(0, 150); b.set_yticks([0, 25, 50, 75, 100]); b.set_xticks([1079, 1080, 1081]); b.grid(alpha=0.3); b.legend(loc="upper center", frameon=False, fontsize=8.5)

    # (c) how it is written: UV light through a phase mask
    c.set_title("(c) how it is written"); c.set_axis_off(); c.set_xlim(0, 100); c.set_ylim(0, 100)
    for x in (30, 40, 50, 60, 70):
        arrow(c, (x, 96), (x, 80), PURPLE, lw=1.4)
    c.text(76, 88, "ultraviolet\nlaser beam", ha="left", fontsize=9, color=PURPLE, va="center")
    c.add_patch(Rectangle((15, 70), 70, 8, fc="#e8e8e8", ec=GREY))
    for i in range(14):
        c.add_patch(Rectangle((17 + 5 * i, 67.5), 2.5, 2.5, fc="#e8e8e8", ec=GREY, lw=0.6))
    c.text(87, 73, "phase mask\n(grooved\nsilica plate)", fontsize=8.5, va="center")
    c.add_patch(Polygon([[28, 67], [50, 67], [72, 30], [50, 30]], fc=PURPLE, alpha=0.12, ec="none"))
    c.add_patch(Polygon([[50, 67], [72, 67], [50, 30], [28, 30]], fc=PURPLE, alpha=0.12, ec="none"))
    c.text(8, 50, "the two diffracted\nbeams cross and\nform fringes", fontsize=8.5, color=PURPLE, va="center")
    c.add_patch(Rectangle((5, 18), 90, 14, fc="#dbe7f3", ec=GREY)); c.add_patch(Rectangle((5, 23), 90, 4, fc="#f6d5d0", ec="none"))
    for i in range(12):
        c.add_patch(Rectangle((33 + 3 * i, 23), 1.4, 4, fc=RED, ec="none", alpha=0.8))
    c.text(50, 9, "the core glass raises its index where the fringes are bright;\nfringe period = half the mask period", ha="center", fontsize=8.5)
    fig.savefig(OUT / "explain_b_grating.png"); plt.close(fig)


if __name__ == "__main__":
    fig_a_ytterbium(); fig_b_grating(); print("ok")
