"""All figures of the study. Run: .venv/bin/python scripts/figs.py"""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle, FancyArrowPatch
from scipy.special import jv, kv
from fiberlaser import Fiber, Model, limits

OUT = Path(__file__).resolve().parents[1] / "docs" / "img"
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.3,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.dpi": 170, "figure.constrained_layout.use": True})
BLUE, RED, GREEN, GREY, ORANGE = "#1b3a5b", "#b03a2e", "#2e7d32", "#777777", "#d98200"
F = Fiber()
WL = 1080e-9
L, PP, SEED = 12.0, 1500.0, 20.0


def fig1_architecture():
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 3.6), gridspec_kw={"width_ratios": [1.5, 2.4]})
    for ax in (a, b):
        ax.set_axis_off(); ax.grid(False)
    # cross-section, to scale
    a.set_title("(a) double-clad fiber, to scale")
    a.add_patch(Circle((0, 0), 275, fc="#f2e3b3", ec=GREY))
    a.add_patch(Circle((0, 0), 200, fc="#dbe7f3", ec=GREY))
    a.add_patch(Circle((0, 0), 10, fc=RED, ec="none"))
    kw = dict(arrowprops=dict(arrowstyle="-", color=GREY), fontsize=9, va="center")
    a.annotate("Yb-doped core\n20 µm, NA 0.06", (8, 4), (330, 150), **kw)
    a.annotate("inner cladding, 400 µm\nguides the pump", (150, -60), (330, -20), **kw)
    a.annotate("low-index polymer\ncoating, 550 µm", (225, -110), (330, -190), **kw)
    a.set_xlim(-300, 760); a.set_ylim(-300, 300); a.set_aspect("equal")
    # oscillator chain
    b.set_title("(b) the oscillator modelled here")
    b.set_xlim(0, 100); b.set_ylim(0, 30)
    def box(x, w, label, fc):
        b.add_patch(Rectangle((x, 11), w, 8, fc=fc, ec=GREY)); b.text(x + w / 2, 15, label, ha="center", va="center", fontsize=9)
    box(2, 13, "pump diodes\n976 nm", "#dbe7f3"); box(19, 11, "pump\ncombiner", "#eeeeee")
    box(34, 8, "HR\ngrating", "#f2e3b3"); box(46, 26, "Yb-doped fiber, 12 m\n(coiled, on a cold plate)", "#f6d5d0")
    box(76, 8, "OC\ngrating", "#f2e3b3"); box(88, 10, "delivery\nfiber", "#eeeeee")
    for x0, x1 in ((15, 19), (30, 34), (42, 46), (72, 76), (84, 88)):
        b.add_patch(FancyArrowPatch((x0, 15), (x1, 15), arrowstyle="-|>", mutation_scale=9, color=BLUE))
    b.text(38, 7.5, "R = 99 %", ha="center", fontsize=8.5, color=GREY); b.text(80, 7.5, "R = 10 %", ha="center", fontsize=8.5, color=GREY)
    b.text(59, 24, "signal 1080 nm builds up between the gratings", ha="center", fontsize=9, color=RED)
    fig.savefig(OUT / "fig1_architecture.png"); plt.close(fig)


def fig2_power_evolution():
    m = Model(F)
    sols = [("(a) amplifier, co-pumped", m.amplifier(L, PP, SEED)),
            ("(b) amplifier, counter-pumped", m.amplifier(L, PP, SEED, counter=True)),
            ("(c) oscillator", m.oscillator(L, PP))]
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.7), sharey=True)
    for ax, (title, s) in zip(axs, sols):
        ax.plot(s.z, s.pump, color=BLUE, label="pump, 976 nm")
        ax.plot(s.z, s.sig_fwd, color=RED, label="signal, forward")
        if s.sig_bwd.max() > 0:
            ax.plot(s.z, s.sig_bwd, color=RED, ls="--", label="signal, backward")
        ax2 = ax.twinx(); ax2.grid(False)
        ax2.plot(s.z, 100 * s.n2, color=GREEN, lw=1, label="excited ions")
        ax2.set_ylim(0, 55); ax2.spines["right"].set_visible(True)
        if ax is axs[-1]:
            ax2.set_ylabel("excited fraction (%)", color=GREEN)
        else:
            ax2.set_yticklabels([])
        ax.set_title(f"{title}\nout {s.p_out:.0f} W, efficiency {100 * s.efficiency:.0f} %", fontsize=10)
        ax.set_xlabel("position along the fiber (m)"); ax.set_ylim(0, 1900)
    axs[0].set_ylabel("power (W)")
    h1, l1 = axs[2].get_legend_handles_labels()
    axs[2].legend(h1 + [plt.Line2D([], [], color=GREEN, lw=1)], l1 + ["excited ions (right axis)"],
                  loc="upper center", fontsize=8, ncol=2, frameon=False)
    fig.savefig(OUT / "fig2_power_evolution.png"); plt.close(fig)


def fig3_design_curves():
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(12, 3.6))
    lengths = np.linspace(2, 40, 39)
    for wl_p, col in ((976, BLUE), (915, ORANGE)):
        m = Model(F, wl_p_nm=wl_p)
        out = [m.oscillator(x, PP).p_out for x in lengths]
        a.plot(lengths, out, color=col, label=f"pump {wl_p} nm")
        i = int(np.argmax(out)); a.plot(lengths[i], out[i], "o", color=col)
    a.set_xlabel("fiber length (m)"); a.set_ylabel("output power (W)"); a.set_ylim(0, 1500)
    a.set_title("(a) output against length, 1.5 kW pump"); a.legend(loc="lower right", frameon=False)
    pumps = np.linspace(0, 2000, 21)
    m = Model(F)
    out = np.array([m.oscillator(L, p).p_out if p > 0 else 0 for p in pumps])
    b.plot(pumps, out, color=RED)
    slope = (out[-1] - out[10]) / (pumps[-1] - pumps[10])
    b.plot(pumps, pumps * 976 / 1080, color=GREY, ls=":", label="quantum limit, 976/1080")
    b.set_xlabel("launched pump power (W)"); b.set_ylabel("output power (W)")
    b.set_title(f"(b) slope efficiency {100 * slope:.0f} %"); b.legend(loc="upper left", frameon=False)
    rocs = np.linspace(0.02, 0.6, 30)
    out = [m.oscillator(L, PP, r_oc=r).p_out for r in rocs]
    back = []
    for r in rocs:
        s = m.oscillator(L, PP, r_oc=r); back.append(s.sig_bwd[0] * (1 - 0.99))
    c.plot(100 * rocs, out, color=RED, label="output")
    c.set_xlabel("output-coupler reflectivity (%)"); c.set_ylabel("output power (W)", color=RED); c.set_ylim(1000, 1300)
    c2 = c.twinx(); c2.grid(False); c2.spines["right"].set_visible(True)
    c2.plot(100 * rocs, back, color=BLUE, ls="--"); c2.set_ylabel("leak through the HR grating (W)", color=BLUE)
    c.set_title("(c) choosing the output coupler")
    fig.savefig(OUT / "fig3_design_curves.png"); plt.close(fig)


def fig4_modes_and_bending():
    modes = F.lp_modes(WL)
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.7))
    r = np.linspace(0, 25e-6, 500)
    for md, col in zip(modes, (RED, BLUE)):
        l, u, w = md["l"], md["u"], md["w"]
        inside = jv(l, u * r / F.a) / jv(l, u)
        outside = kv(l, w * np.maximum(r, F.a) / F.a) / kv(l, w)
        e = np.where(r <= F.a, inside, outside)
        a.plot(r * 1e6, e ** 2 / np.max(e ** 2), color=col, label=f"LP{l}{md['m']},  n_eff = {md['neff']:.5f}")
    a.axvspan(0, 10, color=RED, alpha=0.08); a.text(5, 0.05, "core", ha="center", color=RED)
    a.set_xlabel("radius (µm)"); a.set_ylabel("intensity (normalised)"); a.set_ylim(0, 1.25)
    a.set_title(f"(a) the two guided modes, V = {F.v_number(WL):.2f}"); a.legend(loc="upper right", frameon=False)
    radii = np.linspace(0.03, 0.12, 100)
    for md, col in zip(modes, (RED, BLUE)):
        b.semilogy(2 * radii * 100, [F.bend_loss_db_per_m(WL, md, x) for x in radii], color=col, label=f"LP{md['l']}{md['m']}")
    b.axhline(0.01, color=GREY, ls=":"); b.text(23.5, 0.013, "0.01 dB/m", color=GREY, ha="right", fontsize=8.5)
    b.axvspan(11, 14, color=GREEN, alpha=0.12)
    b.text(12.5, 3e-6, "window", ha="center", color=GREEN, fontsize=9)
    b.set_ylim(1e-6, 1e4); b.set_xlabel("coil diameter (cm)"); b.set_ylabel("bend loss (dB/m)")
    b.set_title("(b) coiling strips the higher mode"); b.legend(loc="upper right", frameon=False)
    fig.savefig(OUT / "fig4_modes_bending.png"); plt.close(fig)


def fig5_nonlinear():
    m = Model(F)
    co, ct, osc = m.amplifier(L, PP, SEED), m.amplifier(L, PP, SEED, counter=True), m.oscillator(L, PP)
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(12, 3.7))
    for s, lab, col in ((co, "co-pumped", BLUE), (ct, "counter-pumped", RED), (osc, "oscillator", GREEN)):
        a.plot(s.z, (s.sig_fwd + s.sig_bwd) / s.p_out, color=col,
               label=f"{lab}: {limits.effective_length(s):.1f} m")
    a.set_xlabel("position along the fiber (m)"); a.set_ylabel("signal power / output power")
    a.set_ylim(0, 1.6); a.set_title("(a) effective length = area under the curve"); a.legend(loc="upper left", frameon=False, fontsize=8.5)
    deliv = np.linspace(0, 30, 61)
    for s, lab, col in ((co, "co-pumped", BLUE), (ct, "counter-pumped", RED), (osc, "oscillator", GREEN)):
        b.plot(deliv, [limits.srs_threshold(F, WL, limits.effective_length(s, d)) / 1e3 for d in deliv], color=col, label=lab)
    b.axhline(1.2, color=GREY, ls=":"); b.text(0.3, 0.35, "operating point, 1.2 kW", ha="left", color=GREY, fontsize=8.5)
    b.set_xlabel("delivery fiber length (m)"); b.set_ylabel("Raman threshold (kW)"); b.set_ylim(0, 14)
    b.set_title("(b) Raman threshold, 20 µm core"); b.legend(loc="upper right", frameon=False, fontsize=8.5)
    cores = np.array([10, 15, 20, 25, 30]) * 1e-6
    l_eff = limits.effective_length(co, 10)
    srs = [limits.srs_threshold(Fiber(core_d=d), WL, l_eff) / 1e3 for d in cores]
    nm = [len(Fiber(core_d=d).lp_modes(WL)) for d in cores]
    c.bar(cores * 1e6, srs, width=3.2, color=BLUE, alpha=0.85)
    for x, y, n in zip(cores * 1e6, srs, nm):
        c.text(x, y + 0.4, f"{n} mode{'s' if n > 1 else ''}", ha="center", fontsize=8.5)
    c.set_xlabel("core diameter (µm), NA 0.06"); c.set_ylabel("Raman threshold (kW)"); c.set_ylim(0, max(srs) * 1.2)
    c.set_title("(c) a larger core buys power, and modes")
    fig.savefig(OUT / "fig5_nonlinear.png"); plt.close(fig)


def fig6_thermal():
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(12, 3.7))
    cases = [("976 nm, co", Model(F).amplifier(L, PP, SEED), BLUE, "-"),
             ("976 nm, counter", Model(F).amplifier(L, PP, SEED, counter=True), RED, "-"),
             ("915 nm, co, 30 m", Model(F, wl_p_nm=915).amplifier(30, PP, SEED), ORANGE, "-")]
    for lab, s, col, ls in cases:
        a.plot(s.z / s.z[-1], s.heat_per_m, color=col, ls=ls, label=f"{lab}: peak {s.heat_per_m.max():.0f} W/m")
    a.set_xlabel("position along the fiber (fraction of length)"); a.set_ylabel("heat load (W/m)")
    a.set_ylim(0, 60); a.set_title("(a) where the heat is generated"); a.legend(loc="upper center", frameon=False, fontsize=8.5)
    q = cases[1][1].heat_per_m.max()
    hs = np.logspace(1, 4, 100)
    t = limits.temperatures(F, q, hs)
    b.semilogx(hs, t["core"], color=RED, label="core"); b.semilogx(hs, t["coating"], color=ORANGE, label="coating, inner edge")
    b.semilogx(hs, t["surface"], color=BLUE, label="coating surface")
    b.axhline(limits.T_COATING_MAX, color=GREY, ls=":"); b.text(1e4, 88, "coating limit 80 °C", ha="right", color=GREY, fontsize=8.5)
    b.axvspan(10, 50, color=GREY, alpha=0.12); b.text(22, 330, "still\nair", ha="center", fontsize=8.5, color=GREY)
    b.axvspan(500, 5000, color=GREEN, alpha=0.10); b.text(1600, 330, "cold plate", ha="center", fontsize=8.5, color=GREEN)
    b.set_ylim(0, 400); b.set_xlabel("heat-transfer coefficient h (W/m²K)"); b.set_ylabel("temperature (°C)")
    b.set_title(f"(b) temperatures at {q:.0f} W/m, coolant 20 °C"); b.legend(loc="center right", frameon=False, fontsize=8.5)
    qs = np.linspace(0, 120, 100)
    for h, col in ((300, ORANGE), (1000, BLUE), (3000, GREEN)):
        c.plot(qs, limits.temperatures(F, qs, h)["coating"], color=col, label=f"h = {h} W/m²K")
    c.axhline(limits.T_COATING_MAX, color=GREY, ls=":")
    c.set_xlabel("heat load (W/m)"); c.set_ylabel("coating temperature (°C)"); c.set_ylim(20, 160)
    c.set_title("(c) the heat load a cooling design allows"); c.legend(loc="upper left", frameon=False, fontsize=8.5)
    fig.savefig(OUT / "fig6_thermal.png"); plt.close(fig)


if __name__ == "__main__":
    for f in (fig1_architecture, fig2_power_evolution, fig3_design_curves,
              fig4_modes_and_bending, fig5_nonlinear, fig6_thermal):
        f(); print("wrote", f.__name__)
