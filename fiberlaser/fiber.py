"""The fiber: geometry, guided modes, mode area, ytterbium spectroscopy.

Step-index double-clad fiber. The signal is guided by the doped core; the pump
is guided by the much larger inner cladding and crosses the core only part of
the time, which is what the pump overlap expresses.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy.special import jv, kv, jn_zeros
from scipy.optimize import brentq

H = 6.62607015e-34
C0 = 2.99792458e8

# Ytterbium in aluminosilicate / germanosilicate glass. Absorption and emission
# cross sections in m^2, typical values after Paschotta et al., IEEE JQE 33,
# 1049 (1997); the exact numbers depend on the glass host.
YB_SIGMA = {
    # wavelength_nm: (absorption, emission)
    915: (7.8e-25, 2.5e-26),
    976: (2.5e-24, 2.5e-24),
    1064: (5.0e-27, 3.0e-25),
    1080: (2.3e-27, 2.8e-25),
}
YB_TAU = 0.84e-3  # upper-state lifetime, s


@dataclass(frozen=True)
class Fiber:
    core_d: float = 20e-6        # core diameter, m
    clad_d: float = 400e-6       # inner (pump) cladding diameter, m
    coat_d: float = 550e-6       # outer diameter of the polymer coating, m
    na: float = 0.06             # core numerical aperture
    n_yb: float = 4.4e25         # ytterbium ions per m^3
    n_clad: float = 1.45         # refractive index of the silica cladding
    loss_p: float = 0.003        # background loss at the pump, 1/m
    loss_s: float = 0.005        # background loss at the signal, 1/m

    @property
    def a(self) -> float:
        return self.core_d / 2

    @property
    def core_area(self) -> float:
        return np.pi * self.a ** 2

    @property
    def pump_overlap(self) -> float:
        """Fraction of the (well mixed) cladding pump that is inside the core."""
        return (self.core_d / self.clad_d) ** 2

    def v_number(self, wl: float) -> float:
        return 2 * np.pi * self.a * self.na / wl

    def mode_radius(self, wl: float) -> float:
        """1/e^2 intensity radius of LP01, Marcuse's fit (valid for 0.8 < V < 4... )."""
        v = self.v_number(wl)
        return self.a * (0.65 + 1.619 / v ** 1.5 + 2.879 / v ** 6)

    def a_eff(self, wl: float) -> float:
        return np.pi * self.mode_radius(wl) ** 2

    def signal_overlap(self, wl: float) -> float:
        """Fraction of the Gaussian LP01 power inside the doped core."""
        w = self.mode_radius(wl)
        return 1.0 - np.exp(-2 * self.a ** 2 / w ** 2)

    def clad_absorption_db_per_m(self, wl_nm: int) -> float:
        """Small-signal cladding absorption, the number on a fiber's data sheet."""
        sa, _ = YB_SIGMA[wl_nm]
        return 10 / np.log(10) * self.pump_overlap * sa * self.n_yb

    # ---- guided LP modes -------------------------------------------------
    def lp_modes(self, wl: float) -> list[dict]:
        """All guided LP_lm modes: u, w, effective index, by solving the
        weak-guidance characteristic equation u J_{l-1}(u)/J_l(u) = -w K_{l-1}(w)/K_l(w)."""
        v = self.v_number(wl)
        n_core = np.sqrt(self.n_clad ** 2 + self.na ** 2)
        k0 = 2 * np.pi / wl
        modes = []
        for l in range(0, 12):
            def f(u, l=l):
                w = np.sqrt(v * v - u * u)
                return u * jv(l - 1, u) * kv(l, w) + w * kv(l - 1, w) * jv(l, u)
            # roots lie between consecutive zeros of J_{l-1} and J_l; scan finely instead
            us = np.linspace(1e-6, v - 1e-9, 4000)
            fs = np.array([f(u) for u in us])
            found = 0
            for i in range(len(us) - 1):
                if np.isfinite(fs[i]) and np.isfinite(fs[i + 1]) and fs[i] * fs[i + 1] < 0:
                    u = brentq(f, us[i], us[i + 1])
                    w = np.sqrt(v * v - u * u)
                    # reject the poles of the original (divided) equation
                    if abs(jv(l, u)) < 1e-9:
                        continue
                    found += 1
                    beta = np.sqrt((n_core * k0) ** 2 - (u / self.a) ** 2)
                    modes.append(dict(l=l, m=found, u=u, w=w, beta=beta, neff=beta / k0))
            if found == 0:
                break
        return sorted(modes, key=lambda d: -d["neff"])

    def bend_loss_db_per_m(self, wl: float, mode: dict, radius: float,
                           stress_factor: float = 1.28) -> float:
        """Marcuse's curvature loss of an LP mode, J. Opt. Soc. Am. 66, 216 (1976).
        The elasto-optic effect makes a bent silica fiber behave as if it were
        bent less; stress_factor is the usual effective-radius correction."""
        v = self.v_number(wl)
        l, u, w, beta = mode["l"], mode["u"], mode["w"], mode["beta"]
        kappa, gamma = u / self.a, w / self.a
        r_eff = stress_factor * radius
        e_l = 2.0 if l == 0 else 1.0
        two_alpha = (np.sqrt(np.pi) * kappa ** 2
                     * np.exp(-2 * gamma ** 3 * r_eff / (3 * beta ** 2))
                     / (e_l * gamma ** 1.5 * v ** 2 * np.sqrt(r_eff)
                        * kv(l - 1, w) * kv(l + 1, w)))
        return 10 / np.log(10) * two_alpha


def photon_energy(wl: float) -> float:
    return H * C0 / wl
