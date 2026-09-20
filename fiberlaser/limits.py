"""What stops a fiber laser from being scaled: nonlinear scattering and heat.

Stimulated Raman and Brillouin scattering thresholds after Smith, Appl. Opt. 11,
2489 (1972), with the effective length taken from the actual power distribution
in the gain fiber plus any passive delivery fiber. Radial temperature profile of
a coated double-clad fiber after Brown and Hoffman, IEEE JQE 37, 207 (2001).
"""
from __future__ import annotations
import numpy as np
from .fiber import Fiber
from .gain import Solution

G_RAMAN = 1.0e-13      # m/W, silica at 1 um, co-polarised; halve for scrambled polarisation
G_BRILLOUIN = 5.0e-11  # m/W, silica, linewidth well below the Brillouin gain bandwidth
DNU_BRILLOUIN = 50e6   # Hz, Brillouin gain bandwidth of silica near 1 um

K_SILICA = 1.38        # W/(m K)
K_COATING = 0.2        # W/(m K), acrylate
T_COATING_MAX = 80.0   # deg C, long-term limit usually quoted for acrylate coatings


def effective_length(sol: Solution, delivery_m: float = 0.0) -> float:
    """Length of passive fiber carrying the OUTPUT power that would give the same
    nonlinear phase/gain: the integral of P(z)/P_out over the gain fiber, plus the
    delivery fiber, where the power is P_out everywhere."""
    p = sol.sig_fwd + sol.sig_bwd
    return float(np.trapezoid(p, sol.z) / sol.p_out) + delivery_m


def srs_threshold(fiber: Fiber, wl: float, l_eff: float, scrambled: bool = True) -> float:
    g = G_RAMAN * (0.5 if scrambled else 1.0)
    return 16.0 * fiber.a_eff(wl) / (g * l_eff)


def sbs_threshold(fiber: Fiber, wl: float, l_eff: float, linewidth_hz: float = 0.0) -> float:
    broaden = 1.0 + linewidth_hz / DNU_BRILLOUIN
    return 21.0 * fiber.a_eff(wl) / (G_BRILLOUIN * l_eff) * broaden


def temperatures(fiber: Fiber, q_per_m, h: float, t_coolant: float = 20.0) -> dict:
    """Steady-state temperatures for a heat load q (W/m) generated in the core and
    removed at the coating surface with heat-transfer coefficient h (W/m^2/K)."""
    q = np.asarray(q_per_m, dtype=float)
    a, b, c = fiber.a, fiber.clad_d / 2, fiber.coat_d / 2
    t_surface = t_coolant + q / (2 * np.pi * c * h)
    t_clad_edge = t_surface + q / (2 * np.pi * K_COATING) * np.log(c / b)     # hottest point of the coating
    t_core_edge = t_clad_edge + q / (2 * np.pi * K_SILICA) * np.log(b / a)
    t_core = t_core_edge + q / (4 * np.pi * K_SILICA)
    return dict(surface=t_surface, coating=t_clad_edge, core=t_core)
