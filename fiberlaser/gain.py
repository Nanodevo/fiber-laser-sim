"""Steady-state rate equations of a cladding-pumped ytterbium fiber.

Two-level model (Paschotta et al. 1997; Kelson and Hardy 1998): the upper-state
fraction follows from the local pump and signal powers, and the powers follow
from the local inversion. Amplified spontaneous emission is neglected, which is
justified for a saturated amplifier or a laser above threshold.

Three devices share the same equations and differ in boundary conditions:
  amplifier, co-pumped       pump and seed enter at z = 0
  amplifier, counter-pumped  seed enters at z = 0, pump at z = L
  oscillator                 a cavity between two fiber Bragg gratings
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
from .fiber import Fiber, YB_SIGMA, YB_TAU, photon_energy


@dataclass
class Solution:
    z: np.ndarray
    pump: np.ndarray          # W, pump power along the fiber
    sig_fwd: np.ndarray       # W, signal travelling towards +z
    sig_bwd: np.ndarray       # W, signal travelling towards -z (oscillator only)
    n2: np.ndarray            # upper-state fraction
    p_out: float              # W, useful output
    p_pump: float             # W, launched pump
    wl_p: float
    wl_s: float

    @property
    def absorbed(self) -> float:
        return self.p_pump - min(self.pump[0], self.pump[-1])

    @property
    def efficiency(self) -> float:
        return self.p_out / self.p_pump

    @property
    def heat_per_m(self) -> np.ndarray:
        """Heat deposited per metre: the quantum defect of the pump absorbed locally."""
        dpdz = np.abs(np.gradient(self.pump, self.z))
        return (1.0 - self.wl_p / self.wl_s) * dpdz


class Model:
    def __init__(self, fiber: Fiber, wl_p_nm: int = 976, wl_s_nm: int = 1080):
        self.f = fiber
        self.wl_p, self.wl_s = wl_p_nm * 1e-9, wl_s_nm * 1e-9
        self.sap, self.sep = YB_SIGMA[wl_p_nm]
        self.sas, self.ses = YB_SIGMA[wl_s_nm]
        self.gp = fiber.pump_overlap
        self.gs = fiber.signal_overlap(self.wl_s)
        a = fiber.core_area
        self.kp = self.gp / (photon_energy(self.wl_p) * a)   # photons/(s m^2) per watt... per unit sigma
        self.ks = self.gs / (photon_energy(self.wl_s) * a)

    def n2(self, pp, ps):
        """Upper-state fraction for local pump power pp and total signal power ps."""
        up = self.kp * self.sap * pp + self.ks * self.sas * ps
        down = self.kp * self.sep * pp + self.ks * self.ses * ps + 1.0 / YB_TAU
        return up / (up + down)

    def _gains(self, pp, ps):
        n2 = self.n2(pp, ps)
        n = self.f.n_yb
        g_p = self.gp * n * (self.sep * n2 - self.sap * (1 - n2)) - self.f.loss_p   # < 0: absorption
        g_s = self.gs * n * (self.ses * n2 - self.sas * (1 - n2)) - self.f.loss_s
        return g_p, g_s

    def _integrate(self, length, y0, pump_dir, npts=400):
        """y = [pump, sig_fwd, sig_bwd]; pump_dir = +1 (co) or -1 (counter)."""
        def rhs(z, y):
            pp, sf, sb = np.maximum(y, 0.0)
            g_p, g_s = self._gains(pp, sf + sb)
            return [pump_dir * g_p * pp, g_s * sf, -g_s * sb]
        z = np.linspace(0, length, npts)
        sol = solve_ivp(rhs, (0, length), y0, t_eval=z, rtol=1e-8, atol=1e-12, method="LSODA")
        return z, sol.y

    def _pack(self, z, y, p_out, p_pump):
        return Solution(z, y[0], y[1], y[2], self.n2(y[0], y[1] + y[2]), p_out, p_pump,
                        self.wl_p, self.wl_s)

    # ---- amplifier --------------------------------------------------------
    def amplifier(self, length, p_pump, p_seed, counter=False) -> Solution:
        if not counter:
            z, y = self._integrate(length, [p_pump, p_seed, 0.0], +1)
            return self._pack(z, y, y[1][-1], p_pump)
        # counter-pumped: the pump left over at z = 0 is unknown; shoot on it
        def miss(log_p0):
            _, y = self._integrate(length, [10 ** log_p0, p_seed, 0.0], -1, npts=50)
            return y[0][-1] - p_pump
        log_p0 = brentq(miss, -9, np.log10(p_pump), xtol=1e-10)
        z, y = self._integrate(length, [10 ** log_p0, p_seed, 0.0], -1)
        return self._pack(z, y, y[1][-1], p_pump)

    # ---- oscillator -------------------------------------------------------
    def oscillator(self, length, p_pump, r_hr=0.99, r_oc=0.10) -> Solution:
        """Cavity between a high reflector at z = 0 and an output coupler at z = L,
        pumped through the high reflector. Shoots on the backward signal at z = 0."""
        def miss(log_x):
            x = 10 ** log_x
            _, y = self._integrate(length, [p_pump, r_hr * x, x], +1, npts=50)
            return y[2][-1] - r_oc * y[1][-1]
        lo, hi = -6.0, np.log10(20 * p_pump)   # intracavity power can exceed the pump at high reflectivity
        if miss(lo) > 0:          # below threshold: no lasing solution
            z, y = self._integrate(length, [p_pump, 0.0, 0.0], +1)
            return self._pack(z, y, 0.0, p_pump)
        log_x = brentq(miss, lo, hi, xtol=1e-10)
        x = 10 ** log_x
        z, y = self._integrate(length, [p_pump, r_hr * x, x], +1)
        return self._pack(z, y, (1 - r_oc) * y[1][-1], p_pump)
