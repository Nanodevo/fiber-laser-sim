import numpy as np
from fiberlaser import Fiber, Model, limits

F = Fiber()
WL = 1080e-9


def test_datasheet_absorption():
    # the doping level is chosen to reproduce a commercial 20/400 fiber's data sheet
    assert abs(F.clad_absorption_db_per_m(976) - 1.2) < 0.05
    assert abs(F.clad_absorption_db_per_m(915) - 0.4) < 0.05


def test_mode_count():
    assert [(m["l"], m["m"]) for m in F.lp_modes(WL)] == [(0, 1), (1, 1)]      # V = 3.49
    assert len(Fiber(core_d=10e-6).lp_modes(WL)) == 1                           # V = 1.75, single mode


def test_photon_conservation():
    # every signal photon gained costs at least one absorbed pump photon
    m = Model(F)
    for s in (m.amplifier(12, 1500, 20), m.amplifier(12, 1500, 20, counter=True)):
        gained = s.p_out - 20
        assert 0 < gained <= (976 / 1080) * s.absorbed * 1.0001


def test_counter_pumping_shortens_effective_length():
    m = Model(F)
    co, ct = m.amplifier(12, 1500, 20), m.amplifier(12, 1500, 20, counter=True)
    assert limits.effective_length(ct) < 0.75 * limits.effective_length(co)
    assert ct.p_out > co.p_out          # and wastes less signal on background loss


def test_oscillator_threshold_and_slope():
    m = Model(F)
    assert m.oscillator(12, 0.05).p_out == 0.0
    p1, p2 = m.oscillator(12, 500).p_out, m.oscillator(12, 1500).p_out
    slope = (p2 - p1) / 1000
    assert 0.70 < slope < 976 / 1080     # below the quantum limit, above 70 %


def test_oscillator_boundary_conditions():
    s = Model(F).oscillator(12, 1500, r_hr=0.99, r_oc=0.10)
    assert abs(s.sig_fwd[0] - 0.99 * s.sig_bwd[0]) < 1e-6 * s.sig_fwd[0]
    assert abs(s.sig_bwd[-1] - 0.10 * s.sig_fwd[-1]) < 1e-4 * s.sig_fwd[-1]


def test_bend_filters_higher_mode():
    lp01, lp11 = F.lp_modes(WL)
    r = 0.06
    assert F.bend_loss_db_per_m(WL, lp01, r) < 0.01
    assert F.bend_loss_db_per_m(WL, lp11, r) > 10


def test_thresholds_scale():
    big = Fiber(core_d=30e-6)
    assert limits.srs_threshold(big, WL, 10) > limits.srs_threshold(F, WL, 10)
    assert limits.sbs_threshold(F, WL, 10, linewidth_hz=50e9) > 500 * limits.sbs_threshold(F, WL, 10)


def test_temperatures_ordered():
    t = limits.temperatures(F, 40.0, 1000.0)
    assert 20 < t["surface"] < t["coating"] < t["core"]
