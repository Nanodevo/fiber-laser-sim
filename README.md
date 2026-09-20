# fiber-laser-sim: a design model of a cladding-pumped ytterbium fiber laser

A kilowatt fiber laser is a few metres of ytterbium-doped glass fiber between two
gratings, pumped by diode light guided in the fiber's cladding. What it can deliver is
decided by four things that pull on each other: the gain, the guided modes, nonlinear
scattering and heat. This repository models the four with one set of fiber parameters,
so that questions like "what does pumping from the output end buy" or "how much heat
can the coating take on a cold plate" have numbers.

```
fiberlaser.fiber    geometry, V number, LP modes (characteristic equation), mode area (Marcuse),
                    pump and signal overlap, Marcuse bend loss, Yb cross sections (Paschotta 1997)
fiberlaser.gain     two-level steady-state rate equations; amplifier co- and counter-pumped,
                    oscillator between two gratings (shooting on the boundary conditions)
fiberlaser.limits   effective length from the solved power distribution, Raman and Brillouin
                    thresholds (Smith 1972), radial temperatures of a coated fiber (Brown & Hoffman 2001)
scripts/figs.py     the six figures of the study
tests/              9 checks: data-sheet absorption, mode count, photon conservation, boundary
                    conditions, slope below the quantum limit, bend filtering, threshold scaling
```

Headline numbers (20/400 µm fiber, NA 0.06, 1.2 dB/m at 976 nm, 12 m, 1.5 kW pump):

| | output | effective length | Raman threshold, 10 m delivery | peak heat |
|---|---|---|---|---|
| amplifier, co-pumped | 1242 W | 8.5 m | 4.4 kW | 27 W/m |
| amplifier, counter-pumped | 1275 W | 3.4 m | 6.1 kW | 37 W/m |
| oscillator, R = 99 % / 10 % | 1206 W | 12.5 m | 3.6 kW | 37 W/m |

Not modelled: amplified spontaneous emission, transverse mode instability, photodarkening,
spectral broadening, polarisation. All cross sections are typical literature values; a real
design uses the fiber maker's measured data.

Study page: https://nanodevo.github.io/reports/fiber-laser.html

```
python3 -m venv .venv && .venv/bin/pip install -e . pytest
.venv/bin/python -m pytest -q
.venv/bin/python scripts/figs.py
```
