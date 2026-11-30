"""
The exact tone, at 50 significant digits with mpmath

tukey's Tone is cos(2·pi·(f·t + phi/360)), with phi in degrees.
scipy and MATLAB have no equivalent, as a tone is written there as
cos(2·pi·f·t + phi), which rounds 2·pi·f·t and loses digits as f·t grows:
numpy is up to 4.6e-7 from exact on the long grid here.
As in chirp.py, the exact phase has its whole cycles removed before the cosine
is taken.

Each tone is also chirp.py's exact linear chirp with f0 = f1 = f, so each
generator checks the other.
"""

from typing import Final

import mpmath as mp
import numpy as np

from waveform.chirp import DPS, exact_chirp
from write import write_vector

# grid -> (the sample times, the frequency in Hz)
# unit: one second at 1 kHz of a 5 Hz tone
# audio: ten seconds of 997 Hz, where the phase reaches 10^4 cycles
# long: 10 seconds from t = 10^6 of 440 Hz, where the phase is 4.4·10^8 cycles
#   and t has fewer digits left for the fraction of a cycle
# negative: -1 to 1 seconds of -3.5 Hz, a negative frequency over negative times
# zero: 0 Hz, a constant cos(phi)
# empty: no samples
GRIDS: Final = {
    "unit": (np.arange(1001) / 1000, 5.0),
    "audio": (np.linspace(0, 10, 1001), 997.0),
    "long": (1e6 + np.arange(1001) * 0.01, 440.0),
    "negative": (np.arange(-100, 101) / 100, -3.5),
    "zero": (np.arange(11) / 10, 0.0),
    "empty": (np.array([]), 5.0),
}


def exact_tone(t, f: float, phi: float) -> list[float]:
    """the tone at every t, each value exact rounded once to float64"""
    with mp.workdps(DPS):
        f = mp.mpf(f)
        offset = mp.mpf(phi) / 360
        return [
            float(mp.cospi(2 * mp.frac(f * mp.mpf(float(ti)) + offset))) for ti in t
        ]


def cases():
    """(name, grid, phi) of every tone: each at phi 0, unit at 90, -45 and 30,
    long at 90, and zero at 30, as cos(0) would be 1 everywhere"""
    for grid in GRIDS:
        if grid != "zero":
            yield grid, grid, 0.0
    for phi in (90.0, -45.0, 30.0):
        yield f"unit_phi{phi:g}", "unit", phi
    yield "long_phi90", "long", 90.0
    yield "zero_phi30", "zero", 30.0


def generate_tone() -> None:
    """the exact tone on every grid, checked against chirp.py's exact constant chirp"""
    for name, grid, phi in cases():
        t, f = GRIDS[grid]
        x = exact_tone(t, f, phi)
        assert x == exact_chirp(t, f, 1.0, f, "linear", True, phi), name
        write_vector(
            "waveform/tone",
            name,
            f"exact, mpmath at {DPS} digits",
            {"t": t.tolist(), "f": f, "phi": phi},
            {"x": x},
        )
