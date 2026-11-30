"""
The exact Gaussian monopulse, at 50 significant digits with mpmath

scipy has none. MATLAB's gmonopuls(t, fc) is the first derivative of a
Gaussian, scaled to peak at 1:
y = 2·sqrt(e)·pi·fc·t·exp(-2·(pi·fc·t)²),
which is 1 at t = 1/(2·pi·fc), -1 at -1/(2·pi·fc), and whose spectrum peaks
at fc.

Each pulse is checked against that specification, independently of the
formula's constants: its peak is at 1/(2·pi·fc), where it's 1, and its
spectrum, proportional to f·exp(-f²/(2·fc²)), peaks at fc.
"""

from typing import Final

import mpmath as mp
import numpy as np

from waveform.rectpuls import near
from write import write_vector

DPS: Final = 50  # working precision, in significant digits
SPEC_TOLERANCE: Final = mp.mpf("1e-40")  # how far a pulse may miss its spec


def peaks(fc: float) -> np.ndarray:
    """either peak and its neighbours, 0, and the points either side of it"""
    peak = 1 / (2 * np.pi * fc)
    return np.array(sorted([*near(-peak), *near(0.0), *near(peak)]))


# (name, the times, fc)
# unit: MATLAB's default fc of 1 kHz over 2 ms either side
# ghz: MATLAB's example, 2 GHz sampled at 100 GHz
# low: 1 Hz over 2 seconds either side
# peaks: either peak and 0, with their neighbours
# tails: 1 kHz out to 20 ms, where the pulse underflows to subnormals and then 0
# empty: no samples
CASES: Final = [
    ("unit_fc1000", np.linspace(-2e-3, 2e-3, 801), 1e3),
    ("ghz_fc2e9", np.arange(-200, 201) * 1e-11, 2e9),
    ("low_fc1", np.linspace(-2, 2, 401), 1.0),
    ("peaks_fc1000", peaks(1e3), 1e3),
    ("peaks_fc1", peaks(1.0), 1.0),
    ("tails_fc1000", np.linspace(-0.02, 0.02, 801), 1e3),
    ("empty_fc1000", np.array([]), 1e3),
]


def exact_gmonopuls(t: mp.mpf, fc: float) -> mp.mpf:
    """2·sqrt(e)·pi·fc·t·exp(-2·(pi·fc·t)²)"""
    u = mp.pi * fc * t
    return 2 * mp.sqrt(mp.e) * u * mp.exp(-2 * u**2)


def check(fc: float) -> None:
    """asserts the pulse peaks at 1 at 1/(2·pi·fc), and its spectrum at fc"""
    peak = 1 / (2 * mp.pi * fc)
    assert abs(exact_gmonopuls(peak, fc) - 1) <= SPEC_TOLERANCE, fc
    slope = mp.diff(lambda t: exact_gmonopuls(t, fc), peak)
    assert abs(slope) <= SPEC_TOLERANCE * fc, (fc, slope)
    # the spectrum of t·exp(-2·(pi·fc·t)²) is proportional to f·exp(-f²/(2·fc²))
    spectrum_slope = mp.diff(lambda f: f * mp.exp(-(f**2) / (2 * mp.mpf(fc) ** 2)), fc)
    assert abs(spectrum_slope) <= SPEC_TOLERANCE, (fc, spectrum_slope)


def generate_gmonopuls() -> None:
    """the exact Gaussian monopulse for every case"""
    with mp.workdps(DPS):
        for name, t, fc in CASES:
            check(fc)
            write_vector(
                "waveform/gmonopuls",
                name,
                f"exact, mpmath at {DPS} digits",
                {"t": t.tolist(), "fc": fc},
                {"x": [float(exact_gmonopuls(mp.mpf(float(ti)), fc)) for ti in t]},
            )
