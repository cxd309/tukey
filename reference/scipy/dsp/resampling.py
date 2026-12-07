"""
Resampling: upfirdn

The upfirdn references are exact: x upsampled by inserting up - 1 zeros between
samples, convolved exactly with h (each output an exact sum of exact products,
rounded once), then every down-th output kept from the first. Each generator
asserts scipy.signal.upfirdn agrees with it to within its own rounding, which
checks the definition and the output length.

An empty x isn't written: SciPy gives ceil((len(h) - up) / down) zeros, MATLAB
errors, and tukey returns an empty slice, which its own tests check.
"""

import numpy as np
import scipy as sc

from dsp.convolution import assert_close, exact_convolve
from write import write_vector


def exact_upfirdn(h: np.ndarray, x: np.ndarray, up: int, down: int) -> list[float]:
    """upsample x by up, convolve with h, keep every down-th, each output exact"""
    upsampled = np.zeros((len(x) - 1) * up + 1)
    upsampled[::up] = x
    return exact_convolve(upsampled, h)[::down]


def upfirdn_cases() -> list[tuple[str, np.ndarray, np.ndarray, int, int]]:
    """(name, h, x, up, down) for each vector"""
    rng = np.random.default_rng(seed=41)
    spike = 1e-3 * rng.standard_normal(300)
    spike[150] = 1e8  # rounding is relative to the largest output
    # resample_poly's filter for up 3, down 2, the main use of upfirdn
    resample_filter = 3 * sc.signal.firwin(61, 1 / 3, window=("kaiser", 5.0))
    return [
        ("integers", np.array([1.0, 2, 3]), np.array([1.0, 10, 100, 1000]), 2, 1),
        ("identity", rng.standard_normal(7), rng.standard_normal(40), 1, 1),
        ("up_only", rng.standard_normal(9), rng.standard_normal(30), 3, 1),
        ("down_only", rng.standard_normal(9), rng.standard_normal(50), 1, 3),
        ("up3_down2", rng.standard_normal(12), rng.standard_normal(40), 3, 2),
        ("up2_down3", rng.standard_normal(12), rng.standard_normal(40), 2, 3),
        # some phases of the filter have no taps at all
        (
            "filter_shorter_than_up",
            np.array([0.5, -0.25]),
            rng.standard_normal(20),
            4,
            1,
        ),
        ("one_tap", np.array([2.5]), rng.standard_normal(20), 3, 2),
        ("one_sample", rng.standard_normal(10), np.array([1.5]), 3, 2),
        ("large_down", rng.standard_normal(5), rng.standard_normal(100), 1, 7),
        # the output length isn't a multiple of down
        ("uneven_length", rng.standard_normal(8), rng.standard_normal(23), 5, 4),
        ("resample_filter", resample_filter, rng.standard_normal(500), 3, 2),
        ("mixed_magnitudes", rng.standard_normal(16), spike, 2, 3),
    ]


def generate_upfirdn() -> None:
    """the exact upsample, filter and downsample"""
    for name, h, x, up, down in upfirdn_cases():
        exact = exact_upfirdn(h, x, up, down)
        assert_close(name, "upfirdn", sc.signal.upfirdn(h, x, up, down), exact)
        write_vector(
            "upfirdn",
            name,
            "the exact scipy.signal.upfirdn(h, x, up, down): x upsampled with zeros, "
            "convolved with h, then every down-th output from the first",
            {"h": h.tolist(), "x": x.tolist(), "up": up, "down": down},
            {"y": exact},
        )
