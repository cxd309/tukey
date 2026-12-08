"""
Resampling: upfirdn, resample_poly and decimate

The upfirdn references are exact: x upsampled by inserting up - 1 zeros between
samples, convolved exactly with h (each output an exact sum of exact products,
rounded once), then every down-th output kept from the first. Each generator
asserts scipy.signal.upfirdn agrees with it to within its own rounding, which
checks the definition and the output length.

An empty x isn't written: SciPy gives ceil((len(h) - up) / down) zeros, MATLAB
errors, and tukey returns an empty slice, which its own tests check.

The resample_poly references are SciPy's own output, as its filter comes from
firwin, whose rounding tukey's FIRWin needn't share. Each is checked against the
definition: x upsampled and filtered exactly by up·h, then the output at each
k·down + (len(h) - 1) // 2, so h's delay is removed. Params give the filter as
SciPy's default (half and beta null), a Kaiser design of half-length
half·max(up, down) and beta, which is MATLAB's resample(x, p, q, n, beta), or a
filter h of its own. padtype is "constant", zeros beyond x's ends, or
"antireflect", odd reflection, 2·x[0] - x[k], whose definition reflects x far
enough that the filter never reaches past the extension.

The decimate references are SciPy's own output. n is null for the default order,
8 for iir and 20·q for fir, where MATLAB's fir default is 30, so the fir cases
with an n of 30 are the ones whose filter both share.
"""

import math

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


def kaiser_filter(up: int, down: int, half: int, beta: float) -> np.ndarray:
    """resample_poly's design, after up and down are reduced by their gcd"""
    rate = max(up, down)
    return sc.signal.firwin(2 * half * rate + 1, 1 / rate, window=("kaiser", beta))


def resample_poly_definition(
    x: np.ndarray, up: int, down: int, h: np.ndarray
) -> list[float]:
    """x upsampled and filtered exactly by up·h, then sampled every down from h's delay"""
    filtered = exact_upfirdn(up * h, x, up, 1)
    delay = (len(h) - 1) // 2
    n_out = -(-len(x) * up // down)
    return [filtered[k * down + delay] for k in range(n_out)]


def odd_extension(x: np.ndarray, e: int) -> np.ndarray:
    """x with e samples of odd reflection about each end, 2·x[0] - x[k]"""
    return np.concatenate([2 * x[0] - x[e:0:-1], x, 2 * x[-1] - x[-2 : -e - 2 : -1]])


def resample_poly_antireflect_definition(
    x: np.ndarray, up: int, down: int, h: np.ndarray
) -> list[float]:
    """resample_poly_definition on x extended past the filter's reach by odd reflection"""
    e = min(len(x) - 1, len(h) // up + 1)
    filtered = exact_upfirdn(up * h, odd_extension(x, e), up, 1)
    delay = (len(h) - 1) // 2 + e * up
    n_out = -(-len(x) * up // down)
    return [filtered[k * down + delay] for k in range(n_out)]


def resample_poly_cases() -> list[tuple[str, np.ndarray, int, int, dict]]:
    """(name, x, up, down, filter) for each vector, filter as written to params"""
    rng = np.random.default_rng(seed=43)
    n = np.arange(300)
    default = {"half": None, "beta": None, "h": None}
    return [
        ("up3_down2", rng.standard_normal(200), 3, 2, default),
        ("up2_down3", rng.standard_normal(200), 2, 3, default),
        ("down_only", rng.standard_normal(200), 1, 4, default),
        ("up_only", rng.standard_normal(60), 5, 1, default),
        # 44.1 kHz to 48 kHz, a 3201-tap filter
        ("cd_to_dat", rng.standard_normal(1000), 160, 147, default),
        # reduced by their gcd to 3/2, so the same filter as up3_down2's
        ("reduced_ratio", rng.standard_normal(200), 6, 4, default),
        ("unity", rng.standard_normal(50), 1, 1, default),
        ("equal_ratio", rng.standard_normal(50), 3, 3, default),
        # shorter than the filter, so every output feels the zero padding
        ("short", rng.standard_normal(5), 3, 2, default),
        ("one_sample", np.array([1.5]), 3, 2, default),
        ("tone", np.cos(2 * np.pi * 0.05 * n), 3, 2, default),
        # a ramp shows the zero padding at both ends
        ("ramp", 1 + 0.01 * n, 2, 3, default),
        (
            "kaiser_half5_beta8",
            rng.standard_normal(200),
            3,
            2,
            {"half": 5, "beta": 8.0, "h": None},
        ),
        (
            "kaiser_half20_beta2",
            rng.standard_normal(200),
            2,
            3,
            {"half": 20, "beta": 2.0, "h": None},
        ),
        (
            "filter_odd",
            rng.standard_normal(100),
            2,
            1,
            {"half": None, "beta": None, "h": sc.signal.firwin(31, 0.4).tolist()},
        ),
        # an even length's delay rounds down, (len(h) - 1) // 2
        (
            "filter_even",
            rng.standard_normal(100),
            3,
            2,
            {"half": None, "beta": None, "h": sc.signal.firwin(8, 0.3).tolist()},
        ),
    ]


def resample_poly_padding_cases() -> list[tuple[str, np.ndarray, int, int, dict]]:
    """(name, x, up, down, filter) for each vector padded by odd reflection"""
    rng = np.random.default_rng(seed=53)
    n = np.arange(300)
    default = {"half": None, "beta": None, "h": None}
    return [
        # a ramp shows the ends no longer droop
        ("antireflect_ramp", 1 + 0.01 * n, 2, 3, default),
        ("antireflect_up3_down2", rng.standard_normal(200).cumsum(), 3, 2, default),
        ("antireflect_down_only", rng.standard_normal(200).cumsum(), 1, 4, default),
        (
            "antireflect_cd_to_dat",
            rng.standard_normal(1000).cumsum(),
            160,
            147,
            default,
        ),
        # the shortest x the default filter at 1/4 can reflect, 40 samples each side
        ("antireflect_shortest", rng.standard_normal(41).cumsum(), 1, 4, default),
        # an even length reaches one upsampled sample further back than forward
        (
            "antireflect_filter_even",
            rng.standard_normal(100).cumsum(),
            3,
            2,
            {"half": None, "beta": None, "h": sc.signal.firwin(8, 0.3).tolist()},
        ),
    ]


def generate_resample_poly() -> None:
    """scipy.signal.resample_poly, checked against its definition"""
    cases = [(*case, "constant") for case in resample_poly_cases()]
    cases += [(*case, "antireflect") for case in resample_poly_padding_cases()]
    for name, x, up, down, spec, padtype in cases:
        g = math.gcd(up, down)
        u, d = up // g, down // g
        if spec["h"] is not None:
            h = np.array(spec["h"])
            got = sc.signal.resample_poly(x, up, down, window=h, padtype=padtype)
        elif spec["half"] is not None:
            h = kaiser_filter(u, d, spec["half"], spec["beta"])
            got = sc.signal.resample_poly(x, up, down, window=h, padtype=padtype)
        else:
            got = sc.signal.resample_poly(x, up, down, padtype=padtype)
        if u == d == 1:
            exact = x.tolist()  # SciPy returns a copy, unfiltered
        else:
            if spec["h"] is None and spec["half"] is None:
                h = kaiser_filter(u, d, 10, 5.0)
            definition = resample_poly_definition
            if padtype == "antireflect":
                definition = resample_poly_antireflect_definition
            exact = definition(x, u, d, h)
        assert_close(name, "resample_poly", got, exact)
        write_vector(
            "resample_poly",
            name,
            "scipy.signal.resample_poly(x, up, down, padtype=padtype), with the "
            "Kaiser design of half-length half·max(up, down) and beta, or the "
            "filter h, where given",
            {"x": x.tolist(), "up": up, "down": down, **spec, "padtype": padtype},
            {"y": got.tolist()},
        )


def decimate_cases() -> list[tuple[str, np.ndarray, int, int | None, str]]:
    """(name, x, q, n, ftype) for each vector, n None for the default order"""
    rng = np.random.default_rng(seed=47)
    tone = np.cos(2 * np.pi * 0.02 * np.arange(500))
    return [
        ("iir_q2", rng.standard_normal(100), 2, None, "iir"),
        # 100 isn't a multiple of 3, so MATLAB keeps different samples to SciPy
        ("iir_q3", rng.standard_normal(100), 3, None, "iir"),
        ("iir_q3_multiple", rng.standard_normal(102), 3, None, "iir"),
        ("iir_q4", rng.standard_normal(257), 4, None, "iir"),
        ("iir_q5_tone", tone, 5, None, "iir"),
        ("iir_q8", rng.standard_normal(400), 8, None, "iir"),
        # the largest factor MATLAB decimates without a warning
        ("iir_q13", rng.standard_normal(1000), 13, None, "iir"),
        ("iir_order4", rng.standard_normal(100), 3, 4, "iir"),
        ("iir_order12", rng.standard_normal(200), 2, 12, "iir"),
        # a ramp shows each end's padding
        ("iir_ramp", 1 + 0.01 * np.arange(120), 3, None, "iir"),
        # one sample more than sosfiltfilt's padding of 27 needs
        ("iir_shortest", rng.standard_normal(28), 3, None, "iir"),
        ("fir_q2", rng.standard_normal(200), 2, None, "fir"),
        ("fir_q3", rng.standard_normal(301), 3, None, "fir"),
        ("fir_q5_tone", tone, 5, None, "fir"),
        # order 30 is MATLAB's default, fir1(30, 1/q), the same filter as firwin(31, 1/q)
        ("fir_order30", rng.standard_normal(100), 3, 30, "fir"),
        ("fir_order20", rng.standard_normal(150), 4, 20, "fir"),
    ]


def generate_decimate() -> None:
    """scipy.signal.decimate, zero phase"""
    for name, x, q, n, ftype in decimate_cases():
        y = sc.signal.decimate(x, q, n=n, ftype=ftype)
        assert len(y) == -(-len(x) // q), name
        write_vector(
            "decimate",
            name,
            "scipy.signal.decimate(x, q, n, ftype), zero phase: by default cheby1(8, 0.05, 0.8/q) "
            "through sosfiltfilt for iir, and firwin(20·q + 1, 1/q) through resample_poly for fir",
            {"x": x.tolist(), "q": q, "n": n, "ftype": ftype},
            {"y": y.tolist()},
        )
