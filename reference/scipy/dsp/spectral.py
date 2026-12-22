"""
Spectral analysis: the STFT, at FFT bins and at chosen frequencies, its
inverse, the spectrogram, Welch's method, the periodogram, the cross spectral
density, the coherence, and the periodogram of uneven samples

Every case passes its window as an array, so the segment length is the window's
and both sources transform exactly the same thing, with per-segment detrending
off unless a case is testing it. Time-frequency outputs are written
[segment][frequency], tukey's layout.
"""

import math
import warnings
from fractions import Fraction
from typing import Final

import numpy as np
import scipy as sc

from write import complex_json, write_vector

FS: Final = 1000.0  # Hz, for every case but the band zoom
LENGTH: Final = 4096


def spectral_signals() -> dict[str, np.ndarray]:
    """two tones in noise, and a chirp, LENGTH samples at FS"""
    t = np.arange(LENGTH) / FS
    rng = np.random.default_rng(seed=11)
    tones = (
        np.sin(2 * np.pi * 50 * t)
        + 0.5 * np.sin(2 * np.pi * 123.4 * t)  # between bins at every length used
        + 0.1 * rng.standard_normal(LENGTH)
    )
    chirp = sc.signal.chirp(t, f0=10, t1=t[-1], f1=400)
    return {"tones": tones, "chirp": chirp}


def spectral_windows() -> dict[str, np.ndarray]:
    """a periodic window, a symmetric one of odd length, and a rectangular one"""
    return {
        "hann256": sc.signal.windows.hann(256, sym=False),
        "hamming255": sc.signal.windows.hamming(255),
        "boxcar128": sc.signal.windows.boxcar(128),
    }


def segment_starts(n: int, length: int, overlap: int) -> range:
    """the start of every whole segment: a partial last one is dropped"""
    return range(0, n - length + 1, length - overlap)


def plain_stft(
    x: np.ndarray, window: np.ndarray, overlap: int, nfft: int, two_sided: bool
) -> np.ndarray:
    """
    the textbook STFT, [segment][frequency]:
    each windowed segment's FFT, with its phase measured from the segment's start and no scaling
    """
    length = len(window)
    transform = np.fft.fft if two_sided else np.fft.rfft
    return np.array(
        [
            transform(window * x[s : s + length], nfft)
            for s in segment_starts(len(x), length, overlap)
        ]
    )


def twiddles(f: float, fs: float, length: int) -> tuple[np.ndarray, np.ndarray]:
    """
    cos and sin of 2πfn/fs for n = 0 to length-1, with fn/fs reduced to a
    fraction of a turn exactly, in rationals, before it's rounded. Computing
    2πfn/fs in floats instead rounds an angle of up to hundreds of radians,
    which put the sums 1e-14 from the true values
    """
    turns = [float((Fraction(f) * n / Fraction(fs)) % 1) for n in range(length)]
    phase = 2 * np.pi * np.array(turns)
    return np.cos(phase), np.sin(phase)


def exact_dft(segment: np.ndarray, cos: np.ndarray, sin: np.ndarray) -> complex:
    """
    sum w[n]·x[n]·e^(-j2πfn/fs) for one windowed segment, given its twiddles,
    each part summed exactly with math.fsum
    """
    re = math.fsum((segment * cos).tolist())
    im = -math.fsum((segment * sin).tolist())
    return complex(re, im)


def generate_stft() -> None:
    """scipy.signal.stft without padding, scaled back to the plain transform"""
    signals, windows = spectral_signals(), spectral_windows()
    tones, chirp = signals["tones"], signals["chirp"]
    cases = [
        # name, x, window, overlap, nfft (None for the window's length), two-sided
        ("tones_hann256", tones, "hann256", 128, None, False),
        ("tones_hann256_overlap0", tones, "hann256", 0, None, False),
        ("chirp_hamming255_overlap200", chirp, "hamming255", 200, None, False),
        ("tones_hann256_nfft512", tones, "hann256", 128, 512, False),
        ("tones_hamming255_nfft301", tones, "hamming255", 127, 301, False),  # odd
        ("tones_boxcar128", tones, "boxcar128", 64, None, False),
        (
            "partial_hann256",
            tones[:4000],
            "hann256",
            128,
            None,
            False,
        ),  # a partial last segment
        ("one_segment", tones[:256], "hann256", 128, None, False),
        ("tones_hann256_twosided", tones, "hann256", 128, None, True),
    ]
    for name, x, wname, overlap, nfft, two_sided in cases:
        w = windows[wname]
        f, t, z = sc.signal.stft(
            x,
            fs=FS,
            window=w,
            nperseg=len(w),
            noverlap=overlap,
            nfft=nfft,
            detrend=False,
            return_onesided=not two_sided,
            boundary=None,
            padded=False,
            scaling="spectrum",
        )
        values = z.T * w.sum()  # 'spectrum' divides by the window's sum
        plain = plain_stft(x, w, overlap, nfft or len(w), two_sided)
        assert np.allclose(values, plain, rtol=1e-12, atol=1e-12 * abs(plain).max()), (
            f"{name}: scipy's stft isn't the plain transform scaled by 1/sum(w)"
        )
        write_vector(
            "stft",
            name,
            "scipy.signal.stft(boundary=None, padded=False, detrend=False) * sum(window)",
            {
                "x": x.tolist(),
                "fs": FS,
                "window": w.tolist(),
                "overlap": overlap,
                "nfft": nfft,
                "two_sided": two_sided,
            },
            {
                "frequencies": f.tolist(),
                "times": t.tolist(),
                "values": complex_json(values),
            },
        )


def generate_stft_frequencies() -> None:
    """the STFT at chosen frequencies, each summed exactly"""
    signals, windows = spectral_signals(), spectral_windows()
    tones = signals["tones"]
    # a band of interest at fine resolution: 0.1 Hz steps, where a 1250-sample
    # window at 250 Hz has FFT bins every 0.2 Hz
    zoom_fs = 250.0
    zoom_t = np.arange(5000) / zoom_fs
    zoom_rng = np.random.default_rng(seed=12)
    zoom_x = (
        np.sin(2 * np.pi * 3.2 * zoom_t)
        + 0.3 * np.sin(2 * np.pi * 7.75 * zoom_t)
        + 0.1 * zoom_rng.standard_normal(len(zoom_t))
    )
    cases = [
        # name, x, fs, window, overlap, frequencies
        (
            "tones_between_bins",
            tones,
            FS,
            windows["hann256"],
            128,
            np.array([0.0, 12.3, 50.0, 123.4, 499.9, 500.0]),  # DC and Nyquist included
        ),
        (
            "tones_fft_bins",  # exactly the FFT's bins: must agree with stft
            tones,
            FS,
            windows["hann256"],
            128,
            np.arange(129) * FS / 256,
        ),
        (
            "band_zoom",
            zoom_x,
            zoom_fs,
            sc.signal.windows.hamming(1250),
            250,
            np.arange(5, 201) / 10,  # 0.5 to 20 Hz
        ),
    ]
    for name, x, fs, w, overlap, freqs in cases:
        length = len(w)
        starts = segment_starts(len(x), length, overlap)
        turns = [twiddles(f, fs, length) for f in freqs]  # the same for every segment
        values = np.array(
            [
                [exact_dft(w * x[s : s + length], cos, sin) for cos, sin in turns]
                for s in starts
            ]
        )
        times = np.array([(s + length / 2) / fs for s in starts])  # as scipy's stft
        if name == "tones_fft_bins":
            plain = plain_stft(x, w, overlap, length, False)
            assert np.allclose(
                values, plain, rtol=1e-12, atol=1e-12 * abs(plain).max()
            ), "the exact sums disagree with the FFT at its own bins"
        write_vector(
            "stft_frequencies",
            name,
            "sum w[n]·x[n]·exp(-j2πfn/fs) per segment, summed exactly with math.fsum",
            {
                "x": x.tolist(),
                "fs": fs,
                "window": w.tolist(),
                "overlap": overlap,
                "frequencies": freqs.tolist(),
            },
            {
                "frequencies": freqs.tolist(),
                "times": times.tolist(),
                "values": complex_json(values),
            },
        )


def weighted_overlap_add(
    values: np.ndarray, window: np.ndarray, overlap: int, nfft: int, two_sided: bool
) -> np.ndarray:
    """
    the textbook inverse STFT: each segment's inverse transform, windowed again
    and added up, over the sum of the squared windows. Samples no window
    reaches are 0
    """
    n, step = len(window), len(window) - overlap
    inverse = np.fft.ifft if two_sided else np.fft.irfft
    x = np.zeros(n + (len(values) - 1) * step)
    weight = np.zeros(len(x))
    for i, spectrum in enumerate(values):
        x[i * step : i * step + n] += window * inverse(spectrum, nfft)[:n].real
        weight[i * step : i * step + n] += window**2
    return np.divide(x, weight, out=np.zeros(len(x)), where=weight > 0)


def generate_istft() -> None:
    """
    scipy.signal.istft of plain transforms, unpadded: some straight from a
    signal, which must come back, and some changed first, so that neighbouring
    segments disagree and how they're weighted matters
    """
    tones = spectral_signals()["tones"][:2048]
    windows = spectral_windows()
    # how far each value's size and phase are changed, at random
    unchanged = (0.0, 0.0)
    cases = {
        # name: x, window, overlap, nfft, two-sided, (gain spread, phase spread)
        # the window starts at 0, so the first sample is lost, and comes back as 0
        "hann256": (tones, "hann256", 128, None, False, unchanged),
        "hamming255_overlap200": (tones, "hamming255", 200, None, False, unchanged),
        "hamming255_overlap0": (tones, "hamming255", 0, None, False, unchanged),
        "hann256_nfft512": (tones, "hann256", 128, 512, False, unchanged),
        "hamming255_nfft301": (tones, "hamming255", 127, 301, False, unchanged),  # odd
        # a partial last segment, which isn't in the transform, so it's lost
        "partial_boxcar128": (tones[:2000], "boxcar128", 64, None, False, unchanged),
        "one_segment": (tones[:255], "hamming255", 127, None, False, unchanged),
        "twosided": (tones, "hann256", 128, None, True, unchanged),
        "masked": (tones, "hamming255", 200, None, False, (1.0, 0.0)),
        "masked_nfft512": (tones, "hamming255", 127, 512, False, (1.0, 0.0)),
        # DC and Nyquist get an imaginary part, which a real signal can't have
        "rotated": (tones, "hann256", 192, None, False, (0.0, 1.0)),
    }
    for name, (x, wname, overlap, nfft, two_sided, (gain, phase)) in cases.items():
        w = windows[wname]
        n = nfft or len(w)
        values = plain_stft(x, w, overlap, n, two_sided)
        rng = np.random.default_rng(seed=15)
        values = values * (1 - gain * rng.random(values.shape))
        values = values * np.exp(1j * phase * rng.uniform(-1, 1, values.shape))
        with warnings.catch_warnings():
            # it warns about the lost first sample, which is meant
            warnings.filterwarnings("ignore", message="NOLA condition failed")
            _, got = sc.signal.istft(
                values.T / w.sum(),  # 'spectrum' multiplies by the window's sum
                fs=FS,
                window=w,
                nperseg=len(w),
                noverlap=overlap,
                nfft=n,
                input_onesided=not two_sided,
                boundary=False,
                scaling="spectrum",
            )
        got = got.real  # complex when two-sided, with nothing in the imaginary part
        assert sc.signal.check_NOLA(w, len(w), overlap), name
        plain = weighted_overlap_add(values, w, overlap, n, two_sided)
        assert np.allclose(got, plain, rtol=0, atol=1e-12), name
        if (gain, phase) == unchanged:
            first = 1 if w[0] == 0 else 0
            assert np.allclose(got[first:], x[first : len(got)], rtol=0, atol=1e-10), (
                f"{name}: the signal didn't come back"
            )
        f = np.fft.fftfreq(n, 1 / FS) if two_sided else np.fft.rfftfreq(n, 1 / FS)
        write_vector(
            "istft",
            name,
            "scipy.signal.istft(boundary=False), of values / sum(window)",
            {
                "frequencies": f.tolist(),
                "values": complex_json(values),
                "fs": FS,
                "window": w.tolist(),
                "overlap": overlap,
                "nfft": nfft,
                "two_sided": two_sided,
            },
            {"x": got.tolist()},
        )


def generate_spectrogram() -> None:
    """scipy.signal.spectrogram's power, density and spectrum scaled"""
    signals, windows = spectral_signals(), spectral_windows()
    tones, chirp = signals["tones"], signals["chirp"]
    cases = [
        # name, x, window, overlap, nfft, scaling
        ("tones_hann256_density", tones, "hann256", 128, None, "density"),
        ("tones_hann256_spectrum", tones, "hann256", 128, None, "spectrum"),
        ("chirp_hamming255_nfft301", chirp, "hamming255", 200, 301, "density"),
        ("tones_boxcar128_overlap0", tones, "boxcar128", 0, None, "spectrum"),
    ]
    for name, x, wname, overlap, nfft, scaling in cases:
        w = windows[wname]
        f, t, sxx = sc.signal.spectrogram(
            x,
            fs=FS,
            window=w,
            nperseg=len(w),
            noverlap=overlap,
            nfft=nfft,
            detrend=False,
            scaling=scaling,
            mode="psd",
        )
        write_vector(
            "spectrogram",
            name,
            f"scipy.signal.spectrogram(detrend=False, scaling={scaling!r}, mode='psd')",
            {
                "x": x.tolist(),
                "fs": FS,
                "window": w.tolist(),
                "overlap": overlap,
                "nfft": nfft,
                "scaling": scaling,
            },
            {"frequencies": f.tolist(), "times": t.tolist(), "values": sxx.T.tolist()},
        )


def generate_welch() -> None:
    """scipy.signal.welch: scalings, averages, and per-segment detrending"""
    signals, windows = spectral_signals(), spectral_windows()
    tones, chirp = signals["tones"], signals["chirp"]
    offset = tones + 5.0  # a large mean, so detrending each segment matters
    cases = [
        # name, x, window, overlap, nfft, scaling, average, detrend
        ("tones_hann256", tones, "hann256", 128, None, "density", "mean", "none"),
        (
            "tones_hann256_spectrum",
            tones,
            "hann256",
            128,
            None,
            "spectrum",
            "mean",
            "none",
        ),
        (
            "tones_hann256_median",
            tones,
            "hann256",
            128,
            None,
            "density",
            "median",
            "none",
        ),
        (
            "chirp_hamming255_nfft512",
            chirp,
            "hamming255",
            200,
            512,
            "density",
            "mean",
            "none",
        ),
        (
            "partial_boxcar128",
            tones[:4000],
            "boxcar128",
            64,
            None,
            "density",
            "mean",
            "none",
        ),
        ("offset_hann256", offset, "hann256", 128, None, "density", "mean", "none"),
        (
            "offset_hann256_constant",
            offset,
            "hann256",
            128,
            None,
            "density",
            "mean",
            "constant",
        ),
        (
            "offset_hann256_linear",
            offset,
            "hann256",
            128,
            None,
            "density",
            "mean",
            "linear",
        ),
    ]
    for name, x, wname, overlap, nfft, scaling, average, detrend in cases:
        w = windows[wname]
        f, pxx = sc.signal.welch(
            x,
            fs=FS,
            window=w,
            nperseg=len(w),
            noverlap=overlap,
            nfft=nfft,
            detrend=False if detrend == "none" else detrend,
            scaling=scaling,
            average=average,
        )
        write_vector(
            "welch",
            name,
            f"scipy.signal.welch(detrend={detrend!r}, scaling={scaling!r}, average={average!r})",
            {
                "x": x.tolist(),
                "fs": FS,
                "window": w.tolist(),
                "overlap": overlap,
                "nfft": nfft,
                "scaling": scaling,
                "average": average,
                "detrend": detrend,
            },
            {"frequencies": f.tolist(), "power": pxx.tolist()},
        )


def generate_periodogram() -> None:
    """scipy.signal.periodogram of the whole signal"""
    tones = spectral_signals()["tones"]
    cases = [
        # name, window, nfft, scaling
        ("tones_boxcar", sc.signal.windows.boxcar(LENGTH), None, "density"),
        (
            "tones_hann_spectrum",
            sc.signal.windows.hann(LENGTH, sym=False),
            None,
            "spectrum",
        ),
        ("tones_boxcar_nfft8192", sc.signal.windows.boxcar(LENGTH), 8192, "density"),
    ]
    for name, w, nfft, scaling in cases:
        f, pxx = sc.signal.periodogram(
            tones, fs=FS, window=w, nfft=nfft, detrend=False, scaling=scaling
        )
        write_vector(
            "periodogram",
            name,
            f"scipy.signal.periodogram(detrend=False, scaling={scaling!r})",
            {
                "x": tones.tolist(),
                "fs": FS,
                "window": w.tolist(),
                "nfft": nfft,
                "scaling": scaling,
            },
            {"frequencies": f.tolist(), "power": pxx.tolist()},
        )


def sensor_pair() -> tuple[np.ndarray, np.ndarray]:
    """
    two sensors on one structure: y is the tones 7 samples later and halved,
    with noise of its own and a 200 Hz tone that x doesn't have
    """
    x = spectral_signals()["tones"]
    t = np.arange(LENGTH) / FS
    rng = np.random.default_rng(seed=13)
    y = 0.5 * np.concatenate([np.zeros(7), x[:-7]])
    y += 0.2 * np.sin(2 * np.pi * 200 * t) + 0.05 * rng.standard_normal(LENGTH)
    return x, y


def segment_transforms(
    x: np.ndarray, window: np.ndarray, overlap: int, nfft: int, detrend: str
) -> np.ndarray:
    """each segment's one-sided transform, [segment][frequency], detrended first"""
    n = len(window)
    segments = np.array([x[s : s + n] for s in segment_starts(len(x), n, overlap)])
    if detrend != "none":
        segments = sc.signal.detrend(segments, type=detrend)
    return np.fft.rfft(window * segments, nfft)


def generate_csd() -> None:
    """scipy.signal.csd: conj(X)·Y, averaged over segments"""
    x, y = sensor_pair()
    windows = spectral_windows()
    cases = {
        # name: x, y, window, overlap, nfft, scaling, average, detrend, two-sided
        "hann256": (x, y, "hann256", 128, None, "density", "mean", "none", False),
        # swapping x and y conjugates it
        "swapped": (y, x, "hann256", 128, None, "density", "mean", "none", False),
        # a signal with itself, which is welch's
        "itself": (x, x, "hann256", 128, None, "density", "mean", "none", False),
        "spectrum": (x, y, "hann256", 128, None, "spectrum", "mean", "none", False),
        # the medians of the real and imaginary parts, each on its own
        "median": (x, y, "hann256", 128, None, "density", "median", "none", False),
        "twosided": (x, y, "hann256", 128, None, "density", "mean", "none", True),
        "hamming255_nfft512": (
            x, y, "hamming255", 200, 512, "density", "mean", "none", False,
        ),
        "hamming255_nfft301": (  # odd, so there's no bin at Nyquist
            x, y, "hamming255", 127, 301, "density", "mean", "none", False,
        ),
        "partial_boxcar128": (  # a partial last segment
            x[:4000], y[:4000], "boxcar128", 64, None, "density", "mean", "none", False,
        ),
        # different large means, so detrending each segment matters
        "constant": (
            x + 5, y - 3, "hann256", 128, None, "density", "mean", "constant", False,
        ),
        "linear": (
            x + 5, y - 3, "hann256", 128, None, "density", "mean", "linear", False,
        ),
    }  # fmt: skip
    for name, case in cases.items():
        u, v, wname, overlap, nfft, scaling, average, detrend, two_sided = case
        w = windows[wname]
        f, pxy = sc.signal.csd(
            u,
            v,
            fs=FS,
            window=w,
            nperseg=len(w),
            noverlap=overlap,
            nfft=nfft,
            detrend=False if detrend == "none" else detrend,
            return_onesided=not two_sided,
            scaling=scaling,
            average=average,
        )
        if average == "mean" and not two_sided:
            n = nfft or len(w)
            tu = segment_transforms(u, w, overlap, n, detrend)
            tv = segment_transforms(v, w, overlap, n, detrend)
            plain = (tu.conj() * tv).mean(axis=0)
            plain /= FS * (w**2).sum() if scaling == "density" else w.sum() ** 2
            plain[1 : (n + 1) // 2] *= 2  # not DC, or Nyquist for an even n
            assert np.allclose(pxy, plain, rtol=0, atol=1e-13 * abs(plain).max()), name
        write_vector(
            "csd",
            name,
            f"scipy.signal.csd(detrend={detrend!r}, scaling={scaling!r}, average={average!r})",
            {
                "x": u.tolist(),
                "y": v.tolist(),
                "fs": FS,
                "window": w.tolist(),
                "overlap": overlap,
                "nfft": nfft,
                "scaling": scaling,
                "average": average,
                "detrend": detrend,
                "two_sided": two_sided,
            },
            {"frequencies": f.tolist(), "values": complex_json(pxy)},
        )


def generate_coherence() -> None:
    """scipy.signal.coherence: |Pxy|² / (Pxx·Pyy), from 0 to 1"""
    x, y = sensor_pair()
    noise = np.random.default_rng(seed=14).standard_normal(LENGTH)
    windows = spectral_windows()
    cases = {
        # name: x, y, window, overlap, nfft, detrend
        "hann256": (x, y, "hann256", 128, None, "none"),
        "unrelated": (x, noise, "hann256", 128, None, "none"),  # close to 0
        "scaled": (x, -2 * x, "hann256", 128, None, "none"),  # 1 everywhere
        # 1 everywhere too, whatever the signals, as there's nothing to average
        "one_segment": (x[:256], noise[:256], "hann256", 128, None, "none"),
        "hamming255_nfft512": (x, y, "hamming255", 200, 512, "none"),
        "partial_boxcar128": (x[:4000], y[:4000], "boxcar128", 64, None, "none"),
        "constant": (x + 5, y - 3, "hann256", 128, None, "constant"),
        "linear": (x + 5, y - 3, "hann256", 128, None, "linear"),
    }
    for name, (u, v, wname, overlap, nfft, detrend) in cases.items():
        w = windows[wname]
        f, cxy = sc.signal.coherence(
            u,
            v,
            fs=FS,
            window=w,
            nperseg=len(w),
            noverlap=overlap,
            nfft=nfft,
            detrend=False if detrend == "none" else detrend,
        )
        if name in ("scaled", "one_segment"):
            assert np.allclose(cxy, 1, rtol=0, atol=1e-12), name
        write_vector(
            "coherence",
            name,
            f"scipy.signal.coherence(detrend={detrend!r})",
            {
                "x": u.tolist(),
                "y": v.tolist(),
                "fs": FS,
                "window": w.tolist(),
                "overlap": overlap,
                "nfft": nfft,
                "detrend": detrend,
            },
            {"frequencies": f.tolist(), "coherence": cxy.tolist()},
        )


def fitted_power(
    x: np.ndarray, times: np.ndarray, frequency: float, fitted_mean: bool
) -> float:
    """
    how much of x's mean square the sine at frequency that best fits it, by
    least squares, accounts for. With a fitted mean, that's beyond what x's
    mean accounts for on its own
    """
    angle = 2 * np.pi * frequency * (times - times[0])
    columns = [np.cos(angle), np.sin(angle)]
    before = x
    if fitted_mean:
        columns.append(np.ones(len(x)))
        before = x - x.mean()
    fit = np.linalg.lstsq(np.column_stack(columns), before, rcond=1e-12)[0]
    after = before - np.column_stack(columns) @ fit
    return ((before - after) * (before + after)).mean()


def generate_lombscargle() -> None:
    """
    scipy.signal.lombscargle, of x less its mean or with a fitted mean, scaled
    as the other power spectra are: a sine's power is half its amplitude
    squared, if the samples cover its cycle evenly, and the density is that
    times the number of samples over the average sample rate
    """
    rng = np.random.default_rng(seed=16)
    n, rate = 400, 100.0

    def signal(t: np.ndarray) -> np.ndarray:
        noise = 0.1 * rng.standard_normal(len(t))
        tones = np.sin(2 * np.pi * 5 * t) + 0.5 * np.sin(2 * np.pi * 12.3 * t + 1)
        return tones + noise + 0.4

    even = np.arange(n) / rate
    uneven = np.sort(rng.uniform(0, n / rate, n))
    jittered = even + rng.uniform(0, 0.4 / rate, n)
    present = (even < 1.1) | (even >= 1.9)  # nothing recorded for 0.8 s
    present &= rng.random(n) > 0.1  # and 1 in 10 samples dropped elsewhere
    gaps = even[present]
    # none from the bottom of each 5 Hz cycle, so the samples' mean isn't the
    # signal's. Less that mean, the largest peak is at 10 Hz, not 5 Hz, where
    # a fitted mean puts it
    tops = uneven[np.sin(2 * np.pi * 5 * uneven) > -0.3]
    grid = np.arange(0, 201) / 4  # 0 to 50 Hz, half the average rate
    x_uneven = signal(uneven)
    x_tops = signal(tops)
    cases = {
        # name: x, times, frequencies, scaling, fitted mean
        "uneven_density": (x_uneven, uneven, grid, "density", False),
        "uneven_spectrum": (x_uneven, uneven, grid, "spectrum", False),
        "uneven_normalized": (x_uneven, uneven, grid, "normalized", False),
        "uneven_fitted_mean": (x_uneven, uneven, grid, "density", True),
        "jittered": (signal(jittered), jittered, grid, "density", False),
        "gaps": (signal(gaps), gaps, grid, "density", False),
        # evenly spaced, at the FFT's bins: the periodogram's, with the mean removed
        "even": (signal(even), even, np.arange(n // 2 + 1) / 4, "density", False),
        "tops": (x_tops, tops, grid, "spectrum", False),
        "tops_fitted_mean": (x_tops, tops, grid, "spectrum", True),
        "tops_normalized_fitted_mean": (x_tops, tops, grid, "normalized", True),
        # a tone well above half the average rate, which uneven samples can tell
        # from its alias
        "above_nyquist": (
            np.sin(2 * np.pi * 80 * uneven), uneven, np.arange(0, 241) / 2,
            "spectrum", False,
        ),
        # less than a cycle in the whole signal, where the fit is least certain
        "under_one_cycle": (
            x_uneven, uneven, np.arange(1, 11) / 40, "spectrum", False,
        ),
        "under_one_cycle_fitted_mean": (
            x_uneven, uneven, np.arange(1, 11) / 40, "spectrum", True,
        ),
    }  # fmt: skip
    for name, (x, times, frequencies, scaling, fitted_mean) in cases.items():
        count = len(x)
        average_rate = (count - 1) / (times[-1] - times[0])
        centred = x if fitted_mean else x - x.mean()
        power = sc.signal.lombscargle(
            times,
            centred,
            2 * np.pi * frequencies,  # it takes rad/s
            normalize=scaling == "normalized",
            floating_mean=fitted_mean,
        )
        plain = np.array(
            [fitted_power(centred, times, f, fitted_mean) for f in frequencies]
        )
        if scaling == "normalized":
            plain /= x.var()
            description = "scipy.signal.lombscargle(normalize=True"
        else:
            # it gives a sine's power as amplitude^2 * count / 4
            scale = 1 if scaling == "spectrum" else count / average_rate
            power = power * 2 / count * scale
            plain *= scale
            description = "scaled scipy.signal.lombscargle(normalize=False"
        assert np.allclose(power, plain, rtol=0, atol=1e-11 * plain.max()), name
        if name.startswith("tops"):
            peak = frequencies[power.argmax()]
            assert peak == (5 if fitted_mean else 10), f"{name}: peak at {peak} Hz"
        if name == "even":
            _, same = sc.signal.periodogram(x, rate, detrend="constant")
            assert np.allclose(power, same, rtol=0, atol=1e-11 * same.max()), name
        write_vector(
            "lombscargle",
            name,
            f"{description}, floating_mean={fitted_mean})",
            {
                "x": x.tolist(),
                "times": times.tolist(),
                "frequencies": frequencies.tolist(),
                "scaling": scaling,
                "fitted_mean": fitted_mean,
            },
            {"power": power.tolist()},
        )
