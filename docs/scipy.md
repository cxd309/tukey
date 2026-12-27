<a href="../README.md"><img src="../images/logo.svg" alt="tukey" width="120" align="right"></a>

# Coming from SciPy

How to port existing applications from SciPy, or how to use tukey for engineers familiar with SciPy and NumPy.

## Packages

tukey is four packages, each usable on its own, mirroring SciPy's:

| Package          | For                                                                                     | SciPy                                                         |
| ---------------- | --------------------------------------------------------------------------------------- | ------------------------------------------------------------- |
| `tukey/fft`      | [Fourier transforms](#fft)                                                              | `scipy.fft`                                                   |
| `tukey/window`   | [window functions](#window)                                                             | `scipy.signal.windows`                                        |
| `tukey/waveform` | [test signals](#waveform)                                                               | `scipy.signal`'s waveforms, and `numpy.sinc`                  |
| `tukey/dsp`      | [filter design, filtering, signals, resampling, spectral analysis and reductions](#dsp) | `scipy.signal`, and NumPy's `sum`, `percentile`, `diff`, etc. |

## The basics

- Filter design takes a band, `dsp.Lowpass(Wn)`, `dsp.Highpass(Wn)`, `dsp.Bandpass(W1, W2)` or `dsp.Bandstop(W1, W2)`,
  rather than `btype`, and returns zeros, poles and gain (ZPK form), the same as `output='zpk'`.
  Call `BA()` for `(b, a)` or `SOS()` for sections.
- Frequencies for a design are fractions of Nyquist, the same as SciPy without `fs=`.
  `dsp.HzToNyquist(f, fs)` converts from Hz.
- Keyword arguments are passed as options, e.g. `padtype='even'` is `dsp.PaddingEven()` and `norm='ortho'` is `fft.NormOrtho()`.
- A function that can fail returns an error, where SciPy raises an exception.
- Functions take one-dimensional `[]float64`, so there is no `axis`, work a 2-D array row by row.

See [Accuracy](accuracy.md) for output accuracy comparison against each function.

## fft

| SciPy                                   | tukey                             |
| --------------------------------------- | --------------------------------- |
| `scipy.fft.fft(x)`                      | `y, err := fft.Forward(x)`        |
| `scipy.fft.fft(x, n)`                   | `fft.Forward(x, fft.N(n))`        |
| `scipy.fft.fft(x, norm='ortho')`        | `fft.Forward(x, fft.NormOrtho())` |
| `scipy.fft.ifft(X)`                     | `x, err := fft.Inverse(X)`        |
| `scipy.fft.rfft(x)`                     | `y, err := fft.ForwardReal(x)`    |
| `scipy.fft.irfft(X, n)`                 | `x, err := fft.InverseReal(X, n)` |
| `scipy.fft.fftfreq(n, d)`               | `f, err := fft.Freq(n, d)`        |
| `scipy.fft.rfftfreq(n, d)`              | `f, err := fft.RealFreq(n, d)`    |
| `scipy.fft.fftshift(X)`                 | `fft.Shift(X)`                    |
| `scipy.fft.ifftshift(X)`                | `fft.InverseShift(X)`             |
| `scipy.fft.next_fast_len(n, real=True)` | `fft.FastLength(n)`               |

### Differences to note:

- An empty input is an error, the same as SciPy.
- `fft.FastLength` allows factors of 2, 3 and 5, the same as `next_fast_len(n, real=True)`,
  where SciPy's default also allows 7 and 11.

## window

Every `scipy.signal.windows` window has the same name in Go's style, e.g. `blackmanharris` is `window.BlackmanHarris`.
`sym=False` is `window.Periodic()`.

| SciPy                                    | tukey                                                                  |
| ---------------------------------------- | ---------------------------------------------------------------------- |
| `hann(n)`                                | `w, err := window.Hann(n)`                                             |
| `hann(n, sym=False)`                     | `window.Hann(n, window.Periodic())`                                    |
| `kaiser(n, beta)`                        | `window.Kaiser(n, beta)`                                               |
| `taylor(n, nbar, sll, norm=False)`       | `window.Taylor(n, nbar, sll, window.Unnormalised())`                   |
| `exponential(n, center, tau, sym=False)` | `window.Exponential(n, tau, window.Periodic(), window.Center(center))` |
| `get_window('hann', n)`                  | `window.Hann(n)`, calling the window directly                          |

### Differences to note:

- Symmetric windows are exactly symmetric, where SciPy's are to within a few ULP.
- `dpss` isn't supported.

## waveform

Each waveform takes the sample times `t`, the same as SciPy, and `waveform.Timebase` builds them.

| SciPy or NumPy                                                | tukey                                                                                     |
| ------------------------------------------------------------- | ----------------------------------------------------------------------------------------- |
| `numpy.arange(n) / fs`                                        | `t, err := waveform.Timebase(n, fs)`                                                      |
| `chirp(t, f0, t1, f1)`                                        | `x, err := waveform.Chirp(t, f0, t1, f1)`                                                 |
| `chirp(t, f0, t1, f1, method='logarithmic')`                  | `waveform.Chirp(t, f0, t1, f1, waveform.Logarithmic())`                                   |
| `chirp(t, f0, t1, f1, method='quadratic', vertex_zero=False)` | `waveform.Chirp(t, f0, t1, f1, waveform.Quadratic(), waveform.VertexAtT1())`              |
| `chirp(t, f0, t1, f1, phi=phi)`                               | `waveform.Chirp(t, f0, t1, f1, waveform.Phase(phi))`                                      |
| `sweep_poly(t, poly)`                                         | `x, err := waveform.SweepPoly(t, poly)`                                                   |
| `numpy.cos(2 * numpy.pi * f * t)`                             | `x, err := waveform.Tone(t, f)`                                                           |
| `square(t, duty)`                                             | `x, err := waveform.Square(t, waveform.Duty(duty))`                                       |
| `sawtooth(t, width)`                                          | `x, err := waveform.Sawtooth(t, waveform.Duty(width))`                                    |
| `gausspulse(t, fc, retquad=True, retenv=True)`                | `p, err := waveform.GaussPulse(t, fc)`, then `p.InPhase`, `p.Quadrature` and `p.Envelope` |
| `gausspulse(t, fc, bw, bwr)`                                  | `waveform.GaussPulse(t, fc, waveform.Bandwidth(bw), waveform.BandwidthLevel(bwr))`        |
| `gausspulse('cutoff', fc, tpr=tpr)`                           | `tc, err := waveform.GaussPulseCutoff(fc, waveform.CutoffLevel(tpr))`                     |
| `unit_impulse(n, idx)`                                        | `x, err := waveform.UnitImpulse(n, idx)`                                                  |
| `unit_impulse(n, 'mid')`                                      | `waveform.UnitImpulse(n, n/2)`                                                            |
| `numpy.sinc(x)`                                               | `y := waveform.Sinc(x)`                                                                   |
| `scipy.special.diric(x, n)`                                   | `y, err := waveform.Diric(x, n)`                                                          |

### Differences to note:

- The phase of `Chirp`, `SweepPoly` and `Tone` keeps its accuracy however long the signal,
  where `chirp` is 1.8e-10 off over ten seconds of audio, and `numpy.cos(2*numpy.pi*f*t)` 2.9e-7 at t = 10^6 s.
- `Sinc` and `Diric` reduce their arguments exactly,
  where `numpy.sinc` is 3.5e-10 off near x = 10^6, and `diric` up to 2.4e-9 near its peaks.
- `GaussPulse` returns its three parts together, in place of `retquad` and `retenv`,
  and takes `fc` with no default, where `gausspulse` defaults to 1000 Hz.
- A `Duty` outside 0 to 1 is an error, where `square` and `sawtooth` return NaN.
- `GaussPulse` and `Sinc` give 0 at an infinite time, their limit, where SciPy and NumPy give NaN.
- `Sawtooth` with `Duty(1)` gives 1 for a tiny negative t, the end of the ramp, where `sawtooth` gives NaN.
- `UnitImpulse` takes its index from the start, so a negative `idx` isn't supported.
- `chirp`'s `complex=True` isn't supported.
- `RectPuls`, `TriPuls` and `GMonoPuls` have no SciPy equivalent, see [Coming from MATLAB](matlab.md#waveform).

### Noise

| NumPy                                               | tukey                                                   |
| --------------------------------------------------- | ------------------------------------------------------- |
| `numpy.random.default_rng(seed).standard_normal(n)` | `x, err := waveform.WhiteNoise(n, waveform.Seed(seed))` |

#### Differences to note:

- The same seed gives different samples to NumPy's, as the generators differ.
- SciPy has no coloured noise, so `ColouredNoise`, `PinkNoise`, `BrownNoise`, `BlueNoise` and `VioletNoise` have no equivalent,
  see [Coming from MATLAB](matlab.md#noise) for MATLAB's.

## dsp

### Filter design

| SciPy                                   | tukey                                                                           |
| --------------------------------------- | ------------------------------------------------------------------------------- |
| `butter(n, Wn, output='zpk')`           | `f, err := dsp.Butter(n, dsp.Lowpass(Wn))`, then `f.Zeros`, `f.Poles`, `f.Gain` |
| `butter(n, Wn)`                         | `f, err := dsp.Butter(n, dsp.Lowpass(Wn))`, then `b, a, err := f.BA()`          |
| `butter(n, Wn, output='sos')`           | `f, err := dsp.Butter(n, dsp.Lowpass(Wn))`, then `sos, err := f.SOS()`          |
| `butter(n, Wn, btype='highpass')`       | `dsp.Butter(n, dsp.Highpass(Wn))`                                               |
| `butter(n, [W1, W2], btype='bandpass')` | `dsp.Butter(n, dsp.Bandpass(W1, W2))`                                           |
| `butter(n, [W1, W2], btype='bandstop')` | `dsp.Butter(n, dsp.Bandstop(W1, W2))`                                           |
| `butter(n, f, fs=fs)`                   | `wn, err := dsp.HzToNyquist(f, fs)`, then `dsp.Butter(n, dsp.Lowpass(wn))`      |
| `cheby1(n, rp, Wn)`                     | `dsp.Cheby1(n, rp, dsp.Lowpass(Wn))`                                            |
| `cheby2(n, rs, Wn)`                     | `dsp.Cheby2(n, rs, dsp.Lowpass(Wn))`                                            |
| `ellip(n, rp, rs, Wn)`                  | `dsp.Ellip(n, rp, rs, dsp.Lowpass(Wn))`                                         |
| `bessel(n, Wn)`                         | `dsp.Bessel(n, dsp.Lowpass(Wn), dsp.BesselNormPhase())`                         |
| `bessel(n, Wn, norm='mag')`             | `dsp.Bessel(n, dsp.Lowpass(Wn))`                                                |
| `buttord(wp, ws, gpass, gstop)`         | `n, wn, err := dsp.ButterOrd(dsp.Lowpass(wp), dsp.Lowpass(ws), gpass, gstop)`   |
| `cheb1ord`, `cheb2ord`, `ellipord`      | `dsp.Cheby1Ord`, `dsp.Cheby2Ord`, `dsp.EllipOrd`, the same way                  |
| `iirnotch(w0, Q)`                       | `f, err := dsp.IIRNotch(w0, Q)`                                                 |
| `iirpeak(w0, Q)`                        | `f, err := dsp.IIRPeak(w0, Q)`                                                  |
| `firwin(n, Wn, window='hamming')`       | `w, err := window.Hamming(n)`, then `h, err := dsp.FIRWin(w, dsp.Lowpass(Wn))`  |
| `firwin(n, Wn, pass_zero=False)`        | `dsp.FIRWin(w, dsp.Highpass(Wn))`                                               |
| `firwin(n, Wn, scale=False)`            | `dsp.FIRWin(w, dsp.Lowpass(Wn), dsp.FIRNoScale())`                              |
| `zpk2tf(z, p, k)`                       | `b, a, err := f.BA()`                                                           |
| `zpk2sos(z, p, k)`                      | `sos, err := f.SOS()`                                                           |
| `tf2zpk(b, a)`                          | `f, err := dsp.ZPKFromBA(b, a)`, then `f.Zeros`, `f.Poles`, `f.Gain`            |
| `tf2sos(b, a)`                          | `f, err := dsp.ZPKFromBA(b, a)`, then `sos, err := f.SOS()`                     |
| `sos2zpk(sos)`                          | `f, err := sos.ZPK()`                                                           |
| `sos2tf(sos)`                           | `b, a, err := sos.BA()`                                                         |
| `bilinear(b, a, fs)`                    | `bz, az, err := dsp.Bilinear(b, a, fs)`                                         |

#### Differences to note:

- `Bessel`'s band edge is the -3 dB point by default, the same as `Butter`'s,
  where SciPy's default is `norm='phase'`, pass `BesselNormPhase()` as an option to match this.
- `iirnotch` and `iirpeak` return `(b, a)`, where tukey returns zeros, poles and gain, so call `BA()`.
  `IIRPeak`'s gain is exact, where `iirpeak` is 6.1e-13 off for a narrow bandwidth.
- `FIRWin` takes the window itself, whose length is the number of taps, where `firwin` takes the number and a window name.
  A highpass or bandstop needs an odd number of taps.
- The order selections' bandstop edges are exact, where SciPy's come from a numerical minimiser, good to about 1e-5.
- Analog designs, `analog=True`, aren't supported, but `Bilinear` converts an analog (b, a) from elsewhere to digital.
- `Bilinear` keeps every value of b, where `bilinear` drops leading ones of 1e-14 or less.
  `fs` has no default, where `bilinear`'s is 1.
- `ZPKFromBA` gives the exact roots of b and a, where `tf2zpk` loses digits where roots are crowded or repeated,
  and drops leading values of b of 1e-14 or less.
  It takes longer, a millisecond or two at order 8 and a few tenths of a second at order 100.
- `ZPKFromBA` pads the shorter of b and a with zeros at its end, as both are in powers of z^-1, where `tf2zpk` doesn't.
  It returns an error for a `b[0]` of 0, which is a delay.
- `sos.ZPK()` and `sos.BA()` leave out the zero and pole at 0 that a first-order section adds, as they cancel,
  so a 3rd-order filter gives 3 zeros, 3 poles and 4 coefficients, where `sos2zpk` and `sos2tf` give 4, 4 and 5.
- `sos.ZPK()` keeps every zero, where `sos2zpk` moves them to 0 in a section whose `b0` is 1e-14 or less.
  It returns an error for a `b0` of 0, which is a delay.
- `sos.BA()` keeps a delay, where `sos2tf` drops it.

### Filtering and response

| SciPy                               | tukey                                                              |
| ----------------------------------- | ------------------------------------------------------------------ |
| `lfilter(b, a, x)`                  | `y, err := dsp.Filter(b, a, x)`                                    |
| `lfilter(b, a, x, zi=zi)`           | `y, zf, err := dsp.FilterState(b, a, x, zi)`                       |
| `lfilter_zi(b, a)`                  | `zi, err := dsp.FilterZi(b, a)`                                    |
| `sosfilt(sos, x)`                   | `y, err := dsp.SOSFilter(sos, x)`                                  |
| `sosfilt(sos, x, zi=zi)`            | `y, zf, err := dsp.SOSFilterState(sos, x, zi)`                     |
| `sosfilt_zi(sos)`                   | `zi, err := dsp.SOSFilterZi(sos)`                                  |
| `filtfilt(b, a, x)`                 | `y, err := dsp.FiltFilt(b, a, x)`                                  |
| `filtfilt(b, a, x, padtype='even')` | `dsp.FiltFilt(b, a, x, dsp.PaddingEven())`                         |
| `filtfilt(b, a, x, padlen=n)`       | `dsp.FiltFilt(b, a, x, dsp.PadLen(n))`                             |
| `sosfiltfilt(sos, x)`               | `y, err := dsp.SOSFiltFilt(sos, x)`                                |
| `freqz(b, a, worN=n)`               | `w, h, err := dsp.Freqz(b, a, n)`                                  |
| `freqz(b, a, worN=n, fs=fs)`        | `dsp.Freqz(b, a, n)`, then `f, err := dsp.RadPerSampleToHz(w, fs)` |
| `freqz_sos(sos, worN=n)`            | `w, h, err := dsp.SOSFreqz(sos, n)`                                |
| `group_delay((b, a), w=n)`          | `w, gd, err := dsp.GroupDelay(b, a, n)`                            |

#### Differences to note:

- `filtfilt`'s `method='gust'` isn't supported.
- `GroupDelay` is exact, including the limit at a zero on the unit circle, where `group_delay` gives 0 there.

### Signals

| SciPy or NumPy                                              | tukey                                                             |
| ----------------------------------------------------------- | ----------------------------------------------------------------- |
| `detrend(x)`                                                | `y := dsp.Detrend(x, dsp.DetrendLinear())`                        |
| `detrend(x, type='constant')`                               | `y := dsp.Detrend(x, dsp.DetrendConstant())`                      |
| `interp1d(x, y, bounds_error=False)(xi)`                    | `yi, err := dsp.Interp1(x, y, xi)`                                |
| `interp1d(x, y, kind='previous', bounds_error=False)(xi)`   | `dsp.Interp1(x, y, xi, dsp.InterpolatePrevious())`                |
| `interp1d(x, y, kind='next', bounds_error=False)(xi)`       | `dsp.Interp1(x, y, xi, dsp.InterpolateNext())`                    |
| `interp1d(x, y, kind='nearest-up', bounds_error=False)(xi)` | `dsp.Interp1(x, y, xi, dsp.InterpolateNearest())`                 |
| `PchipInterpolator(x, y, extrapolate=False)(xi)`            | `dsp.Interp1(x, y, xi, dsp.InterpolatePCHIP())`                   |
| `CubicSpline(x, y, extrapolate=False)(xi)`                  | `dsp.Interp1(x, y, xi, dsp.InterpolateSpline())`                  |
| `Akima1DInterpolator(x, y, method='makima')(xi)`            | `dsp.Interp1(x, y, xi, dsp.InterpolateMakima())`                  |
| `extrapolate=True` for any of those three                   | `dsp.ExtrapolateCurve()`                                          |
| `interp1d(x, y, fill_value='extrapolate')(xi)`              | `dsp.Interp1(x, y, xi, dsp.ExtrapolateLinear())`                  |
| `interp1d(x, y, bounds_error=False, fill_value=v)(xi)`      | `dsp.Interp1(x, y, xi, dsp.ExtrapolateConstant(v))`               |
| `numpy.interp(xi, x, y)`                                    | `dsp.Interp1(x, y, xi, dsp.ExtrapolateNearest())`                 |
| `scipy.ndimage.uniform_filter1d(x, n)`                      | `y, err := dsp.MovMean(x, n)`                                     |
| `scipy.ndimage.maximum_filter1d(x, n)`                      | `y, err := dsp.MovMax(x, n)`                                      |
| `scipy.ndimage.minimum_filter1d(x, n)`                      | `y, err := dsp.MovMin(x, n)`                                      |
| `medfilt(x, n)`                                             | `y, err := dsp.MedFilt(x, n, dsp.MedFiltZeroPad())`               |
| `savgol_filter(x, n, polyorder)`                            | `y, err := dsp.SavGolFilter(x, n, polyorder)`                     |
| `savgol_filter(x, n, polyorder, deriv=d, delta=dx)`         | `dsp.SavGolFilter(x, n, polyorder, dsp.SavGolDeriv(d, dx))`       |
| `convolve(a, v)`                                            | `c, err := dsp.Convolve(a, v)`                                    |
| `convolve(a, v, mode='same')`                               | `dsp.Convolve(a, v, dsp.ConvolveSame())`                          |
| `convolve(a, v, method='direct')`                           | `dsp.Convolve(a, v, dsp.ConvolveDirect())`                        |
| `fftconvolve(a, v)`                                         | `dsp.Convolve(a, v, dsp.ConvolveFFT())`                           |
| `correlate(a, v)`, `correlation_lags(len(a), len(v))`       | `c, err := dsp.Correlate(a, v)`, then `c.Values` and `c.Lags`     |
| `find_peaks(x)`                                             | `peaks, err := dsp.FindPeaks(x)`                                  |
| `find_peaks(x, height=h, threshold=t)`                      | `dsp.FindPeaks(x, dsp.MinPeakHeight(h), dsp.PeakThreshold(t))`    |
| `find_peaks(x, distance=d)`                                 | `dsp.FindPeaks(x, dsp.MinPeakDistance(d))`                        |
| `find_peaks(x, prominence=p, width=w)`                      | `dsp.FindPeaks(x, dsp.MinPeakProminence(p), dsp.MinPeakWidth(w))` |
| `peak_prominences(x, peaks)`                                | `dsp.PeakProminences(x, peaks)`                                   |
| `peak_widths(x, peaks, rel_height=r)`                       | `dsp.PeakWidths(x, peaks, r)`                                     |
| `hilbert(x)`                                                | `y := dsp.Hilbert(x)`                                             |
| `envelope(x)`                                               | `up, lo, err := dsp.Envelope(x, dsp.EnvelopeAnalytic())`          |
| `numpy.unwrap(phase)`                                       | `unwrapped, err := dsp.Unwrap(phase)`                             |
| `numpy.unwrap(phase, discont=d, period=p)`                  | `dsp.Unwrap(phase, dsp.UnwrapThreshold(d), dsp.UnwrapPeriod(p))`  |

#### Differences to note:

- `MedFilt` truncates its window at the ends by default, where `medfilt` pads with zeros, `MedFiltZeroPad()`.
  A window holding NaN gives NaN, where `medfilt`'s result depends on how NaN sorts.
- `SavGolFilter` is exact at any degree, where `savgol_filter` loses digits for long windows and high degrees.
  Only `mode='interp'`, SciPy's default, is supported.
- `Interp1` gives NaN outside x's range by default, where `interp1d` raises an error unless given `bounds_error=False`.
  The choice inside the range and the choice outside it are separate options, so any two can be combined.
  `PchipInterpolator` and `CubicSpline` continue the curve outside the range by default, and `Akima1DInterpolator` gives NaN.
- `InterpolateSpline` always has not-a-knot ends, `CubicSpline`'s default, and `bc_type` isn't supported.
- `InterpolateMakima` follows the published formula throughout,
  where `Akima1DInterpolator` uses a plain average where the slopes are below about 1e-9 of the largest.
- `InterpolateNearest` takes the later sample when halfway, the same as `kind='nearest-up'`, where `kind='nearest'` takes the earlier one.
- `MovMean`, `MovMax` and `MovMin` shorten the window at the ends of the signal, where `scipy.ndimage` extends the signal.
  A NaN or a very large sample affects only the windows that hold it,
  where `uniform_filter1d` keeps a running sum, which carries a NaN, or a large sample's rounding error, to the end of the signal.
  `MovOmitNaN()` leaves NaN out.
- `Correlate` returns the lags with the values.
  For `mode='same'` with an odd `len(a)` and an even `len(v)`, `correlation_lags` labels every lag one high, and tukey doesn't.
- `FindPeaks` takes a minimum for each limit, where `find_peaks` also takes a `(min, max)` range.
  It returns each peak's index and height.
  `wlen`, `rel_height` and `plateau_size` aren't supported.
- `Envelope` keeps the Nyquist bin, which `scipy.signal.envelope` drops, and adds an RMS envelope, `EnvelopeRMS(n)`,
  and one through the peaks and troughs, `EnvelopePeak(n)`.
- `Unwrap` compares the samples either side of a NaN, where `numpy.unwrap` gives NaN for every sample after one.
  Its error doesn't grow with the length, where `numpy.unwrap`'s does.
  [Accuracy](accuracy.md#where-scipy-is-off) has the figures.

### Resampling

| SciPy                                               | tukey                                                      |
| --------------------------------------------------- | ---------------------------------------------------------- |
| `upfirdn(h, x, up, down)`                           | `y, err := dsp.UpFirDn(h, x, up, down)`                    |
| `resample_poly(x, up, down)`                        | `y, err := dsp.ResamplePoly(x, up, down)`                  |
| `resample_poly(x, up, down, window=('kaiser', b))`  | `dsp.ResamplePoly(x, up, down, dsp.ResampleKaiser(10, b))` |
| `resample_poly(x, up, down, window=h)`              | `dsp.ResamplePoly(x, up, down, dsp.ResampleFilter(h))`     |
| `resample_poly(x, up, down, padtype='antireflect')` | `dsp.ResamplePoly(x, up, down, dsp.ResamplePaddingOdd())`  |
| `decimate(x, q)`                                    | `y, err := dsp.Decimate(x, q)`                             |
| `decimate(x, q, n)`                                 | `dsp.Decimate(x, q, dsp.DecimateOrder(n))`                 |
| `decimate(x, q, ftype='fir')`                       | `dsp.Decimate(x, q, dsp.DecimateFIR())`                    |
| `resample(x, num)`                                  | `y, err := dsp.Resample(x, num)`                           |

#### Differences to note:

- `ResampleKaiser`'s first argument is the half-length factor, which `resample_poly` fixes at 10.
  For a window other than Kaiser, design the filter with `FIRWin` and pass it to `ResampleFilter`.
- `ResamplePoly` pads with zeros, `padtype='constant'`, or by odd reflection, `ResamplePaddingOdd()`.
  The other `padtype`s aren't supported yet, and `UpFirDn` has no `mode`.
- `UpFirDn` of an empty `x` is empty, where `upfirdn` gives `ceil((len(h) - up) / down)` zeros.
- `Decimate` with a `q` of 1 returns a copy of `x`, where `decimate` still filters it.
  `DecimatePaddingOdd()` extends `x` by odd reflection in the FIR mode, which `decimate` doesn't have.
  `zero_phase=False` and a `dlti` filter aren't supported.
- `Resample` with `n` equal to `len(x)` returns `x` exactly, where `resample` gives it back to within rounding.
  An empty `x` is an error, and `t`, `window` and `domain` aren't supported.

### Spectral analysis

| SciPy                                                                               | tukey                                                               |
| ----------------------------------------------------------------------------------- | ------------------------------------------------------------------- |
| `stft(x, fs, window=w, nperseg=len(w), boundary=None, padded=False, detrend=False)` | `tf, err := dsp.STFT(x, fs, w)`, which isn't divided by `sum(w)`    |
| `spectrogram(x, fs, window=w, nperseg=len(w), detrend=False)`                       | `tf, err := dsp.Spectrogram(x, fs, w)`                              |
| `welch(x, fs, window=w, nperseg=len(w), detrend=False)`                             | `psd, err := dsp.Welch(x, fs, w)`                                   |
| `welch(x, fs, ...)`, with its default `detrend='constant'`                          | `dsp.Welch(x, fs, w, dsp.SegmentDetrend(dsp.DetrendConstant()))`    |
| `periodogram(x, fs, window=w, detrend=False)`                                       | `psd, err := dsp.Periodogram(x, fs, w)`                             |
| `noverlap=n`, `nfft=n`                                                              | `dsp.Overlap(n)`, `dsp.NFFT(n)`                                     |
| `scaling='spectrum'`                                                                | `dsp.ScalingSpectrum()`                                             |
| `average='median'`                                                                  | `dsp.AverageMedian()`                                               |
| `return_onesided=False`                                                             | `dsp.TwoSided()`                                                    |
| `istft(Zxx, fs, window=w, nperseg=len(w), boundary=False)`                          | `x, err := dsp.ISTFT(tf, fs, w)`, with `tf` not divided by `sum(w)` |
| `csd(x, y, fs, window=w, nperseg=len(w), detrend=False)`                            | `f, pxy, err := dsp.CSD(x, y, fs, w)`                               |
| `coherence(x, y, fs, window=w, nperseg=len(w), detrend=False)`                      | `f, cxy, err := dsp.Coherence(x, y, fs, w)`                         |
| `lombscargle(t, x - x.mean(), 2*pi*f) * 2/n`                                        | `psd, err := dsp.LombScargle(x, t, f, dsp.ScalingSpectrum())`       |
| `lombscargle(t, x - x.mean(), 2*pi*f, normalize=True)`                              | `psd, err := dsp.LombScargle(x, t, f, dsp.ScalingNormalized())`     |
| `floating_mean=True`                                                                | `dsp.FittedMean()`                                                  |
| `zoom_fft(x, [f1, f2], m, fs=fs)`                                                   | `f, values, err := dsp.ZoomFFT(x, fs, f1, f2, m)`                   |
| `czt(x, m, w, a)`                                                                   | `values, err := dsp.CZT(x, m, w, a)`                                |

#### Differences to note:

- There's no default window or segment length, where SciPy defaults to a 256-sample Hann window.
  Pass the window, its length is the segment length.
- There's no detrending by default, where `welch`, `spectrogram`, `periodogram`, `csd` and `coherence` subtract each segment's mean.
- `STFT` isn't divided by the window's sum, so multiply SciPy's `stft` by `sum(w)` to compare.
  It doesn't pad the signal, so a partial last segment is dropped.
- `Values` are `[segment][frequency]`, the transpose of SciPy's.
- `ISTFT` takes what `STFT` gives, so divide neither by the window's sum.
  A window and overlap that leave gaps between segments are an error, `ErrNotInvertible`, where `istft` warns.
- `LombScargle` takes the samples first and then their times, with frequencies in Hz, where `lombscargle` takes rad/s.
  It subtracts the mean itself, and gives a power density by default, which `lombscargle` doesn't have.
  `weights` aren't supported.
- `ZoomFFT` and `CZT` always need `m`, where SciPy defaults to `len(x)`, and `ZoomFFT` has no `endpoint`.
- `ZoomFFT` stays accurate at any length, where the error of `zoom_fft` grows.
- `CZT` sums a spiral directly unless it's slight, which takes longer but is accurate, where `czt` can be wrong by any amount.
  [Accuracy](accuracy.md#where-scipy-is-off) has the figures.

### Reductions and calculus

| NumPy or SciPy                              | tukey                                         |
| ------------------------------------------- | --------------------------------------------- |
| `numpy.sum(x)`                              | `s := dsp.Sum(x)`                             |
| `numpy.mean(x)`                             | `m, err := dsp.Mean(x)`                       |
| `scipy.stats.trim_mean(x, proportion)`      | `m, err := dsp.TrimMean(x, proportion)`       |
| `numpy.sqrt(numpy.mean(x**2))`              | `r, err := dsp.RMS(x)`                        |
| `numpy.percentile(x, p)`                    | `v, err := dsp.Percentile(x, p)`              |
| `numpy.percentile(x, p, method='hazen')`    | `dsp.Percentile(x, p, dsp.PercentileHazen())` |
| `numpy.diff(x)`                             | `d := dsp.Diff(x)`                            |
| `numpy.gradient(x, dx)`                     | `g, err := dsp.Grad(x, dx)`                   |
| `numpy.cumsum(x)`                           | `s := dsp.CumSum(x)`                          |
| `trapezoid(y, dx=dx)`                       | `q, err := dsp.Trapz(y, dx)`                  |
| `cumulative_trapezoid(y, dx=dx, initial=0)` | `q, err := dsp.CumTrapz(y, dx)`               |

#### Differences to note:

- Sums are compensated, so they're exact on cases where NumPy's pairwise sum rounds.
- `Mean`, `TrimMean`, `RMS` and `Percentile` of an empty signal return an error.
- `TrimMean` returns an error if it would cut every value, where `trim_mean` gives NaN.
- `CumTrapz` starts at 0, the same as `cumulative_trapezoid(..., initial=0)`.
