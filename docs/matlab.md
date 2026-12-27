<a href="../README.md"><img src="../images/logo.svg" alt="tukey" width="120" align="right"></a>

# Coming from MATLAB

How to port existing applications from MATLAB or how to use tukey for engineers familiar with matlab.
Some functions require the following add-ons:

- DSP System Toolbox
- Signal Processing Toolbox
- Statistics and Machine Learning Toolbox

## Packages

tukey is four packages, each usable on its own:

| Package          | For                                                                                     | MATLAB                                                        |
| ---------------- | --------------------------------------------------------------------------------------- | ------------------------------------------------------------- |
| `tukey/fft`      | [Fourier transforms](#fft)                                                              | `fft`, `ifft` and their helpers                               |
| `tukey/window`   | [window functions](#window)                                                             | `hann`, `kaiser` and the other windows                        |
| `tukey/waveform` | [test signals](#waveform)                                                               | `chirp`, `square`, `gauspuls`, `sinc`, noise etc.             |
| `tukey/dsp`      | [filter design, filtering, signals, resampling, spectral analysis and reductions](#dsp) | `butter`, `filtfilt`, `findpeaks`, `resample`, `pwelch`, etc. |

## The basics

- Filter design takes a band, `dsp.Lowpass(Wn)`, `dsp.Highpass(Wn)`, `dsp.Bandpass(W1, W2)` or `dsp.Bandstop(W1, W2)`,
  rather than a type string, and returns in zeros, poles and gain (ZPK) form.
  Call `BA()` for `[b, a]` form or `SOS()` for sections.
- Frequencies for a design are fractions of Nyquist, the same as MATLAB's `Wn`.
  `dsp.HzToNyquist(f, fs)` converts from Hz.
- Every function that can fail returns an error, (standard Go functionality).
- Indices are 0-based, so `findpeaks`' `locs` and `findsignal`'s `istart` are one less in tukey.
- Functions take vectors, as `[]float64`, not matrices, so work a matrix column by column.
- Where MATLAB and SciPy differ, tukey follows SciPy by default, and an option gives MATLAB's behaviour.
  The tables below include those options.

See [Accuracy](accuracy.md) for output accuracy comparison against each function.

## fft

| MATLAB                 | tukey                         |
| ---------------------- | ----------------------------- |
| `fft(x)`               | `fft.Forward(x)`              |
| `fft(x, n)`            | `fft.Forward(x, fft.N(n))`    |
| `ifft(X)`              | `fft.Inverse(X)`              |
| `fft(x)`, first half   | `fft.ForwardReal(x)`          |
| `ifft(X, 'symmetric')` | `fft.InverseReal(X, n)`       |
| `(0:n-1)*fs/n`         | `f, err := fft.Freq(n, 1/fs)` |
| `fftshift(X)`          | `fft.Shift(X)`                |
| `ifftshift(X)`         | `fft.InverseShift(X)`         |

### Differences to note:

- `fft.Freq` lists the upper half of the bins as negative frequencies, where `(0:n-1)*fs/n` lists them above Nyquist.
- `fft.InverseReal` needs its length, as n/2 + 1 bins come from both an even and an odd length.

## window

Most windows have the same name.
`window.Periodic()` option is MATLAB's `'periodic'`.

| MATLAB                    | tukey                                                 |
| ------------------------- | ----------------------------------------------------- |
| `hann(n, 'periodic')`     | `window.Hann(n, window.Periodic())`                   |
| `rectwin(n)`              | `window.Boxcar(n)`                                    |
| `nuttallwin(n)`           | `window.Nuttall(n)`                                   |
| `flattopwin(n)`           | `window.FlatTop(n)`                                   |
| `tukeywin(n, r)`          | `window.Tukey(n, r)`                                  |
| `gausswin(n, alpha)`      | `window.Gaussian(n, (n-1)/(2*alpha))`                 |
| `taylorwin(n, nbar, sll)` | `window.Taylor(n, nbar, -sll, window.Unnormalised())` |
| `hanning(n)`              | `window.Hann(n + 2)`, less its first and last sample  |

### Differences to note:

- `gausswin` takes the reciprocal of a width relative to half the window, where `window.Gaussian` takes the standard deviation in samples.
- `taylorwin` takes its sidelobe level as negative dB and doesn't normalise, so pass `-sll` and `window.Unnormalised()`.
- `hanning` is the Hann window without its zero ends.
- At n = 1 every window is `[1]`, where `taylorwin` evaluates its formula.

## waveform

Each waveform takes the sample times `t`, the same as MATLAB, and `waveform.Timebase` builds them.

| MATLAB                                      | tukey                                                                                                                                           |
| ------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------- |
| `t = (0:n-1)/fs`                            | `t, err := waveform.Timebase(n, fs)`                                                                                                            |
| `y = chirp(t, f0, t1, f1)`                  | `x, err := waveform.Chirp(t, f0, t1, f1)`                                                                                                       |
| `chirp(t, f0, t1, f1, 'quadratic')`         | `waveform.Chirp(t, f0, t1, f1, waveform.Quadratic())`                                                                                           |
| `chirp(t, f0, t1, f1, 'logarithmic')`       | `waveform.Chirp(t, f0, t1, f1, waveform.Logarithmic())`                                                                                         |
| `chirp(t, f0, t1, f1, method, phi)`         | `waveform.Chirp(t, f0, t1, f1, method, waveform.Phase(phi))`                                                                                    |
| `cos(2*pi*f*t)`                             | `x, err := waveform.Tone(t, f)`                                                                                                                 |
| `y = square(t, duty)`                       | `x, err := waveform.Square(t, waveform.Duty(duty/100))`                                                                                         |
| `y = sawtooth(t, width)`                    | `x, err := waveform.Sawtooth(t, waveform.Duty(width))`                                                                                          |
| `[yi, yq, ye] = gauspuls(t, fc, bw, bwr)`   | `p, err := waveform.GaussPulse(t, fc, waveform.Bandwidth(bw), waveform.BandwidthLevel(bwr))`, then `p.InPhase`, `p.Quadrature` and `p.Envelope` |
| `tc = gauspuls('cutoff', fc, bw, bwr, tpr)` | `tc, err := waveform.GaussPulseCutoff(fc, waveform.Bandwidth(bw), waveform.BandwidthLevel(bwr), waveform.CutoffLevel(tpr))`                     |
| `y = rectpuls(t, w)`                        | `x, err := waveform.RectPuls(t, waveform.Width(w))`                                                                                             |
| `y = tripuls(t, w, s)`                      | `x, err := waveform.TriPuls(t, waveform.Width(w), waveform.Skew(s))`                                                                            |
| `y = gmonopuls(t, fc)`                      | `x, err := waveform.GMonoPuls(t, fc)`                                                                                                           |
| `y = sinc(x)`                               | `y := waveform.Sinc(x)`                                                                                                                         |
| `y = diric(x, n)`                           | `y, err := waveform.Diric(x, n)`                                                                                                                |

### Differences to note:

- `Duty` is a fraction of the period, where `square` takes a percentage, so `square(t, 25)` is `Duty(0.25)`.
- The phase of `Chirp` and `Tone` retains accuracy however long the signal,
  where `chirp` is 1.3e-10 off over ten seconds of audio, and `cos(2*pi*f*t)` 2.9e-7 at t = 10^6 s.
- `Sinc` and `Diric` reduce their arguments exactly,
  so `Sinc` is exactly 0 at the integers, where `sinc` gives up to 7.1e-17, and `diric` is up to 1.2e-7 off near x = 10^6.
- `RectPuls`'s edges are exact, -w/2 ≤ t < w/2, where `rectpuls`'s sit an ULP to the left.
- `GaussPulse` and `GMonoPuls` take `fc` with no default, where MATLAB defaults to 1 kHz.
- `GaussPulse`, `GMonoPuls` and `Sinc` give 0 at an infinite time, their limit, where MATLAB gives NaN.
- `chirp`'s `'quadratic'` with its other shape, `'convex'` for an up sweep, isn't supported,
  as it depends on how `t` is laid out.
- `gmonopuls('cutoff', fc)` isn't supported, as it's 1/(π·fc), the time between the pulse's two peaks.
- `UnitImpulse(n, i)` has no MATLAB function, it's `[zeros(1, i), 1, zeros(1, n-i-1)]` with a 0-based `i`.
- `Hyperbolic()`, `VertexAtT1()` and `SweepPoly` give sweeps that `chirp` doesn't have.

### Noise

The noise functions take a length `n` rather than sample times.
`dsp.ColoredNoise` is a System object, so each row below is its constructor, then `x = cn()` for the samples.

| MATLAB                                                                                | tukey                                                                  |
| ------------------------------------------------------------------------------------- | ---------------------------------------------------------------------- |
| `x = randn(n, 1)`                                                                     | `x, err := waveform.WhiteNoise(n)`                                     |
| `cn = dsp.ColoredNoise('Color', 'white', 'SamplesPerFrame', n)`                       | `x, err := waveform.WhiteNoise(n)`                                     |
| `cn = dsp.ColoredNoise('Color', 'pink', 'SamplesPerFrame', n)`                        | `x, err := waveform.PinkNoise(n)`                                      |
| `cn = dsp.ColoredNoise('Color', 'brown', 'SamplesPerFrame', n)`                       | `x, err := waveform.BrownNoise(n)`                                     |
| `cn = dsp.ColoredNoise('Color', 'blue', 'SamplesPerFrame', n)`                        | `x, err := waveform.BlueNoise(n, waveform.KasdinTaps(256))`            |
| `cn = dsp.ColoredNoise('Color', 'purple', 'SamplesPerFrame', n)`                      | `x, err := waveform.VioletNoise(n, waveform.KasdinTaps(256))`          |
| `dsp.ColoredNoise('Color', 'custom', 'InverseFrequencyPower', alpha, ...)`, alpha > 0 | `x, err := waveform.ColouredNoise(n, alpha, waveform.KasdinTaps(64))`  |
| `dsp.ColoredNoise('Color', 'custom', 'InverseFrequencyPower', alpha, ...)`, alpha < 0 | `x, err := waveform.ColouredNoise(n, alpha, waveform.KasdinTaps(256))` |
| `..., 'RandomStream', 'mt19937ar with seed', 'Seed', s`                               | `waveform.Seed(s)`                                                     |

#### Differences to note:

- Each call returns the whole signal, where `dsp.ColoredNoise` returns a frame per call and carries its filter's state between frames.
  Ask for the total length at once.
- tukey's default is Kasdin's filter at full length, so the spectrum keeps its slope down to the lowest frequency.
  `dsp.ColoredNoise` truncates the filter to 64 coefficients for an alpha above 0 and 256 below,
  so its spectrum departs from 1/f^alpha below about fs/64 or fs/256.
  `KasdinTaps(64)` and `KasdinTaps(256)` truncate it the same way.
- `'pink'` and `'brown'` use MATLAB's own filters rather than Kasdin's,
  which sit 11% and 21% above tukey's level at fs/6, so there's no option that matches them exactly.
- Both scale the noise the same way, from white noise of variance 1, with no normalisation.
- The same seed gives different samples to MATLAB's, as the generators differ.
- `VioletNoise` is MATLAB's `'purple'`.
- There's no default colour, where `dsp.ColoredNoise` defaults to pink.
- `'NumChannels'` isn't supported, so call once per channel, with a different `Seed` for each.
- `FFTShaping()` has no MATLAB equivalent.

## dsp

### Filter design

| MATLAB                              | tukey                                                                                              |
| ----------------------------------- | -------------------------------------------------------------------------------------------------- |
| `[b, a] = butter(n, Wn)`            | `f, err := dsp.Butter(n, dsp.Lowpass(Wn))`, then `b, a, err := f.BA()`                             |
| `butter(n, Wn, 'high')`             | `dsp.Butter(n, dsp.Highpass(Wn))`                                                                  |
| `butter(n, [W1 W2])`                | `dsp.Butter(n, dsp.Bandpass(W1, W2))`                                                              |
| `butter(n, [W1 W2], 'stop')`        | `dsp.Butter(n, dsp.Bandstop(W1, W2))`                                                              |
| `[z, p, k] = butter(n, Wn)`         | `f, err := dsp.Butter(n, dsp.Lowpass(Wn))`, then `f.Zeros`, `f.Poles`, `f.Gain`                    |
| `[sos, g] = zp2sos(z, p, k)`        | `sos, err := f.SOS()`, with `g` already in the first section                                       |
| `cheby1(n, Rp, Wn)`                 | `dsp.Cheby1(n, Rp, dsp.Lowpass(Wn))`                                                               |
| `cheby2(n, Rs, Wn)`                 | `dsp.Cheby2(n, Rs, dsp.Lowpass(Wn))`                                                               |
| `ellip(n, Rp, Rs, Wn)`              | `dsp.Ellip(n, Rp, Rs, dsp.Lowpass(Wn))`                                                            |
| `besself(n, Wo)`, then `bilinear`   | `dsp.Bessel(n, dsp.Lowpass(Wn), dsp.BesselNormPhase())`, digital directly                          |
| `[n, Wn] = buttord(Wp, Ws, Rp, Rs)` | `n, wn, err := dsp.ButterOrd(dsp.Lowpass(Wp), dsp.Lowpass(Ws), Rp, Rs, dsp.MatchStopband())`       |
| `cheb1ord(Wp, Ws, Rp, Rs)`          | `dsp.Cheby1Ord(pass, stop, Rp, Rs)`                                                                |
| `cheb2ord(Wp, Ws, Rp, Rs)`          | `dsp.Cheby2Ord(pass, stop, Rp, Rs, dsp.MatchStopband())`                                           |
| `ellipord(Wp, Ws, Rp, Rs)`          | `dsp.EllipOrd(pass, stop, Rp, Rs)`                                                                 |
| `[b, a] = iirnotch(w0, bw)`         | `f, err := dsp.IIRNotch(w0, w0/bw)`                                                                |
| `[b, a] = iirpeak(w0, bw)`          | `f, err := dsp.IIRPeak(w0, w0/bw)`                                                                 |
| `b = fir1(n, Wn)`                   | `w, err := window.Hamming(n + 1)`, then `h, err := dsp.FIRWin(w, dsp.Lowpass(Wn))`                 |
| `b = fir1(n, Wn, w)`                | `h, err := dsp.FIRWin(w, dsp.Lowpass(Wn))`                                                         |
| `[z, p, k] = tf2zpk(b, a)`          | `f, err := dsp.ZPKFromBA(b, a)`, then `f.Zeros`, `f.Poles`, `f.Gain`                               |
| `[sos, g] = tf2sos(b, a)`           | `f, err := dsp.ZPKFromBA(b, a)`, then `sos, err := f.SOS()`, with `g` already in the first section |
| `[z, p, k] = sos2zp(sos)`           | `f, err := sos.ZPK()`                                                                              |
| `[b, a] = sos2tf(sos)`              | `b, a, err := sos.BA()`                                                                            |
| `[bz, az] = bilinear(b, a, fs)`     | `bz, az, err := dsp.Bilinear(b, a, fs)`                                                            |

#### Differences to note:

- `f.SOS()` pairs and orders sections the same as SciPy's `zpk2sos`, with the gain in the first section.
  MATLAB's `zp2sos` gives the same filter in different sections, so compare responses rather than coefficients.
- `Bessel`'s band edge is the -3 dB point by default, the same as `Butter`'s.
  MATLAB has no digital Bessel design, and `besself` is the phase normalisation, `BesselNormPhase()`.
- The order selections meet the passband edge by default.
  MATLAB's `buttord` and `cheb2ord` meet the stopband edge, so pass `MatchStopband()`.
  For a bandstop, MATLAB's `cheb1ord` and `ellipord` return the passband edges unmoved,
  which for `cheb1ord` can miss the stopband specification, where tukey moves them.
  For a bandpass, MATLAB's `cheb2ord` returns both stopband edges, where tukey meets the tighter one.
  The orders always match.
- `IIRNotch` and `IIRPeak` take the quality factor q, where MATLAB takes the bandwidth, w0/q.
- `FIRWin` takes the window itself, whose length is the number of taps, where `fir1` takes the order, one less.
  A highpass or bandstop needs an odd number of taps.
- `Bilinear` takes only (b, a), where `bilinear` also takes zeros, poles and gain, or state space.
  It doesn't prewarp, so there's no equivalent of `bilinear`'s `fp`.
  b can have a higher degree than a, which `bilinear` doesn't allow.
- `ZPKFromBA` gives the exact roots of b and a, where `tf2zpk` loses digits where roots are crowded or repeated.
  It takes longer, a millisecond or two at order 8 and a few hundered at order 100.
  It returns an error for a `b(1)` of 0, which is a delay.
- `sos.ZPK()` and `sos.BA()` leave out zeros and poles at 0 that cancel, such as those a first-order section adds.
  `sos2zp` keeps them if there's more than one section, and `sos2tf` if there's only one.
  `sos.ZPK()` returns an error for a section with a `b0` of 0, which is a delay.
- `sos.ZPK()` and `sos.BA()` take no separate gain, so multiply the first section's b by `g` if there is one.

### Filtering and response

| MATLAB                          | tukey                                                                    |
| ------------------------------- | ------------------------------------------------------------------------ |
| `y = filter(b, a, x)`           | `y, err := dsp.Filter(b, a, x)`                                          |
| `[y, zf] = filter(b, a, x, zi)` | `y, zf, err := dsp.FilterState(b, a, x, zi)`                             |
| `y = sosfilt(sos, x)`           | `y, err := dsp.SOSFilter(sos, x)`                                        |
| `y = filtfilt(b, a, x)`         | `y, err := dsp.FiltFilt(b, a, x, dsp.MATLABPadLen())`                    |
| `y = filtfilt(sos, g, x)`       | `y, err := dsp.SOSFiltFilt(sos, x, dsp.BySection(), dsp.MATLABPadLen())` |
| `[h, w] = freqz(b, a, n)`       | `w, h, err := dsp.Freqz(b, a, n)`                                        |
| `[h, w] = freqz(sos, n)`        | `w, h, err := dsp.SOSFreqz(sos, n)`                                      |
| `[gd, w] = grpdelay(b, a, n)`   | `w, gd, err := dsp.GroupDelay(b, a, n)`                                  |
| `[gd, w] = grpdelay(sos, n)`    | `w, gd, err := dsp.SOSGroupDelay(sos, n)`                                |

#### Differences to note:

- `FiltFilt` extends the signal past each end before filtering, so the filter's start-up transients fall on the extension rather than the signal.

  By default the extension uses the same convention as SciPy, 3 × the number of coefficients, e.g. 15 samples for a 4th-order filter.

  MATLAB instead uses 3 × the filter's order, i.e. 12 samples for the same 4th-order files, to match this use the `MATLABPadLen()` option.

  The two results differ slightly near the ends, and agree elsewhere.
- `SOSFiltFilt` filters the whole cascade forward then backward, the same as SciPy.
  `BySection()` option filters each section in turn, the same as MATLAB.
  They give the same filter, but different edge transients, which for a slow filter reach well into the signal.
- `Freqz` and `GroupDelay` return the frequencies first, then the response.
  `dsp.RadPerSampleToHz(w, fs)` converts the frequencies to Hz.
- `Freqz` with n= 0 returns empty slices, where MATLAB errors.
- `GroupDelay` is exact near poles and zeros crowded against the unit circle, where `grpdelay` loses digits.

### Signals

| MATLAB                                                            | tukey                                                                                            |
| ----------------------------------------------------------------- | ------------------------------------------------------------------------------------------------ |
| `y = detrend(x)`                                                  | `y := dsp.Detrend(x, dsp.DetrendLinear())`                                                       |
| `y = detrend(x, 0)`                                               | `y := dsp.Detrend(x, dsp.DetrendConstant())`                                                     |
| `yi = interp1(x, y, xi)`                                          | `yi, err := dsp.Interp1(x, y, xi)`                                                               |
| `interp1(x, y, xi, 'previous')`                                   | `dsp.Interp1(x, y, xi, dsp.InterpolatePrevious())`                                               |
| `interp1(x, y, xi, 'next')`                                       | `dsp.Interp1(x, y, xi, dsp.InterpolateNext())`                                                   |
| `interp1(x, y, xi, 'nearest')`                                    | `dsp.Interp1(x, y, xi, dsp.InterpolateNearest())`                                                |
| `interp1(x, y, xi, 'pchip')`                                      | `dsp.Interp1(x, y, xi, dsp.InterpolatePCHIP(), dsp.ExtrapolateCurve())`                          |
| `interp1(x, y, xi, 'spline')`                                     | `dsp.Interp1(x, y, xi, dsp.InterpolateSpline(), dsp.ExtrapolateCurve())`                         |
| `interp1(x, y, xi, 'makima')`                                     | `dsp.Interp1(x, y, xi, dsp.InterpolateMakima(), dsp.ExtrapolateCurve())`                         |
| `interp1(x, y, xi, 'spline', NaN)`                                | `dsp.Interp1(x, y, xi, dsp.InterpolateSpline())`                                                 |
| `interp1(x, y, xi, 'linear', 'extrap')`                           | `dsp.Interp1(x, y, xi, dsp.ExtrapolateLinear())`                                                 |
| `interp1(x, y, xi, 'linear', v)`                                  | `dsp.Interp1(x, y, xi, dsp.ExtrapolateConstant(v))`                                              |
| `F = griddedInterpolant(x, y, 'linear', 'nearest')`, then `F(xi)` | `dsp.Interp1(x, y, xi, dsp.ExtrapolateNearest())`                                                |
| `fillmissing(x, 'linear')`                                        | `y := dsp.FillMissing(x, dsp.FillLinear())`                                                      |
| `fillmissing(x, 'constant', v)`                                   | `y := dsp.FillMissing(x, dsp.FillConstant(v))`                                                   |
| `y = movmean(x, n)`                                               | `y, err := dsp.MovMean(x, n)`                                                                    |
| `y = movmax(x, n)`                                                | `y, err := dsp.MovMax(x, n, dsp.MovOmitNaN())`                                                   |
| `y = movmin(x, n)`                                                | `y, err := dsp.MovMin(x, n, dsp.MovOmitNaN())`                                                   |
| `y = medfilt1(x, n)`                                              | `y, err := dsp.MedFilt(x, n, dsp.MedFiltZeroPad())`                                              |
| `y = medfilt1(x, n, 'truncate')`                                  | `y, err := dsp.MedFilt(x, n)`                                                                    |
| `y = sgolayfilt(x, order, n)`                                     | `y, err := dsp.SavGolFilter(x, n, order)`                                                        |
| `c = conv(a, v)`                                                  | `c, err := dsp.Convolve(a, v)`                                                                   |
| `c = conv(a, v, 'same')`                                          | `c, err := dsp.Convolve(a, v, dsp.ConvolveSame())`                                               |
| `[r, lags] = xcorr(a, v)`                                         | `c, err := dsp.Correlate(a, v)`, then `c.Values` and `c.Lags`                                    |
| `[pks, locs] = findpeaks(x)`                                      | `peaks, err := dsp.FindPeaks(x, dsp.MATLABPeaks())`                                              |
| `findpeaks(x, 'MinPeakDistance', d)`                              | `dsp.FindPeaks(x, dsp.MATLABPeaks(), dsp.MinPeakDistance(d+1))`                                  |
| `findpeaks(x, 'MinPeakHeight', h)`                                | `dsp.FindPeaks(x, dsp.MATLABPeaks(), dsp.MinPeakHeight(h))`                                      |
| `findpeaks(x, 'Threshold', t)`                                    | `dsp.FindPeaks(x, dsp.MATLABPeaks(), dsp.PeakThreshold(t))`                                      |
| `findpeaks(x, 'MinPeakProminence', p)`                            | `dsp.FindPeaks(x, dsp.MATLABPeaks(), dsp.MinPeakProminence(p))`                                  |
| `findpeaks(x, 'MinPeakWidth', w)`                                 | `dsp.FindPeaks(x, dsp.MATLABPeaks(), dsp.MinPeakWidth(w))`                                       |
| `[~, ~, w, p] = findpeaks(x)`                                     | `dsp.PeakWidths(x, indices, 0.5)` and `dsp.PeakProminences(x, indices)`                          |
| `y = hilbert(x)`                                                  | `y := dsp.Hilbert(x)`                                                                            |
| `[up, lo] = envelope(x)`                                          | `up, lo, err := dsp.Envelope(x, dsp.EnvelopeAnalytic())`                                         |
| `[up, lo] = envelope(x, n, 'rms')`                                | `up, lo, err := dsp.Envelope(x, dsp.EnvelopeRMS(n))`                                             |
| `[up, lo] = envelope(x, n, 'peak')`                               | `up, lo, err := dsp.Envelope(x, dsp.EnvelopePeak(n+1))`                                          |
| `q = unwrap(p)`                                                   | `unwrapped, err := dsp.Unwrap(p)`                                                                |
| `q = unwrap(p, cutoff)`                                           | `unwrapped, err := dsp.Unwrap(p, dsp.UnwrapThreshold(cutoff))`                                   |
| `[istart, istop, dist] = findsignal(data, signal)`                | `match, err := dsp.FindSignal(data, signal)`, then `match.Start`, `match.Stop`, `match.Distance` |

#### Differences to note:

- `ConvolveSame` starts one output earlier than `conv(a, v, 'same')` for an even-length `v`, the same as SciPy.
- `ConvolveValid` with `v` longer than `a` gives `len(v) - len(a) + 1` outputs, where `conv` gives none.
- `Correlate` gives only the lags where `a` and `v` overlap, where `xcorr` pads the shorter with zeros.
  `xcorr`'s normalisations aren't supported yet.
- `MedFilt` truncates its window at the ends by default, where `medfilt1` pads with zeros, `MedFiltZeroPad()`.
- `SavGolFilter` takes `(x, n, order)`, where `sgolayfilt` takes `(x, order, n)`,
  and `SavGolDeriv` gives derivatives, which `sgolayfilt` doesn't.
- `FindPeaks` follows SciPy's rules unless given `MATLABPeaks()`.
  MATLAB's `'MinPeakDistance', d` keeps peaks more than d apart, so it's `MinPeakDistance(d+1)`.
  `findpeaks` errors for fewer than 3 samples, where tukey returns no peaks.
  `'SortStr'`, `'NPeaks'` and `'WidthReference'` aren't supported yet.
- `Envelope` supports MATLAB's analytic, RMS and peak envelopes, not an FIR Hilbert filter.
  `envelope`'s `'peak'` keeps peaks more than n apart, and `EnvelopePeak(n)` at least n apart, so it's `EnvelopePeak(n+1)`.
  For an n as long as the signal, `envelope` ignores every peak and `EnvelopePeak` keeps the highest.
- `Unwrap` also works in other units, such as degrees with `UnwrapPeriod(360)`, where `unwrap` is always in radians.
- `FindSignal` gives the exact distance of the closest window, where `findsignal` rounds,
  so its perfect matches can be up to 2^-29 rather than 0.
  `SearchFast()` rounds the same way as MATLAB.
  Only `findsignal`'s default options are supported so far.
- `Interp1` needs `x` strictly increasing.
  The choice inside x's range and the choice outside it are separate options, the same as `griddedInterpolant`,
  where `interp1`'s `'extrap'` extrapolates by the method it interpolates by.
  Outside x's range the curves give NaN by default, where `interp1` continues them, `ExtrapolateCurve()`.
  A NaN `y` is an error for a curve, where `interp1` leaves that sample out with a warning.
- `MovMean`, `MovMax` and `MovMin` all give NaN for a window holding a NaN, the same as `movmean`,
  and `MovOmitNaN()` leaves NaN out, which is the default for `movmax` and `movmin`.
  Windows of `[before after]` samples, `'Endpoints'` and `'SamplePoints'` aren't supported.

### Resampling

| MATLAB                               | tukey                                                             |
| ------------------------------------ | ----------------------------------------------------------------- |
| `y = upfirdn(x, h, p, q)`            | `y, err := dsp.UpFirDn(h, x, p, q)`                               |
| `y = resample(x, p, q)`              | `y, err := dsp.ResamplePoly(x, p, q)`                             |
| `resample(x, p, q, n, beta)`         | `dsp.ResamplePoly(x, p, q, dsp.ResampleKaiser(n, beta))`          |
| `resample(x, p, q, b)`               | `dsp.ResamplePoly(x, p, q, dsp.ResampleFilter(h))`, with h as b/p |
| `y = decimate(x, r)`                 | `y, err := dsp.Decimate(x, r, dsp.MATLABDecimate())`              |
| `decimate(x, r, n)`                  | `dsp.Decimate(x, r, dsp.MATLABDecimate(), dsp.DecimateOrder(n))`  |
| `decimate(x, r, 'fir')`              | `dsp.Decimate(x, r, dsp.MATLABDecimate(), dsp.DecimateFIR())`     |
| `y = interpft(x, n)`, n ≥ `numel(x)` | `y, err := dsp.Resample(x, n)`                                    |

#### Differences to note:

- `UpFirDn` takes `h` first, the same as SciPy, where `upfirdn` takes `x` first.
  An empty `x` gives an empty slice, where `upfirdn` errors.
- `ResampleFilter` scales `h` by `p` itself, where `resample(x, p, q, b)` uses `b` as given, so pass `b/p`.
  For an even-length `b`, `resample`'s delay is one upsampled sample longer, so the two are offset.
- `ResamplePaddingOdd()` extends `x` by odd reflection before filtering, which `resample` doesn't have.
- Without `MATLABDecimate()`, `Decimate` follows SciPy.
  It keeps every r-th sample from the first, where `decimate` ends at the last,
  so they keep the same samples only when `numel(x) - 1` is a multiple of r.
  Its FIR filter has 20·r + 1 taps, where `decimate`'s is `fir1(30, 1/r)`,
  and it pads with zeros, where `decimate` extends `x` by odd reflection, `DecimatePaddingOdd()`.
- `Decimate`'s IIR filter runs as second-order sections, where `decimate` uses `[b, a]`,
  which loses digits as r grows, so they differ by about 1e-8 at r = 13.
  Above r = 13, decimate in stages, as `decimate` warns.
- `Resample` low-pass filters when downsampling, where `interpft` picks samples of an interpolation, which aliases,
  so `interpft` is its equivalent only when upsampling.
- `resample`'s non-uniform and timetable forms aren't supported.

### Spectral analysis

| MATLAB                                                                                                      | tukey                                                                                                |
| ----------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------- |
| `[S, F, T] = spectrogram(x, w, noverlap, nfft, fs)`                                                         | `tf, err := dsp.STFT(x, fs, w, dsp.Overlap(noverlap), dsp.NFFT(nfft))`                               |
| `spectrogram(x, w, noverlap, f, fs)`                                                                        | `tf, err := dsp.STFT(x, fs, w, dsp.Overlap(noverlap), dsp.AtFrequencies(f))`                         |
| `[~, F, T, P] = spectrogram(..., 'power')`                                                                  | `tf, err := dsp.Spectrogram(x, fs, w, dsp.Overlap(noverlap), dsp.NFFT(nfft), dsp.ScalingSpectrum())` |
| `[pxx, f] = pwelch(x, w, noverlap, nfft, fs)`                                                               | `psd, err := dsp.Welch(x, fs, w, dsp.Overlap(noverlap), dsp.NFFT(nfft))`                             |
| `[pxx, f] = periodogram(x, w, nfft, fs)`                                                                    | `psd, err := dsp.Periodogram(x, fs, w, dsp.NFFT(nfft))`                                              |
| `x = istft(S, fs, 'Window', w, 'OverlapLength', noverlap, 'FFTLength', nfft, 'FrequencyRange', 'onesided')` | `x, err := dsp.ISTFT(tf, fs, w, dsp.Overlap(noverlap))`                                              |
| `[pxy, f] = cpsd(y, x, w, noverlap, nfft, fs)`                                                              | `f, pxy, err := dsp.CSD(x, y, fs, w, dsp.Overlap(noverlap), dsp.NFFT(nfft))`                         |
| `[cxy, f] = mscohere(x, y, w, noverlap, nfft, fs)`                                                          | `f, cxy, err := dsp.Coherence(x, y, fs, w, dsp.Overlap(noverlap), dsp.NFFT(nfft))`                   |
| `pxx = plomb(x, t, f)`                                                                                      | `psd, err := dsp.LombScargle(x, t, f)`                                                               |
| `plomb(x, t, f, 'power')`                                                                                   | `psd, err := dsp.LombScargle(x, t, f, dsp.ScalingSpectrum())`                                        |
| `plomb(x, t, f, 'normalized') * 2/(n-1)`                                                                    | `psd, err := dsp.LombScargle(x, t, f, dsp.ScalingNormalized())`                                      |
| `czt(x, m, w, a)`                                                                                           | `values, err := dsp.CZT(x, m, w, a)`                                                                 |
| `czt(x, m, exp(-2i*pi*(f2-f1)/(m*fs)), exp(2i*pi*f1/fs))`                                                   | `f, values, err := dsp.ZoomFFT(x, fs, f1, f2, m)`                                                    |

Where MATLAB is given an integer n for its window, pass `window.Hamming(n)`, which matches MATLAB exactly.

#### Differences to note:

- There's no default window or segment length, as MATLAB and SciPy each choose their own, and differently.
  Pass the window, and its length is the segment length.
- The defaults are half-window overlap, an FFT the window's length, and no detrending.
- `Values` are `[segment][frequency]`, the transpose of MATLAB's `S` and `P`.
- Two-sided frequencies run from 0 up then negative, the same as `fft.Freq`, where MATLAB's run up to fs.
- `AverageMedian()` and `SegmentDetrend` add a median average and per-segment detrending, which `pwelch` and `cpsd` don't have.
- `CSD` averages conj(X)·Y, where `cpsd` averages X·conj(Y), so swap x and y, or the phase has the opposite sign.
- `ISTFT` finds the FFT's length, and whether the transform is two-sided, from `tf.Frequencies`.
- `LombScargle` always takes the frequencies, where `plomb` can choose them.
  `ScalingNormalized()` is a share of the variance, from 0 to 1, where `plomb`'s `'normalized'` goes up to (n-1)/2.
  `FittedMean()` fits the mean along with each sine, which `plomb` doesn't have.
- `ZoomFFT` takes the band in Hz and returns its frequencies, and is more accurate than `czt` for a narrow band.
- `CZT` always needs `m`, `w` and `a`, which `czt` has defaults for.

### Reductions and calculus

| MATLAB                | tukey                                                   |
| --------------------- | ------------------------------------------------------- |
| `s = sum(x)`          | `s := dsp.Sum(x)`                                       |
| `m = mean(x)`         | `m, err := dsp.Mean(x)`                                 |
| `m = trimmean(x, p)`  | `m, err := dsp.TrimMean(x, p/200, dsp.TrimMeanRound())` |
| `r = rms(x)`          | `r, err := dsp.RMS(x)`                                  |
| `v = prctile(x, p)`   | `v, err := dsp.Percentile(x, p, dsp.PercentileHazen())` |
| `d = diff(x)`         | `d := dsp.Diff(x)`                                      |
| `d = diff(x, 2)`      | `d := dsp.Diff(dsp.Diff(x))`                            |
| `g = gradient(x, dx)` | `g, err := dsp.Grad(x, dx)`                             |
| `s = cumsum(x)`       | `s := dsp.CumSum(x)`                                    |
| `q = trapz(dx, y)`    | `q, err := dsp.Trapz(y, dx)`                            |
| `q = cumtrapz(dx, y)` | `q, err := dsp.CumTrapz(y, dx)`                         |

#### Differences to note:

- Sums are compensated, so they're closer to the exact answer than MATLAB's plain sums,
  e.g. 1e8, then 20,000 values of 0.001, then -1e8, sums to 20, where `sum` gives 20.00001.
- `Mean` and `RMS` of an empty signal return an error, where MATLAB gives NaN.
- `TrimMean` takes the proportion to cut from each end, where `trimmean` takes the total percentage across both.
  It rounds the number of values to cut down by default, and `TrimMeanRound()` rounds it to the nearest, the same as `trimmean`.
  Any NaN gives NaN, where `trimmean` ignores it.
  `'weighted'` isn't supported.
- `Percentile` is linear by default, and `PercentileHazen()` is `prctile`.
  Any NaN gives NaN, where `prctile` ignores it, so use `FillMissing` first.
  It takes one `p` per call, where `prctile` takes a vector.
- `CumTrapz` starts at 0 and has the same length as `y`, the same as `cumtrapz`.
