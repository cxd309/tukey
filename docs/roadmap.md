<a href="../README.md"><img src="../images/logo.svg" alt="tukey" width="120" align="right"></a>

# Roadmap

What tukey has, and what's planned or not.

## Released

| Version | Theme                  | Added                                                                                                                                                            |
| ------- | ---------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| v0.1    | Zero-phase filtering   | `Butter`, `Filter`, `FiltFilt`                                                                                                                                   |
| v0.2    | Filter representations | zeros, poles and gain with (b, a) and second-order sections, SOS filtering, filter state for block processing, `Freqz`                                           |
| v0.3    | FFT                    | `tukey/fft`: complex and real transforms of any length in O(n log n), normalisation and length options, frequency and shift helpers                              |
| v0.4    | Windows                | `tukey/window`: every SciPy window except `dpss`, symmetric or periodic                                                                                          |
| v0.5    | Conditioning           | `Detrend`, `Interp1`, `FillMissing`, `RMS`                                                                                                                       |
| v0.6    | Features               | `FindPeaks`, `PeakProminences`, `PeakWidths`, `Hilbert`, analytic and moving-RMS `Envelope`                                                                      |
| v0.7    | Alignment              | `FindSignal`, a template search, exact by default at FFT speed                                                                                                   |
| v0.8    | Spectral analysis      | `STFT`, at the FFT's bins or chosen frequencies, `Spectrogram`, `Welch`, `Periodogram`                                                                           |
| v0.9    | Reductions             | `Sum`, `Mean`, `Diff`, `Grad`, `CumSum`, `Trapz`, `CumTrapz`, `Percentile`, with compensated sums                                                                |
| v0.10   | Filter design breadth  | `Cheby1`, `Cheby2`, `Ellip`, `Bessel`, order selection, `IIRNotch`, `IIRPeak`, `FIRWin`, `GroupDelay`, `Convolve`, `Correlate`, `MedFilt`, `SavGolFilter`        |
| v0.11   | MATLAB compatibility   | `BySection` and `MATLABPadLen`, matching MATLAB's `filtfilt(sos, g, x)`                                                                                          |
| v1.0    | Stable API             | code, documentation and API reviewed for consistency, intended to be stable from here                                                                            |
| v1.1    | Waveforms              | `tukey/waveform`: `Chirp`, `SweepPoly`, `Tone`, `Square`, `Sawtooth`, the pulses, `Sinc`, `Diric` and `Timebase`, keeping their phase exact                      |
| v1.2    | Noise                  | `WhiteNoise`, `ColouredNoise` and the pink, brown, blue and violet colours, by Kasdin's filter, truncated as MATLAB does, or by FFT shaping                      |
| v1.3    | Resampling             | `UpFirDn` by polyphase filtering, `ResamplePoly`, `Decimate` with SciPy's and MATLAB's conventions, and `Resample` by the FFT                                    |
| v1.4    | Conditioning           | extrapolation and step methods for `Interp1`, `MovMean`, `MovMax`, `MovMin` and `TrimMean`, with `Envelope`'s RMS, `Percentile` and peak prominences much faster |
| v1.5    | Conversions            | every conversion between (b, a), sections, and zeros, poles and gain, with `ZPKFromBA`, `SOS.ZPK` and `SOS.BA`, and `Bilinear`, analog (b, a) to digital         |
| v1.6    | Spectral analysis      | `ISTFT`, `CSD`, `Coherence`, `LombScargle` for uneven samples, `CZT`, and `ZoomFFT` for closely spaced frequencies in a narrow band                              |
| v1.7    | Signals                | `Unwrap` for phase, PCHIP, cubic spline and Makima curves for `Interp1`, and an `Envelope` through the peaks                                                     |

## Planned

Valuable, and planned as demand appears, in no particular order.

- Filter design:
  `FIRWin2`, a FIR design from any frequency response, `FIRLS`, the least-squares one,
  and `KaiserOrd`, the order for a Kaiser-window design.
- Resampling:
  padding modes beyond zeros and odd reflection for `ResamplePoly`, `DecimateFIR` and `UpFirDn`, such as SciPy's mean, line and wrap,
  and `Resample`'s spectral window.
- Waveforms:
  a complex `Chirp`, the same as SciPy's `chirp(complex=True)`.
- MATLAB options not yet supported:
  `findsignal`'s `'Normalization'`, `'Metric'`, `'TimeAlignment'`, `'MaxDistance'` and `'MaxNumSegments'`,
  `xcorr`'s normalisations,
  and `findpeaks`' `'SortStr'`, `'NPeaks'` and `'WidthReference'`.
- Performance, to investigate:
  dedicated 7 and 11 point FFT butterflies, so lengths with those factors are as fast as 2, 3 and 5,
  after which `fft.FastLength` could allow them, same as SciPy's default.

## Not currently planned

- Streaming objects that hold state.
  tukey works on whole signals, and `FilterState` and `SOSFilterState` cover block processing.
- Adaptive filters, such as LMS and RLS.
- Wavelets, and FFTs of more than one dimension.
- Parks-McClellan FIR design, `remez`, unless it's asked for.
- Analog filter design output.
- The `dpss` window, which is an eigenvalue problem.
- Audio input and output, file formats, hardware and modulation, including MATLAB's `vco`.
- MATLAB's `pulstran`, a train of a prototype pulse, which is clearer written by the caller from `waveform`'s pulses.
- Checking a filter's stability by default, the way SciPy and MATLAB do by default.
