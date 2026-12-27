// Package dsp is offline signal processing for engineers:
// filter design, filtering, frequency response, conditioning, smoothing, peaks,
// alignment, resampling, spectral analysis and reductions.
// It works on whole signals as []float64, uses only the standard library,
// and is checked against SciPy and MATLAB, which the tables in docs/accuracy.md measure.
//
//	f, err := dsp.Butter(4, dsp.Lowpass(0.2))
//	sos, err := f.SOS()
//	y, err := dsp.SOSFiltFilt(sos, x)
//
// # Filter design
//
// Each design returns a ZPK, whose SOS method gives second-order sections and BA method (b, a).
// A Band is Lowpass, Highpass, Bandpass or Bandstop, with edges as fractions of Nyquist.
//
//	tukey                SciPy                MATLAB
//	Butter               butter               butter
//	Cheby1               cheby1               cheby1
//	Cheby2               cheby2               cheby2
//	Ellip                ellip                ellip
//	Bessel               bessel               besself, then bilinear
//	ButterOrd            buttord              buttord
//	Cheby1Ord            cheb1ord             cheb1ord
//	Cheby2Ord            cheb2ord             cheb2ord
//	EllipOrd             ellipord             ellipord
//	IIRNotch             iirnotch             iirnotch, DSP System Toolbox
//	IIRPeak              iirpeak              iirpeak, DSP System Toolbox
//	FIRWin               firwin               fir1
//	ZPK.BA               zpk2tf               zp2tf
//	ZPK.SOS              zpk2sos              zp2sos
//	ZPKFromBA            tf2zpk               tf2zpk
//	SOS.ZPK              sos2zpk              sos2zp
//	SOS.BA               sos2tf               sos2tf
//	Bilinear             bilinear             bilinear
//
// A filter converts between all three forms:
//
//	from                 to ZPK               to (b, a)            to SOS
//	ZPK                                       f.BA()               f.SOS()
//	(b, a)               ZPKFromBA(b, a)                           ZPKFromBA(b, a), then f.SOS()
//	SOS                  sos.ZPK()            sos.BA()
//
// # Filtering and response
//
//	tukey                SciPy                MATLAB
//	Filter               lfilter              filter
//	FilterState          lfilter with zi      filter with zi
//	FilterZi             lfilter_zi
//	SOSFilter            sosfilt              sosfilt
//	SOSFilterState       sosfilt with zi
//	SOSFilterZi          sosfilt_zi
//	FiltFilt             filtfilt             filtfilt
//	SOSFiltFilt          sosfiltfilt          filtfilt(sos, g, x)
//	Freqz                freqz                freqz
//	SOSFreqz             freqz_sos            freqz(sos, n)
//	GroupDelay           group_delay          grpdelay
//	SOSGroupDelay                             grpdelay(sos, n)
//
// ConvertFrequency, and shortcuts such as HzToNyquist and RadPerSampleToHz,
// convert between Hz, rad/sample, cycles/sample and fractions of Nyquist.
//
// # Signals
//
//	tukey                SciPy                         MATLAB
//	Detrend              detrend                       detrend
//	Interp1              interp1d(bounds_error=False)  interp1
//	  InterpolatePCHIP   PchipInterpolator             interp1 'pchip'
//	  InterpolateSpline  CubicSpline                   interp1 'spline'
//	  InterpolateMakima  Akima1DInterpolator 'makima'  interp1 'makima'
//	FillMissing                                        fillmissing
//	MovMean              ndimage.uniform_filter1d      movmean
//	MovMax               ndimage.maximum_filter1d      movmax, with MovOmitNaN
//	MovMin               ndimage.minimum_filter1d      movmin, with MovOmitNaN
//	Convolve             convolve                      conv
//	Correlate            correlate, correlation_lags   xcorr
//	MedFilt              medfilt                       medfilt1
//	SavGolFilter         savgol_filter                 sgolayfilt
//	FindPeaks            find_peaks                    findpeaks
//	PeakProminences      peak_prominences              findpeaks fourth output
//	PeakWidths           peak_widths                   findpeaks third output
//	Hilbert              hilbert                       hilbert
//	Envelope             envelope                      envelope
//	Unwrap               numpy.unwrap                  unwrap
//	FindSignal                                         findsignal
//
// # Resampling
//
//	tukey                SciPy                MATLAB
//	UpFirDn              upfirdn              upfirdn
//	ResamplePoly         resample_poly        resample
//	Decimate             decimate             decimate, with MATLABDecimate
//	Resample             resample             interpft, when upsampling
//
// # Spectral analysis
//
//	tukey                SciPy                MATLAB
//	STFT                 stft                 spectrogram S
//	ISTFT                istft                istft
//	Spectrogram          spectrogram          spectrogram P
//	Welch                welch                pwelch
//	Periodogram          periodogram          periodogram
//	CSD                  csd                  cpsd(y, x)
//	Coherence            coherence            mscohere
//	LombScargle          lombscargle          plomb
//	ZoomFFT              zoom_fft             czt
//	CZT                  czt                  czt
//
// Those that split the signal into segments take the window as a slice, from tukey/window or anywhere,
// and its length is the segment length.
// LombScargle is for samples at uneven times, and ZoomFFT for closely spaced frequencies in a narrow band.
//
// # Reductions and calculus
//
//	tukey                NumPy and SciPy               MATLAB
//	Sum                  numpy.sum                     sum
//	Mean                 numpy.mean                    mean
//	TrimMean             stats.trim_mean               trimmean, with TrimMeanRound
//	RMS                                                rms
//	Percentile           numpy.percentile              prctile, with PercentileHazen
//	Diff                 numpy.diff                    diff
//	Grad                 numpy.gradient                gradient
//	CumSum               numpy.cumsum                  cumsum
//	Trapz                trapezoid                     trapz
//	CumTrapz             cumulative_trapezoid          cumtrapz
//
// # Conventions
//
// Every function is offline and stateless:
// the whole signal goes in as a slice, and a new slice comes back.
// Inputs are never modified, and nothing is shared between calls, so all functions are safe for concurrent use.
// To filter in blocks, FilterState and SOSFilterState take a starting state and return the final one,
// to pass to the next block.
// An empty result is an empty slice, never nil.
//
// Invalid input returns an error wrapping one of the Err sentinels, so check for one with errors.Is.
// Filtering functions don't check that a filter is stable, and assume it is, same as SciPy and MATLAB.
//
// # Where tukey differs
//
// Where SciPy and MATLAB differ, tukey follows SciPy, and MATLAB's behaviour is an option.
// Where neither suits general use, tukey chooses its own default and says why.
//
// Frequencies:
//   - band edges, w0 and cutoffs are fractions of Nyquist, same as SciPy and MATLAB,
//     and HzToNyquist converts from Hz
//   - Freqz and GroupDelay return w in rad/sample, and w first, where MATLAB returns the response first
//   - the spectral functions work in Hz, given fs, or the sample times for LombScargle,
//     except CZT, which takes points on the z-plane
//
// Filter design and filtering:
//   - (b, a) loses digits as the order rises or the band narrows,
//     so use SOS, SOSFilter and SOSFiltFilt above order 4 or so
//   - ZPKFromBA gives the exact roots of b and a, where SciPy's and MATLAB's tf2zpk lose digits on crowded or repeated ones,
//     and pads the shorter of b and a with zeros at its end, same as MATLAB, where SciPy doesn't
//   - SOS.ZPK and SOS.BA leave out zeros and poles at 0 that cancel, as a first-order section's do,
//     where SciPy keeps them, and MATLAB depending on how many sections there are
//   - Bilinear keeps every value of b, where SciPy drops leading ones of 1e-14 or less
//   - Bessel's band edge is the -3 dB point by default, same as Butter's, where SciPy's default is BesselNormPhase
//   - the order selections meet the passband edge, same as SciPy,
//     and MatchStopband meets the stopband's, same as MATLAB's buttord and cheb2ord
//   - IIRNotch and IIRPeak take the quality factor q, where MATLAB takes the bandwidth w0/q
//   - FIRWin takes the window itself, whose length is the number of taps, where fir1 takes the order, one less
//   - FiltFilt pads by SciPy's length, and MATLABPadLen uses MATLAB's
//   - SOSFiltFilt filters the whole cascade forward then backward, same as SciPy,
//     and BySection filters each section in turn, same as MATLAB
//
// Signals:
//   - indices are 0-based, in FindPeaks, PeakProminences, PeakWidths and FindSignal
//   - Interp1 gives NaN outside x's range by default,
//     and its options inside and outside the range are separate, so any two can be combined,
//     where MATLAB's 'pchip', 'spline' and 'makima' continue the curve outside the range by default, ExtrapolateCurve
//   - MovMean, MovMax and MovMin shorten the window at the ends, same as MATLAB, where SciPy extends the signal,
//     and give NaN for a window holding one, where MATLAB's movmax and movmin leave it out, MovOmitNaN
//   - ConvolveSame starts one output earlier than MATLAB's conv 'same' for an even len(v),
//     and ConvolveValid with v longer than a isn't empty
//   - Correlate gives only the lags where a and v overlap, where xcorr pads the shorter with zeros
//   - MedFilt truncates its window at the ends by default, where SciPy and MATLAB pad with zeros, MedFiltZeroPad
//   - FindPeaks follows SciPy's rules, and MATLABPeaks MATLAB's,
//     whose MinPeakDistance d is MinPeakDistance(d+1)
//   - EnvelopePeak(n) keeps peaks at least n samples apart, same as MinPeakDistance,
//     where MATLAB's envelope 'peak' keeps those more than n apart
//   - Unwrap compares the samples either side of a NaN, same as MATLAB, where numpy.unwrap gives NaN from there on,
//     and its error doesn't grow with the length, where numpy.unwrap's does
//   - FindSignal's distance is exact, where MATLAB's rounds, and SearchFast rounds the same way as MATLAB
//
// Resampling:
//   - UpFirDn takes h first, same as SciPy, where MATLAB's upfirdn takes x first
//   - ResamplePoly and DecimateFIR take x as 0 beyond its ends, same as SciPy and MATLAB's resample,
//     and ResamplePaddingOdd and DecimatePaddingOdd extend it by odd reflection, same as MATLAB's FIR decimate
//   - Decimate keeps every q-th sample from the first, same as SciPy,
//     and MATLABDecimate MATLAB's, ending at the last, with its padding and FIR order
//   - a ratio of 1, or a q of 1, returns a copy of x, where SciPy's decimate still filters
//   - Resample assumes x is periodic, so use ResamplePoly for a signal that isn't
//
// Spectral analysis:
//   - there's no default window or segment length, as together they set the trade-off between time and frequency resolution
//   - there's no detrending by default, where SciPy's welch, spectrogram, periodogram, csd and coherence
//     subtract each segment's mean,
//     so pass SegmentDetrend(DetrendConstant()) to match
//   - TimeFrequency's Values are [segment][frequency], the transpose of SciPy's and MATLAB's
//   - STFT isn't divided by the window's sum, where SciPy's stft is, and ISTFT expects the same
//   - CSD averages conj(X)·Y, same as SciPy, where MATLAB's cpsd averages X·conj(Y), so swap x and y to match
//   - LombScargle subtracts the mean of x and gives a density in Hz by default, same as MATLAB's plomb,
//     where SciPy's lombscargle does neither and takes frequencies in rad/s
//   - ZoomFFT stops one step short of f2, same as SciPy's default, and keeps its accuracy at any length,
//     where the error of SciPy's zoom_fft grows
//   - CZT sums directly for a spiral, unless it's slight,
//     where SciPy's czt loses accuracy, and all of it on a long enough one
//   - TwoSided frequencies run from 0 up then negative, same as fft.Freq, where MATLAB's run up to fs
//
// Reductions:
//   - sums are compensated, so a long signal, or small values among large ones, keeps its low bits,
//     e.g. 1e8, 20,000 values of 0.001 and -1e8 sum to 20, where MATLAB's sum gives 20.00001
//   - Mean and RMS of an empty signal return ErrSignalTooShort, where MATLAB's mean and rms give NaN
//   - TrimMean takes the proportion to cut from each end, same as SciPy, where trimmean takes the total percentage,
//     and any NaN gives NaN, where trimmean ignores it
//   - Percentile is linear by default, same as NumPy, and PercentileHazen is MATLAB's prctile,
//     but any NaN gives NaN, where prctile ignores it, so use FillMissing first
//
// # NaN and infinity
//
// A NaN or infinite sample affects only the outputs it contributes to, as plain arithmetic would.
// A sample is part of the signal, so it's only an error where a curve is drawn through the samples,
// by InterpolatePCHIP, InterpolateSpline, InterpolateMakima or EnvelopePeak, as one bad sample can spoil the whole curve.
// What it contributes to depends on the function:
//   - a running sum, a filter with feedback, or FiltFilt's backward pass carries it on
//   - a transform, such as Hilbert, Envelope's analytic method or ConvolveFFT, mixes every sample into every output
//   - Detrend and Envelope's RMS method use the whole signal's trend or mean
//
// A sample and a filter coefficient of exactly 0 contribute nothing,
// so a zero coefficient never turns a NaN or infinite sample into NaN.
// Interpolating next to an infinite value gives that infinity, its limit.
// Each function's doc says where it differs, e.g. Percentile and TrimMean, where any NaN gives NaN.
//
// A NaN or infinite parameter, coefficient, state or window tap returns an error,
// unless the function's doc gives it a meaning, e.g. MinPeakHeight(math.Inf(-1)) is no limit.
package dsp
