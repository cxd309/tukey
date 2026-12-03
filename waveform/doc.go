// Package waveform generates test signals, matching scipy.signal and matlab waveforms.
// It's checked against SciPy, MATLAB and exact values from mpmath, measurements in docs/accuracy.md.
//
//	t, err := waveform.Timebase(96000, 48000) // 2 seconds at 48kHz
//	x, err := waveform.Chirp(t, 20, 2, 20e3, waveform.Logarithmic()) // a 20Hz to 20kHz sweep
//
// # Sample times
//
// Each waveform takes t, an array with the time of each sample, and returns an array of the values at the corresponding index.
// For a uniform signal at rate fs, Timebase(n, fs) gives t[i] = i/fs,
// but t can start anywhere, run negative, irregular, or discontinuous.
//
// Exceptions to this general rule:
//   - UnitImpulse takes a length and an index instead, as it's a sequence,
//   - Sinc and Diric take x, as they're functions rather than signals,
//   - the noise functions take a length n, as their samples are random rather than functions of t.
//
// # Waveforms
//
//	tukey                SciPy                         MATLAB
//	Chirp                chirp                         chirp
//	SweepPoly            sweep_poly
//	Tone
//	Square               square                        square
//	Sawtooth             sawtooth                      sawtooth
//
// Square and Sawtooth have a period of 2π in t, same as SciPy and MATLAB,
// so pass 2π·f·t for a frequency f.
// Tone is a cosine at f, which SciPy and MATLAB leave to cos(2*pi*f*t).
//
// # Pulses
//
//	tukey                SciPy                         MATLAB
//	GaussPulse           gausspulse                    gauspuls
//	GaussPulseCutoff     gausspulse("cutoff")          gauspuls("cutoff")
//	RectPuls                                           rectpuls
//	TriPuls                                            tripuls
//	GMonoPuls                                          gmonopuls
//	UnitImpulse          unit_impulse
//
// # Functions
//
//	tukey                SciPy                         MATLAB
//	Sinc                 numpy.sinc                    sinc
//	Diric                scipy.special.diric           diric
//
// # Noise
//
//	tukey                SciPy                         MATLAB
//	WhiteNoise           Generator.standard_normal     randn, dsp.ColoredNoise("white")
//	ColouredNoise                                      dsp.ColoredNoise("custom")
//	PinkNoise                                          dsp.ColoredNoise("pink")
//	BrownNoise                                         dsp.ColoredNoise("brown")
//	BlueNoise                                          dsp.ColoredNoise("blue")
//	VioletNoise                                        dsp.ColoredNoise("purple")
//
// ColouredNoise's power spectral density is proportional to 1/f^alpha, for an alpha from -2 to 2,
// and the four colours are its alphas of 1, 2, -1 and -2.
// The noise isn't scaled, so its variance depends on alpha, but every colour has about the same level at fs/6.
// Seed makes any of them repeatable.
//
// # Accuracy
//
// The phase of each cosine is computed in cycles in double-double,
// and its whole cycles are removed before the cosine, which is exact,
// so a waveform keeps its digits however long it runs.
//
// SciPy and MATLAB take the cosine of the phase in radians, which loses digits as it grows:
// cos(2*pi*f*t) is 2.9e-7 from exact for 440 Hz at t = 10^6 seconds,
// and scipy.signal.chirp is 1.8e-10 away over ten seconds of audio.
// Sinc and Diric reduce their arguments exactly in the same way,
// where numpy.sinc and scipy.special.diric are up to 3.5e-10 and 1.2e-7 away.
//
// Kasdin's filter coefficients are computed in double-double, so each is correctly rounded,
// and the noise is within a few ULP of the exact filter applied to the same white noise.
//
// # Conventions
//
// Every function is stateless, apart from unseeded noise, which draws from math/rand/v2's global generator:
// a new slice comes back, inputs are never modified, and all functions are safe for concurrent use.
// An empty t, or an n of 0, gives an empty slice, never nil.
// Invalid input returns an error wrapping ErrInvalidLength, ErrInvalidParameter or ErrInvalidOption,
// so check for one with errors.Is.
// Sinc can't fail, so it returns no error.
//
// A NaN time gives NaN at that sample.
// An infinite time gives the waveform's limit where it has one, 0 for the pulses and Sinc,
// and NaN for Chirp, SweepPoly, Tone, Square, Sawtooth and Diric, which have none.
//
// # Options
//
// One Option type serves every waveform, and a waveform given an option that doesn't apply to it returns ErrInvalidOption:
//   - Linear, Quadratic, Logarithmic and Hyperbolic choose Chirp's sweep, linear by default,
//     and VertexAtT1 moves Quadratic's vertex from t = 0 to t1.
//   - Phase starts Chirp, SweepPoly or Tone at phi degrees, so Phase(-90) gives a sine.
//   - Duty sets the fraction of each period in Square's high part, or Sawtooth's rising ramp.
//   - Bandwidth and BandwidthLevel set GaussPulse's spectrum, and CutoffLevel the level GaussPulseCutoff finds.
//   - Width sets RectPuls's and TriPuls's width, and Skew where TriPuls peaks.
//   - Seed makes WhiteNoise and the coloured noise repeatable.
//   - Kasdin, KasdinTaps and FFTShaping choose how the noise is coloured, Kasdin by default.
//
// # Where tukey differs
//
//   - Duty is a fraction for Square, same as SciPy, where MATLAB's square takes a percentage
//   - GaussPulse returns its in-phase part, quadrature part and envelope together,
//     in place of SciPy's retquad and retenv flags
//   - GaussPulse and GMonoPuls take fc with no default, where SciPy and MATLAB default to 1 kHz
//   - the pulses and Sinc give 0 at an infinite time, their limit, where SciPy, NumPy and MATLAB give NaN
//   - Sawtooth at Duty(1) gives 1 for a tiny negative t, the end of the ramp, where SciPy's sawtooth gives NaN
//   - RectPuls's edges are exact, -w/2 ≤ t < w/2, where MATLAB's rectpuls sits an ULP to the left
//   - TriPuls is closed at both ends, same as MATLAB, so at a Skew of ±1 it keeps its peak of 1 where it jumps
//   - UnitImpulse takes its index from the start,
//     where SciPy's unit_impulse also takes "mid", which is n/2, and negative indices, which count from the end
//   - Chirp's Hyperbolic and VertexAtT1 and SweepPoly have no MATLAB equivalent,
//     nor RectPuls, TriPuls and GMonoPuls a SciPy one
//   - the coloured noise uses Kasdin's filter at full length by default, where MATLAB truncates it,
//     so its spectrum keeps its slope down to the lowest frequency, and KasdinTaps truncates it the same way as MATLAB
//   - the same Seed gives different samples to MATLAB's, as the generators differ
//   - VioletNoise is MATLAB's "purple", and FFTShaping has no SciPy or MATLAB equivalent
package waveform
