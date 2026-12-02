package waveform

import (
	"fmt"
)

// ColouredNoise returns n samples of Gaussian noise with a power spectral density that falls as 1/f^alpha.
//
//	x, err := waveform.ColouredNoise(48000, 0.5, waveform.Seed(1))
//
// Alphas:
//   - 0 white
//   - 1 pink
//   - 2 brown
//   - -1 blue
//   - -2 violet
//
// It is white noise (variance 1) passed through Kasdin's filter at full length: (1 - z^-1)^(-alpha/2).
// So the spectrum follows 1/f^alpha down to the lowest frequency, up to about fs/4.
//
// The filter starts from rest, so for an alpha near 1 the first samples are quieter than the rest.
// From an alpha of 1 the noise has no steady level, and brown noise is a random walk.
//
// Seed allows for repeatable calls (consistent across all Go versions).
//
// Safe to use concurrently.
//
// Units:
//   - n is a count of samples
//   - alpha is dimensionless, it is the power 1/f is raised to
//   - x is dimensionless, from driving noise of variance 1
//
// Returns:
//   - ErrInvalidLength for an n below 0, or a KasdinTaps m below 1
//   - ErrInvalidParameter for an alpha that isn't between -2 and 2
//   - ErrInvalidOption for an option not in Seed, Kasdin, KasdinTaps or FFTShaping
//
// Equivalent to:
//   - MATLAB dsp.ColoredNoise with Color "custom" and InverseFrequencyPower alpha,
//     with different samples, and a different low-frequency slope, as MATLAB truncates the filter
func ColouredNoise(n int, alpha float64, opts ...Option) (x []float64, err error) {
	if !(alpha >= -2 && alpha <= 2) {
		return nil, fmt.Errorf("%w: ColouredNoise's alpha is %g, must be between -2 and 2", ErrInvalidParameter, alpha)
	}
	return colouredNoise("ColouredNoise", n, alpha, opts)
}

// colouredNoise is n samples of white noise from the options' generator, through Kasdin's filter at alpha.
// name is the calling function's, so that errors can be more descriptive on their source.
func colouredNoise(name string, n int, alpha float64, opts []Option) (x []float64, err error) {
	cfg, err := newConfig(name, opts, optionSet{
		optionSeed:       true,
		optionKasdin:     true,
		optionKasdinTaps: true,
		optionFFTShaping: true,
	})
	if err != nil {
		return nil, err
	}
	if n < 0 {
		return nil, fmt.Errorf("%w: %s's n is %d, must be at least 0", ErrInvalidLength, name, n)
	}
	if cfg.noise == noiseKasdinTaps && cfg.taps < 1 {
		return nil, fmt.Errorf("%w: %s's KasdinTaps m is %d, must be at least 1", ErrInvalidLength, name, cfg.taps)
	}
	w := cfg.whiteNoise(n)
	switch cfg.noise {
	case noiseKasdin:
		x = kasdin(w, alpha)
	case noiseKasdinTaps:
		x = kasdinTaps(w, alpha, cfg.taps)
	case noiseFFTShaping:
		x = fftShaping(w, alpha)
	}
	return
}
