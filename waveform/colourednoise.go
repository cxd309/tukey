package waveform

import (
	"fmt"
)

// ColouredNoise returns n samples of Gaussian noise whose power spectral density is proportional to 1/f^alpha.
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
// Methods, each colouring white noise of variance 1:
//   - Kasdin (default), a full length causal filter, so a longer n keeps the earlier samples, but starts quiet
//   - KasdinTaps(m) (matching MATLAB), fast for a small m, but flattens below about fs/m
//   - FFTShaping (fastest), follows 1/f^alpha up to fs/2 and loops without a jump,
//     but has nothing at 0 Hz and a new signal for every n
//
// If more than one is given, the last wins.
// Every alpha has about the same level at fs/6, so alpha tilts the spectrum about that point.
// The noise isn't scaled, so its variance depends on alpha, and from an alpha of 1 it has no steady level.
//
// Seed makes it repeatable.
//
// Safe to use concurrently.
//
// Units:
//   - n is a count of samples
//   - alpha is dimensionless, the power that 1/f is raised to
//   - x is dimensionless
//
// Returns:
//   - ErrInvalidLength for an n below 0, or a KasdinTaps m below 1
//   - ErrInvalidParameter for an alpha that isn't between -2 and 2
//   - ErrInvalidOption for an option not in Seed, Kasdin, KasdinTaps or FFTShaping
//
// Equivalent to:
//   - MATLAB dsp.ColoredNoise with Color "custom" and InverseFrequencyPower alpha,
//     which is close to KasdinTaps(64) for an alpha above 0 and KasdinTaps(256) below,
//     with different samples
func ColouredNoise(n int, alpha float64, opts ...Option) (x []float64, err error) {
	if !(alpha >= -2 && alpha <= 2) {
		return nil, fmt.Errorf("%w: ColouredNoise's alpha is %g, must be between -2 and 2", ErrInvalidParameter, alpha)
	}
	return colouredNoise("ColouredNoise", n, alpha, opts)
}

// BrownNoise returns n samples of brown noise, 'integrated' white noise, a running-sum giving a random walk:
// Gaussian noise whose power spectral density is proportional to 1/f^2.
//
//	x, err := waveform.BrownNoise(48000, waveform.Seed(1))
//
// Methods, each colouring white noise of variance 1:
//   - Kasdin (default), a full length causal filter, so a longer n keeps the earlier samples, but starts quiet
//   - KasdinTaps(m) (matching MATLAB), fast for a small m, but flattens below about fs/m
//   - FFTShaping (fastest), follows 1/f^2 up to fs/2 and loops without a jump,
//     but has nothing at 0 Hz and a new signal for every n
//
// If more than one is given, the last wins.
// It has about the same level at fs/6 as the other colours.
// The noise isn't scaled, so its variance grows with time, and it has no steady level.
//
// Seed makes it repeatable.
//
// Safe to use concurrently.
//
// Units:
//   - n is a count of samples
//   - x is dimensionless
//
// Returns:
//   - ErrInvalidLength for an n below 0, or a KasdinTaps m below 1
//   - ErrInvalidOption for an option not in Seed, Kasdin, KasdinTaps or FFTShaping
//
// Equivalent to:
//   - MATLAB dsp.ColoredNoise with Color "brown", which uses its own filter, with different samples
func BrownNoise(n int, opts ...Option) (x []float64, err error) {
	return colouredNoise("BrownNoise", n, 2, opts)
}

// PinkNoise returns n samples of pink noise, 'half-integrated' white noise with equal power in every octave:
// Gaussian noise whose power spectral density is proportional to 1/f.
//
//	x, err := waveform.PinkNoise(48000, waveform.Seed(1))
//
// Methods, each colouring white noise of variance 1:
//   - Kasdin (default), a full length causal filter, so a longer n keeps the earlier samples, but starts quiet
//   - KasdinTaps(m) (matching MATLAB), fast for a small m, but flattens below about fs/m
//   - FFTShaping (fastest), follows 1/f up to fs/2 and loops without a jump,
//     but has nothing at 0 Hz and a new signal for every n
//
// If more than one is given, the last wins.
// It has about the same level at fs/6 as the other colours.
// The noise isn't scaled, so its variance isn't 1, and it has no steady level.
//
// Seed makes it repeatable.
//
// Safe to use concurrently.
//
// Units:
//   - n is a count of samples
//   - x is dimensionless
//
// Returns:
//   - ErrInvalidLength for an n below 0, or a KasdinTaps m below 1
//   - ErrInvalidOption for an option not in Seed, Kasdin, KasdinTaps or FFTShaping
//
// Equivalent to:
//   - MATLAB dsp.ColoredNoise with Color "pink", which uses its own filter, with different samples
func PinkNoise(n int, opts ...Option) (x []float64, err error) {
	return colouredNoise("PinkNoise", n, 1, opts)
}

// VioletNoise returns n samples of violet noise, 'differentiated' white noise, the difference between consecutive values:
// Gaussian noise whose power spectral density is proportional to f^2.
//
//	x, err := waveform.VioletNoise(48000, waveform.Seed(1))
//
// Methods, each colouring white noise of variance 1:
//   - Kasdin (default), a full length causal filter, so a longer n keeps the earlier samples, but starts quiet
//   - KasdinTaps(m) (matching MATLAB), fast for a small m, but flattens below about fs/m
//   - FFTShaping (fastest), follows f^2 up to fs/2 and loops without a jump,
//     but has nothing at 0 Hz and a new signal for every n
//
// If more than one is given, the last wins.
// It has about the same level at fs/6 as the other colours.
// The noise isn't scaled, so its variance isn't 1.
//
// Seed makes it repeatable.
//
// Safe to use concurrently.
//
// Units:
//   - n is a count of samples
//   - x is dimensionless
//
// Returns:
//   - ErrInvalidLength for an n below 0, or a KasdinTaps m below 1
//   - ErrInvalidOption for an option not in Seed, Kasdin, KasdinTaps or FFTShaping
//
// Equivalent to:
//   - MATLAB dsp.ColoredNoise with Color "purple", which is close to KasdinTaps(256), with different samples
func VioletNoise(n int, opts ...Option) (x []float64, err error) {
	return colouredNoise("VioletNoise", n, -2, opts)
}

// BlueNoise returns n samples of blue noise, 'half-differentiated' white noise:
// Gaussian noise whose power spectral density is proportional to f.
//
//	x, err := waveform.BlueNoise(48000, waveform.Seed(1))
//
// Methods, each colouring white noise of variance 1:
//   - Kasdin (default), a full length causal filter, so a longer n keeps the earlier samples, but starts quiet
//   - KasdinTaps(m) (matching MATLAB), fast for a small m, but flattens below about fs/m
//   - FFTShaping (fastest), follows f up to fs/2 and loops without a jump,
//     but has nothing at 0 Hz and a new signal for every n
//
// If more than one is given, the last wins.
// It has about the same level at fs/6 as the other colours.
// The noise isn't scaled, so its variance isn't 1.
//
// Seed makes it repeatable.
//
// Safe to use concurrently.
//
// Units:
//   - n is a count of samples
//   - x is dimensionless
//
// Returns:
//   - ErrInvalidLength for an n below 0, or a KasdinTaps m below 1
//   - ErrInvalidOption for an option not in Seed, Kasdin, KasdinTaps or FFTShaping
//
// Equivalent to:
//   - MATLAB dsp.ColoredNoise with Color "blue", which is close to KasdinTaps(256), with different samples
func BlueNoise(n int, opts ...Option) (x []float64, err error) {
	return colouredNoise("BlueNoise", n, -1, opts)
}

// colouredNoise is n samples of white noise from the options' generator,
// coloured at alpha by the options' method: kasdin, kasdin taps or FFT shaping.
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
