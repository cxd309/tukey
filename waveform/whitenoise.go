package waveform

import (
	"fmt"
	"math/rand/v2"
)

// WhiteNoise returns n samples of white Gaussian noise: mean 0 and variance 1.
//
//	x, err := waveform.WhiteNoise(48000, waveform.Seed(1))
//
// Each sample is independent, so its power spectral density is flat.
// With Seed it's repeatable, from a PCG generator, which Go keeps the same in all versions.
// Without Seed it is drawn from math/rand/v2 global generator, so every instance will be different.
// Safe to use concurrently.
//
// Units:
//   - n is a count of samples
//   - x is dimensionless, with variance 1
//
// Returns:
//   - ErrInvalidLength for an n below 0
//   - ErrInvalidOption for an option other than Seed
//
// Equivalent to:
//   - MATLAB dsp.ColoredNoise with Color "white", and randn(n, 1),
//     with the same distribution but different samples, as the generators differ
//   - numpy.random.default_rng(seed).standard_normal(n), the same way
func WhiteNoise(n int, opts ...Option) (x []float64, err error) {
	cfg, err := newConfig("WhiteNoise", opts, optionSet{optionSeed: true})
	if err != nil {
		return nil, err
	}
	if n < 0 {
		return nil, fmt.Errorf("%w: WhiteNoise's n is %d, must be at least 0", ErrInvalidLength, n)
	}
	x = cfg.whiteNoise(n)
	return
}

// whiteNoise is n samples of white Gaussian noise, from the generator the options choose.
func (c config) whiteNoise(n int) (x []float64) {
	normal := c.normal()
	x = make([]float64, n)
	for i := range x {
		x[i] = normal()
	}
	return
}

// normal is the standard normal generator the options choose:
// a PCG seeded with Seed, new for each call, or math/rand/v2's global generator
func (c config) normal() (normal func() float64) {
	if !c.given[optionSeed] {
		normal = rand.NormFloat64
		return
	}
	normal = rand.New(rand.NewPCG(c.seed, 0)).NormFloat64
	return
}
