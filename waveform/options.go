package waveform

import (
	"fmt"
	"strings"
)

// Option configures a waveform.
// One Option type serves every waveform, and each option means the same wherever it applies.
// A waveform given an option that doesn't apply to it returns ErrInvalidOption.
type Option func(*config)

// Linear sweeps Chirp's frequency linearly from f0 at t = 0 to f1 at t = t1:
// f(t) = f0 + (f1 - f0)·t/t1.
// It's the default.
//
// Equivalent to:
//   - scipy.signal.chirp method='linear', its default
//   - MATLAB chirp "linear", its default
func Linear() (option Option) {
	option = func(c *config) {
		c.sweep = sweepLinear
		c.given[optionLinear] = true
	}
	return
}

// Quadratic sweeps Chirp's frequency along a parabola from f0 at t = 0 to f1 at t = t1,
// with its vertex at t = 0, f(t) = f0 + (f1 - f0)·(t/t1)²,
// or with VertexAtT1 at t = t1, f(t) = f1 - (f1 - f0)·(1 - t/t1)².
//
// Equivalent to:
//   - scipy.signal.chirp method='quadratic'
//   - MATLAB chirp "quadratic", with its default shape, for the vertex at t = 0
func Quadratic() (option Option) {
	option = func(c *config) {
		c.sweep = sweepQuadratic
		c.given[optionQuadratic] = true
	}
	return
}

// Logarithmic sweeps Chirp's frequency geometrically from f0 at t = 0 to f1 at t = t1:
// f(t) = f0·(f1/f0)^(t/t1).
// f0 and f1 must be non-zero and of the same sign.
//
// Equivalent to:
//   - scipy.signal.chirp method='logarithmic'
//   - MATLAB chirp "logarithmic", except at f0 = f1, where MATLAB divides by 0
func Logarithmic() (option Option) {
	option = func(c *config) {
		c.sweep = sweepLogarithmic
		c.given[optionLogarithmic] = true
	}
	return
}

// Hyperbolic sweeps Chirp's frequency from f0 at t = 0 to f1 at t = t1 with a constant change in period:
// f(t) = f0·f1·t1/((f0 - f1)·t + f1·t1).
// f0 and f1 must be non-zero.
// The frequency is infinite at t = f1·t1/(f1 - f0), which for an upward sweep is after t1.
//
// Equivalent to:
//   - scipy.signal.chirp method='hyperbolic'
//   - MATLAB has none
func Hyperbolic() (option Option) {
	option = func(c *config) {
		c.sweep = sweepHyperbolic
		c.given[optionHyperbolic] = true
	}
	return
}

// VertexAtT1 puts a Quadratic sweep's vertex at t = t1, where the frequency then levels off at f1,
// rather than at t = 0.
// It needs Quadratic.
//
// Equivalent to:
//   - scipy.signal.chirp vertex_zero=False
//   - MATLAB has none, as its other shape evaluates the sweep at fliplr(-t),
//     which depends on how t is laid out
func VertexAtT1() (option Option) {
	option = func(c *config) {
		c.vertexAtT1 = true
		c.given[optionVertexAtT1] = true
	}
	return
}

// Phase starts the waveform's cosine at phi degrees rather than 0, so -90 is a sine wave and 90 its negative.
//
// Units: phi is in degrees
//
// Equivalent to:
//   - scipy.signal.chirp phi
//   - MATLAB chirp phi
func Phase(phi float64) (option Option) {
	option = func(c *config) {
		c.phase = phi
		c.given[optionPhase] = true
	}
	return
}

// Duty sets the fraction of each period a waveform spends in the first part of its cycle:
// Square's high part, 0.5 by default.
// It must be between 0 and 1, where 0 is never high and 1 always.
//
// Units: duty is a fraction of the period
//
// Equivalnet to:
//   - scipy.signal.square duty
//   - MATLAB square's duty, which is a percentage, so Duty(0.25) is MATLAB 25
func Duty(duty float64) (option Option) {
	option = func(c *config) {
		c.duty = duty
		c.given[optionDuty] = true
	}
	return
}

// Bandwidth sets GaussPulse's bandwidth as a fraction of its centre frequency fc:
// its spectrum falls to BandwidthLevel at fc·(1 ± bw/2).
// It's 0.5 by default, and must be above 0.
//
// Units: bw is a fraction of fc
//
// Equivalent to:
//   - scipy.signal.gausspulse bw
//   - MATLAB gauspuls bw
func Bandwidth(bw float64) (option Option) {
	option = func(c *config) {
		c.bandwidth = bw
		c.given[optionBandwidth] = true
	}
	return
}

// BandwidthLevel sets the level below its peak where GaussPulse's spectrum is Bandwidth wide.
// It's -6 dB by default, and must be below 0.
//
// Units: levelDB is in dB, negative
//
// Equivalent to:
//   - scipy.signal.gausspulse bwr
//   - MATLAB gauspuls bwr
func BandwidthLevel(levelDB float64) (option Option) {
	option = func(c *config) {
		c.bandwidthLevel = levelDB
		c.given[optionBandwidthLevel] = true
	}
	return
}

// CutoffLevel sets the level below its peak where GaussPulseCutoff finds the envelope.
// It's -60 dB by default, and must be below 0.
//
// Units: levelDB is in dB, negative
//
// Equivalent to:
//   - scipy.signal.gausspulse tpr
//   - MATLAB gauspuls tpr
func CutoffLevel(levelDB float64) (option Option) {
	option = func(c *config) {
		c.cutoffLevel = levelDB
		c.given[optionCutoffLevel] = true
	}
	return
}

// Seed makes a noise signal repeatable: the same seed gives the same samples, this works across all Go versions.
// If not provided, a noise is drawn from math/rand/v2's global generator, and differs on every call.
//
// Equivalent to:
//   - MATLAB dsp.ColoredNoise RandomStream "mt19937ar with seed" with Seed.
//     This is an equivalent concept, there is no value equivalence,
//     using the same seed in tukey and matlab will not produce the same signal.
func Seed(seed uint64) (option Option) {
	option = func(c *config) {
		c.seed = seed
		c.given[optionSeed] = true
	}
	return
}

// Kasdin colours noise by passing white noise through Kasdin's filter, (1-z^-1)^(-alpha/2), at full length.
// It's the default option.
// The spectrum follows 1/f^alpha down to the lowest frequency, up to about fs/4.
// The filter starts from rest, so for an alpha near 1 the first samples are quiter that the rest.
//
// Equivalent to:
//   - MATLAB dsp.ColoredNoise, which truncates the filter, so its low-frequency slope differs
func Kasdin() (option Option) {
	option = func(c *config) {
		c.noise = noiseKasdin
		c.given[optionKasdin] = true
	}
	return
}

// KasdinTaps colours noise by Kasdin's filter truncated to m coefficients in the same way as matlab.
// For an alpha above 0 it truncates the filter's inverse, (1 - z^-1)^(alpha/2), and runs it as an all-pole filter.
// For an alpha below 0 it truncates the filter itself and runs it as an FIR filter.
// Below about fs/m the spectrum departs from 1/f^alpha.
// m must be at least 1.
//
// Units: m is a count of coefficients
//
// Equivalent to:
//   - MATLAB dsp.ColoredNoise with Color "custom", which is KasdinTaps(64) for an alpha above 0,
//     and KasdinTaps(256) below, except at an alpha of 1 or 2, where it uses its own pink or brown filter
func KasdinTaps(m int) (option Option) {
	option = func(c *config) {
		c.noise = noiseKasdinTaps
		c.taps = m
		c.given[optionKasdinTaps] = true
	}
	return
}

// FFTShaping colours noise by scaling a white noise spectrum by (2πf)^(-alpha/2), with f as a fraction of the sample rate.
// The spectrum follows 1/f^alpha at every frequency up to fs/2, with nothing at 0Hz.
// It matches Kasdin's level at low frequencies.
// The noise is periodic so it has no start-up transient and loops without a jump.
//
// Equivalent to:
//   - MATLAB and scipy have no equivalent
func FFTShaping() (option Option) {
	option = func(c *config) {
		c.noise = noiseFFTShaping
		c.given[optionFFTShaping] = true
	}
	return
}

// optionKind identifies an Option, for checking which apply to a waveform.
type optionKind int

const (
	optionLinear optionKind = iota
	optionQuadratic
	optionLogarithmic
	optionHyperbolic
	optionVertexAtT1
	optionPhase
	optionDuty
	optionBandwidth
	optionBandwidthLevel
	optionCutoffLevel
	optionWidth
	optionSkew
	optionSeed
	optionKasdin
	optionKasdinTaps
	optionFFTShaping
	optionCount // the number of options, keep last
)

// optionNames names each option, for error messages.
var optionNames = [optionCount]string{
	optionLinear:         "Linear",
	optionQuadratic:      "Quadratic",
	optionLogarithmic:    "Logarithmic",
	optionHyperbolic:     "Hyperbolic",
	optionVertexAtT1:     "VertexAtT1",
	optionPhase:          "Phase",
	optionDuty:           "Duty",
	optionBandwidth:      "Bandwidth",
	optionBandwidthLevel: "BandwidthLevel",
	optionCutoffLevel:    "CutoffLevel",
	optionWidth:          "Width",
	optionSkew:           "Skew",
	optionSeed:           "Seed",
	optionKasdin:         "Kasdin",
	optionKasdinTaps:     "KasdinTaps",
	optionFFTShaping:     "FFTShaping",
}

// optionSet is a set of options, where optionSet[o] is whether o is in it.
type optionSet [optionCount]bool

// without names the options in s that aren't in other.
func (s optionSet) without(other optionSet) (names []string) {
	for o := range optionCount {
		if s[o] && !other[o] {
			names = append(names, optionNames[o])
		}
	}
	return
}

// sweep is how Chirp's frequency changes from f0 to f1.
type sweep int

const (
	sweepLinear sweep = iota
	sweepQuadratic
	sweepLogarithmic
	sweepHyperbolic
)

// noiseMethod is how coloured noise is shaped from white noise
type noiseMethod int

const (
	noiseKasdin noiseMethod = iota
	noiseKasdinTaps
	noiseFFTShaping
)

// config is a waveform's settings, built from Options.
type config struct {
	sweep          sweep
	noise          noiseMethod
	vertexAtT1     bool
	phase          float64   // in degrees
	duty           float64   // a fraction of the period, given only with duty
	bandwidth      float64   // a fraction of fc, given only with Bandwidth
	bandwidthLevel float64   // in dB, given only with BandwidthLevel
	cutoffLevel    float64   // in dB, given only with CutoffLevel
	width          float64   // in seconds, given only with Width
	skew           float64   // a fraction of half the width, given only with Skew
	seed           uint64    // given only with Seed
	taps           int       // a count of coefficients, given only with KasdinTaps
	given          optionSet // which options were passed, so a waveform can reject the rest
}

// newConfig builds a waveform's settings from opts,
// returning ErrInvalidOption for any option not in accepted.
func newConfig(waveform string, opts []Option, accepted optionSet) (cfg config, err error) {
	for _, opt := range opts {
		opt(&cfg)
	}
	if rejected := cfg.given.without(accepted); len(rejected) > 0 {
		err = fmt.Errorf("%w: %s doesn't apply to %s", ErrInvalidOption, strings.Join(rejected, ", "), waveform)
	}
	return
}

// Width sets a pulse's width, centred on t = 0:
// RectPuls's, or the base of TriPuls's triangle.
// It's 1 second by default, and must be above 0 and finite.
//
// Units: width seconds
//
// Equivalent to:
//   - matlab rectpuls and tripuls w
func Width(width float64) (option Option) {
	option = func(c *config) {
		c.width = width
		c.given[optionWidth] = true
	}
	return
}

// Skew sets where TriPuls peaks, at s·w/2 for Width w:
// 0 is symmetric, -1 jumps to its peak at -w/2 and falls from there, and 1 rises to its peak and drops at w/2.
// It's 0 by default, and must be between -1 and 1.
//
// Units: s is a fraction of half the width
//
// Equivalent to:
//   - matlab tripuls s
func Skew(s float64) (option Option) {
	option = func(c *config) {
		c.skew = s
		c.given[optionSkew] = true
	}
	return
}
