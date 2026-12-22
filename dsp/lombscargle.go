package dsp

import (
	"fmt"
	"math"
	"slices"

	"github.com/cxd309/tukey/internal/floats"
)

// LombScargle returns the power spectrum of x, sampled at uneven times, at the given frequencies.
// For each frequency it finds the sine that best fits x, by least squares,
// and its power is how much of x's mean square that sine accounts for.
// It suits data with gaps or jitter, with no need to fill or resample it first.
// The mean of x is subtracted first, so the power at 0 Hz is 0.
// Power is a density unless ScalingSpectrum or ScalingNormalized is given.
//
//	psd, err := dsp.LombScargle(x, times, frequencies)
//
// Uneven samples have no bins of their own and no Nyquist frequency.
// Space the frequencies more closely than 1/duration, so that no peak falls between them.
// With ScalingSpectrum a sine of amplitude A gives A²/2, if the samples cover its whole cycle evenly.
// If they miss part of the cycle, the samples' mean isn't the signal's, and FittedMean allows for that.
// A NaN or infinite sample spoils the whole spectrum, so leave it out, along with its time.
//
// Options:
//   - ScalingDensity (default) gives power per Hz,
//     ScalingSpectrum gives power, and
//     ScalingNormalized gives the share of x's variance, from 0 to 1
//   - FittedMean fits the mean along with each sine, where by default it's subtracted first
//
// Units:
//   - times are in seconds
//   - frequencies are in Hz
//   - Power unit depends on the scaling option used:
//     x's unit² per Hz (ScalingDensity),
//     x's unit² (ScalingSpectrum),
//     dimensionless (ScalingNormalized).
//
// Returns:
//   - ErrInvalidLength for:
//     times that aren't x's length, or
//     no frequencies.
//   - ErrSignalTooShort for an x shorter than 2.
//   - ErrInvalidSamplePoints for times that aren't finite and strictly increasing.
//   - ErrInvalidParameter for a NaN or infinite frequency.
//   - ErrInvalidOption for an option not in ScalingDensity, ScalingSpectrum, ScalingNormalized or FittedMean.
//
// Equivalent to:
//   - scipy.signal.lombscargle(times, x - x.mean(), 2π·frequencies), multiplied by 2/fs for a density or 2/n for power,
//     where fs is the average sample rate, (n-1)/duration
//   - MATLAB plomb(x, times, frequencies), and 'power' for ScalingSpectrum
func LombScargle(x, times, frequencies []float64, opts ...SpectralOption) (spectrum Spectrum, err error) {
	var cfg spectralConfig
	if err = cfg.apply("LombScargle", opts, optionScaling, optionScalingNormalized, optionFittedMean); err != nil {
		return
	}
	if err = checkUnevenSamples(x, times, frequencies); err != nil {
		return
	}

	centred := detrendConstant(x)
	if slices.Min(x) == slices.Max(x) {
		clear(centred) // a constant can differ from its rounded mean, which would leave rounding error to fit
	}
	elapsed := make([]float64, len(times))
	for i, t := range times {
		elapsed[i] = t - times[0]
	}
	scale := unevenScale(centred, elapsed, cfg.scaling)
	cos, sin := make([]float64, len(x)), make([]float64, len(x))
	spectrum = Spectrum{Frequencies: append([]float64(nil), frequencies...), Power: make([]float64, len(frequencies))}
	for k, f := range frequencies {
		for i, t := range elapsed {
			sin[i], cos[i] = sincosCycles(f, t)
		}
		if cfg.fittedMean {
			// a fit with a mean is a fit of what's left of each sine without its own
			cos, sin = detrendConstant(cos), detrendConstant(sin)
		}
		spectrum.Power[k] = fittedSquares(centred, cos, sin) * scale
		if cfg.scaling == scalingNormalized {
			spectrum.Power[k] = min(spectrum.Power[k], 1) // rounding can take it just past
		}
	}
	return
}

// checkUnevenSamples returns an error if LombScargle can't use its inputs.
func checkUnevenSamples(x, times, frequencies []float64) (err error) {
	switch {
	case len(times) != len(x):
		return fmt.Errorf("%w: %d times for x of length %d, must be the same", ErrInvalidLength, len(times), len(x))
	case len(x) < 2:
		return fmt.Errorf("%w: x of length %d, must be at least 2", ErrSignalTooShort, len(x))
	case len(frequencies) == 0:
		return fmt.Errorf("%w: no frequencies", ErrInvalidLength)
	case !allFinite(frequencies):
		return fmt.Errorf("%w: a NaN or infinite frequency", ErrInvalidParameter)
	case !allFinite(times):
		return fmt.Errorf("%w: a NaN or infinite time", ErrInvalidSamplePoints)
	}
	for i := 1; i < len(times); i++ {
		if times[i] <= times[i-1] {
			return fmt.Errorf("%w: times must be strictly increasing, times[%d] = %g and times[%d] = %g", ErrInvalidSamplePoints, i-1, times[i-1], i, times[i])
		}
	}
	return
}

// unevenScale is what a sum of squares is multiplied by to give power, for centred sampled at elapsed seconds.
func unevenScale(centred, elapsed []float64, scaling spectralScaling) (scale float64) {
	switch scaling {
	case scalingSpectrum:
		return 1 / float64(len(centred))
	case scalingNormalized:
		return 1 / floats.Dot(centred, centred)
	}
	return elapsed[len(elapsed)-1] / float64(len(elapsed)-1) // 1 over the average sample rate
}

// sincosCycles is the sine and cosine of f·t cycles.
// The angle is reduced to a fraction of a cycle before it's rounded, with the product's rounding error found by FMA,
// as rounding an angle of thousands of radians would cost about 1e-13.
func sincosCycles(f, t float64) (sin, cos float64) {
	cycles := float64(f * t)
	lost := math.FMA(f, t, -cycles)
	return math.Sincos(2 * math.Pi * (cycles - math.Trunc(cycles) + lost))
}

// fittedSquares is the sum of squares of the least-squares fit of cos and sin to x.
// Turning the pair through the right angle makes them independent, so each one's part of the fit is found on its own.
// One that's 0 to within rounding is left out, as its part would be rounding error over rounding error.
// That's the sine at 0 Hz, and at half the sample rate of even samples.
func fittedSquares(x, cos, sin []float64) (squares float64) {
	var difference, product float64
	for i, c := range cos {
		s := sin[i]
		difference += (c - s) * (c + s)
		product += c * s
	}
	turnSin, turnCos := math.Sincos(math.Atan2(2*product, difference) / 2)

	var major, minor, xMajor, xMinor float64
	for i, v := range x {
		a := cos[i]*turnCos + sin[i]*turnSin
		b := sin[i]*turnCos - cos[i]*turnSin
		major += a * a
		minor += b * b
		xMajor += v * a
		xMinor += v * b
	}
	rounding := floats.Epsilon * float64(len(x))
	if major > rounding {
		squares += xMajor * xMajor / major
	}
	if minor > rounding {
		squares += xMinor * xMinor / minor
	}
	return
}
