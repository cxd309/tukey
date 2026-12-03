package waveform

import (
	"math"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// n = 0 gives an empty, non-nil slice, seeded or not.
func TestWhiteNoiseEmpty(t *testing.T) {
	for _, opts := range [][]Option{nil, {Seed(1)}} {
		x, err := WhiteNoise(0, opts...)
		require.NoError(t, err)
		assert.NotNil(t, x)
		assert.Empty(t, x)
	}
}

// Seed(1) gives these samples in every Go version, as math/rand/v2 pins PCG's and NormFloat64's outputs.
// If this fails, the generator or how Seed seeds it has changed, and every seeded noise with it.
func TestWhiteNoisePinned(t *testing.T) {
	x, err := WhiteNoise(5, Seed(1))
	require.NoError(t, err)
	want := []float64{-0.8024826241110656, 0.424707052949676, -0.4985070978632815, -0.9872764577745818, 0.4770185009670911}
	assert.Equal(t, want, x)
}

// The same seed repeats the same samples, and a longer noise starts with the shorter one's,
// while a different seed, or none, gives different samples.
func TestWhiteNoiseSeed(t *testing.T) {
	x, err := WhiteNoise(1000, Seed(7))
	require.NoError(t, err)
	again, err := WhiteNoise(1000, Seed(7))
	require.NoError(t, err)
	assert.Equal(t, x, again)

	longer, err := WhiteNoise(2000, Seed(7))
	require.NoError(t, err)
	assert.Equal(t, x, longer[:1000])

	other, err := WhiteNoise(1000, Seed(8))
	require.NoError(t, err)
	assert.NotEqual(t, x, other)

	first, err := WhiteNoise(1000)
	require.NoError(t, err)
	second, err := WhiteNoise(1000)
	require.NoError(t, err)
	assert.NotEqual(t, first, second)
}

// Over 10^5 samples, the mean is 0, the variance 1 and neighbouring samples uncorrelated,
// each within 5 standard errors, for several seeds and unseeded.
func TestWhiteNoiseStatistics(t *testing.T) {
	const n = 100000
	stderr := 1 / math.Sqrt(n)
	for _, opts := range [][]Option{{Seed(1)}, {Seed(2)}, {Seed(3)}, nil} {
		x, err := WhiteNoise(n, opts...)
		require.NoError(t, err)
		mean, variance, lag1 := moments(x)
		assert.InDelta(t, 0, mean, 5*stderr, "mean")
		assert.InDelta(t, 1, variance, 5*math.Sqrt2*stderr, "variance")
		assert.InDelta(t, 0, lag1, 5*stderr, "lag-1 correlation")
	}
}

func TestWhiteNoiseInvalidLength(t *testing.T) {
	for _, n := range []int{-1, math.MinInt} {
		_, err := WhiteNoise(n)
		assert.ErrorIs(t, err, ErrInvalidLength, "n %d", n)
	}
}

// WhiteNoise takes Seed only.
func TestWhiteNoiseInvalidOption(t *testing.T) {
	for _, opt := range []Option{Phase(90), Duty(0.5), Width(1), Kasdin(), FFTShaping(), KasdinTaps(64)} {
		_, err := WhiteNoise(10, opt)
		assert.ErrorIs(t, err, ErrInvalidOption)
	}
}

// Seed doesn't apply to the deterministic waveforms.
func TestSeedInvalidElsewhere(t *testing.T) {
	_, err := Chirp([]float64{0}, 1, 1, 2, Seed(1))
	assert.ErrorIs(t, err, ErrInvalidOption, "Chirp")
	_, err = Tone([]float64{0}, 440, Seed(1))
	assert.ErrorIs(t, err, ErrInvalidOption, "Tone")
	_, err = Square([]float64{0}, Seed(1))
	assert.ErrorIs(t, err, ErrInvalidOption, "Square")
	_, err = RectPuls([]float64{0}, Seed(1))
	assert.ErrorIs(t, err, ErrInvalidOption, "RectPuls")
}

// moments is x's mean, its variance about that mean, and the correlation of each sample with the next.
func moments(x []float64) (mean, variance, lag1 float64) {
	for _, xi := range x {
		mean += xi
	}
	mean /= float64(len(x))
	var covariance float64
	for i, xi := range x {
		d := xi - mean
		variance += d * d
		if i > 0 {
			covariance += d * (x[i-1] - mean)
		}
	}
	lag1 = covariance / variance
	variance /= float64(len(x))
	return
}
