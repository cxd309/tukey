package waveform

import (
	"math"
	"testing"

	"github.com/cxd309/tukey/dsp"
	"github.com/cxd309/tukey/window"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// At an alpha of 0 the filter is 1, so the noise is WhiteNoise's exactly.
func TestColouredNoiseWhite(t *testing.T) {
	x, err := ColouredNoise(1000, 0, Seed(5))
	require.NoError(t, err)
	white, err := WhiteNoise(1000, Seed(5))
	require.NoError(t, err)
	assert.Equal(t, white, x)
}

// At an alpha of 2 the noise is a random walk of the same seed's white noise,
// and at -2 its first difference, to within the FFT's rounding relative to the peak.
// Measured: worst 9.7e-16 of the peak, for the random walk.
func TestColouredNoiseBrownViolet(t *testing.T) {
	const n = 4096
	white, err := WhiteNoise(n, Seed(5))
	require.NoError(t, err)
	walk := dsp.CumSum(white)
	difference := make([]float64, n)
	difference[0] = white[0]
	for k := 1; k < n; k++ {
		difference[k] = white[k] - white[k-1]
	}
	for _, test := range []struct {
		alpha float64
		want  []float64
	}{{2, walk}, {-2, difference}} {
		x, err := ColouredNoise(n, test.alpha, Seed(5))
		require.NoError(t, err)
		peak := 0.0
		for _, v := range test.want {
			peak = max(peak, math.Abs(v))
		}
		for k := range x {
			assert.InDelta(t, test.want[k], x[k], 2e-15*peak, "alpha %g, sample %d", test.alpha, k)
		}
	}
}

// The Welch spectrum follows the filter's density, 2·|2 sin(πf)|^-alpha one-sided, from 8 bins up to 0.45 of fs.
// The log of their ratio is fitted with a line, whose mean and slope should both be 0.
// Measured: worst mean 0.0029 and slope 0.013 at seeds 1 to 4.
// That's the white noise's own scatter, as the filter is exact and the ratio the same for every alpha.
func TestColouredNoiseSpectrum(t *testing.T) {
	const n, segment = 1 << 16, 1024
	hann, err := window.Hann(segment, window.Periodic())
	require.NoError(t, err)
	for _, alpha := range []float64{-2, -1.5, -1, -0.5, 0, 0.5, 1, 1.5, 2} {
		for seed := uint64(1); seed <= 4; seed++ {
			x, err := ColouredNoise(n, alpha, Seed(seed))
			require.NoError(t, err)
			psd, err := dsp.Welch(x, 1, hann)
			require.NoError(t, err)
			var logF, logRatio []float64
			for i, f := range psd.Frequencies {
				if f < 8.0/segment || f > 0.45 {
					continue
				}
				density := 2 * math.Pow(2*math.Sin(math.Pi*f), -alpha)
				logF = append(logF, math.Log10(f))
				logRatio = append(logRatio, math.Log10(psd.Power[i]/density))
			}
			mean, slope := lineFit(logF, logRatio)
			assert.InDelta(t, 0, mean, 0.02, "alpha %g, seed %d: level", alpha, seed)
			assert.InDelta(t, 0, slope, 0.05, "alpha %g, seed %d: slope", alpha, seed)
		}
	}
}

// The same seed repeats the same samples, and no seed gives different ones each call.
func TestColouredNoiseSeed(t *testing.T) {
	x, err := ColouredNoise(1000, 0.5, Seed(7))
	require.NoError(t, err)
	again, err := ColouredNoise(1000, 0.5, Seed(7))
	require.NoError(t, err)
	assert.Equal(t, x, again)

	first, err := ColouredNoise(1000, 0.5)
	require.NoError(t, err)
	second, err := ColouredNoise(1000, 0.5)
	require.NoError(t, err)
	assert.NotEqual(t, first, second)
}

func TestColouredNoiseEmpty(t *testing.T) {
	for _, alpha := range []float64{0, 1, -2} {
		x, err := ColouredNoise(0, alpha, Seed(1))
		require.NoError(t, err)
		assert.NotNil(t, x)
		assert.Empty(t, x)
	}
}

func TestColouredNoiseInvalidAlpha(t *testing.T) {
	for _, alpha := range []float64{math.NaN(), math.Inf(1), math.Inf(-1), math.Nextafter(2, 3), math.Nextafter(-2, -3)} {
		_, err := ColouredNoise(10, alpha)
		assert.ErrorIs(t, err, ErrInvalidParameter, "alpha %g", alpha)
	}
	for _, alpha := range []float64{-2, 2} {
		_, err := ColouredNoise(10, alpha)
		assert.NoError(t, err, "alpha %g", alpha)
	}
}

func TestColouredNoiseInvalidLength(t *testing.T) {
	for _, n := range []int{-1, math.MinInt} {
		_, err := ColouredNoise(n, 1)
		assert.ErrorIs(t, err, ErrInvalidLength, "n %d", n)
	}
}

// ColouredNoise takes Seed only.
func TestColouredNoiseInvalidOption(t *testing.T) {
	for _, opt := range []Option{Phase(90), Duty(0.5), Width(1)} {
		_, err := ColouredNoise(10, 1, opt)
		assert.ErrorIs(t, err, ErrInvalidOption)
	}
}

// lineFit is the least-squares line through (x, y), given by its mean y and its slope.
func lineFit(x, y []float64) (mean, slope float64) {
	var meanX float64
	for i := range x {
		meanX += x[i]
		mean += y[i]
	}
	meanX /= float64(len(x))
	mean /= float64(len(y))
	var covariance, spread float64
	for i := range x {
		covariance += (x[i] - meanX) * (y[i] - mean)
		spread += (x[i] - meanX) * (x[i] - meanX)
	}
	slope = covariance / spread
	return
}
