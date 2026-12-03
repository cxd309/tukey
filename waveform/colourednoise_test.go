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

// The Welch spectrum follows each method's one-sided density, from 8 bins up to 0.45 of fs:
// 2·|2 sin(πf)|^-alpha for Kasdin, and 2·(2πf)^-alpha for FFTShaping.
// The log of their ratio is fitted with a line, whose mean and slope should both be 0.
// Measured: worst mean 0.0029 and slope 0.013 at seeds 1 to 4, for both methods.
// That's the white noise's own scatter, as each method is exact and the ratio the same for every alpha.
func TestColouredNoiseSpectrum(t *testing.T) {
	const n, segment = 1 << 16, 1024
	hann, err := window.Hann(segment, window.Periodic())
	require.NoError(t, err)
	methods := []struct {
		name    string
		option  Option
		density func(f, alpha float64) float64
	}{
		{"Kasdin", Kasdin(), func(f, alpha float64) float64 { return 2 * math.Pow(2*math.Sin(math.Pi*f), -alpha) }},
		{"FFTShaping", FFTShaping(), func(f, alpha float64) float64 { return 2 * math.Pow(2*math.Pi*f, -alpha) }},
	}
	for _, method := range methods {
		for _, alpha := range []float64{-2, -1.5, -1, -0.5, 0, 0.5, 1, 1.5, 2} {
			for seed := uint64(1); seed <= 4; seed++ {
				x, err := ColouredNoise(n, alpha, Seed(seed), method.option)
				require.NoError(t, err)
				psd, err := dsp.Welch(x, 1, hann)
				require.NoError(t, err)
				var logF, logRatio []float64
				for i, f := range psd.Frequencies {
					if f < 8.0/segment || f > 0.45 {
						continue
					}
					logF = append(logF, math.Log10(f))
					logRatio = append(logRatio, math.Log10(psd.Power[i]/method.density(f, alpha)))
				}
				mean, slope := lineFit(logF, logRatio)
				assert.InDelta(t, 0, mean, 0.02, "%s, alpha %g, seed %d: level", method.name, alpha, seed)
				assert.InDelta(t, 0, slope, 0.05, "%s, alpha %g, seed %d: slope", method.name, alpha, seed)
			}
		}
	}
}

// Kasdin starts from rest, so its first sample is quieter than later ones, while FFTShaping's noise is periodic and has no start.
// Over 4000 seeds at alpha = 0.9, the variance of x[0] is compared with that of x[128], of 256 samples.
// Measured: 0.48 for Kasdin and 0.97 for FFTShaping, whose estimate has a standard error of about 0.03.
func TestColouredNoiseStartUp(t *testing.T) {
	const runs, n = 4000, 256
	ratio := func(method Option) float64 {
		var first, middle float64
		for seed := uint64(1); seed <= runs; seed++ {
			x, err := ColouredNoise(n, 0.9, Seed(seed), method)
			require.NoError(t, err)
			first += x[0] * x[0]
			middle += x[n/2] * x[n/2]
		}
		return first / middle
	}
	assert.Less(t, ratio(Kasdin()), 0.7, "Kasdin")
	assert.InDelta(t, 1, ratio(FFTShaping()), 0.15, "FFTShaping")
}

// Kasdin is the default, and of several methods the last given wins.
func TestColouredNoiseMethod(t *testing.T) {
	colour := func(opts ...Option) []float64 {
		x, err := ColouredNoise(1000, 1, append([]Option{Seed(9)}, opts...)...)
		require.NoError(t, err)
		return x
	}
	kasdin, fftShaped, truncated := colour(Kasdin()), colour(FFTShaping()), colour(KasdinTaps(64))
	assert.NotEqual(t, kasdin, fftShaped)
	assert.NotEqual(t, kasdin, truncated)
	assert.Equal(t, kasdin, colour())
	assert.Equal(t, fftShaped, colour(Kasdin(), FFTShaping()))
	assert.Equal(t, kasdin, colour(FFTShaping(), Kasdin()))
	assert.Equal(t, truncated, colour(FFTShaping(), KasdinTaps(64)))
	assert.Equal(t, fftShaped, colour(KasdinTaps(0), FFTShaping()), "an m that isn't used isn't checked")
}

// KasdinTaps(64) above an alpha of 0, and KasdinTaps(256) below, match the statistics measured from MATLAB R2025a's
// dsp.ColoredNoise with Color "custom", which truncates the filter the same way, over 20 seeds of 2^16 samples.
// Each is the mean over the seeds of a Welch spectrum with a 4096-sample periodic Hann window, fs = 1:
// the fitted log-log slope from 8 bins up to fs/4, the slope from 8 bins up to fs/128 where the truncation shows,
// and the density around fs/6 as a fraction of white noise's.
// The bounds are about 3 standard errors of the difference between the two means.
// Measured: worst differences 0.004 in the whole slope, 0.049 in the low slope at alpha = -2, and 0.016 in the level.
func TestColouredNoiseKasdinTapsMATLAB(t *testing.T) {
	const n, segment, seeds = 1 << 16, 4096, 20
	hann, err := window.Hann(segment, window.Periodic())
	require.NoError(t, err)
	tests := []struct {
		alpha                float64
		m                    int
		wholeSlope, lowSlope float64
		level                float64
	}{
		{0.5, 64, -0.496, -0.620, 0.987},
		{1.5, 64, -1.466, -1.760, 1.002},
		{-1, 256, 0.973, 0.986, 0.989},
		{-2, 256, 1.947, 2.044, 1.006},
	}
	for _, test := range tests {
		var wholeSlope, lowSlope, level float64
		for seed := uint64(1); seed <= seeds; seed++ {
			x, err := ColouredNoise(n, test.alpha, Seed(seed), KasdinTaps(test.m))
			require.NoError(t, err)
			psd, err := dsp.Welch(x, 1, hann)
			require.NoError(t, err)
			var wholeF, wholeP, lowF, lowP []float64
			var sixth float64
			var count int
			for i, f := range psd.Frequencies {
				logF, logP := math.Log10(f), math.Log10(psd.Power[i])
				if f >= 8.0/segment && f <= 0.25 {
					wholeF, wholeP = append(wholeF, logF), append(wholeP, logP)
				}
				if f >= 8.0/segment && f <= 1.0/128 {
					lowF, lowP = append(lowF, logF), append(lowP, logP)
				}
				if math.Abs(f-1.0/6) < 0.01 {
					sixth += psd.Power[i]
					count++
				}
			}
			_, slope := lineFit(wholeF, wholeP)
			wholeSlope += slope / seeds
			_, slope = lineFit(lowF, lowP)
			lowSlope += slope / seeds
			level += sixth / float64(count) / 2 / seeds // white noise's one-sided density is 2
		}
		assert.InDelta(t, test.wholeSlope, wholeSlope, 0.02, "alpha %g: slope up to fs/4", test.alpha)
		assert.InDelta(t, test.lowSlope, lowSlope, 0.15, "alpha %g: slope up to fs/128", test.alpha)
		assert.InDelta(t, test.level, level, 0.05, "alpha %g: level at fs/6", test.alpha)
	}
}

// KasdinTaps needs at least 1 coefficient.
func TestColouredNoiseInvalidTaps(t *testing.T) {
	for _, m := range []int{0, -1, math.MinInt} {
		_, err := ColouredNoise(10, 1, KasdinTaps(m))
		assert.ErrorIs(t, err, ErrInvalidLength, "m %d", m)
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

// ColouredNoise takes Seed, Kasdin, FFTShaping and KasdinTaps only.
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

// Each wrapper is ColouredNoise at its alpha exactly, with every method.
func TestColouredNoiseWrappers(t *testing.T) {
	wrappers := []struct {
		name  string
		alpha float64
		noise func(n int, opts ...Option) ([]float64, error)
	}{
		{"PinkNoise", 1, PinkNoise},
		{"BrownNoise", 2, BrownNoise},
		{"BlueNoise", -1, BlueNoise},
		{"VioletNoise", -2, VioletNoise},
	}
	for _, wrapper := range wrappers {
		for _, method := range []Option{Kasdin(), KasdinTaps(64), FFTShaping()} {
			x, err := wrapper.noise(1000, Seed(3), method)
			require.NoError(t, err, wrapper.name)
			want, err := ColouredNoise(1000, wrapper.alpha, Seed(3), method)
			require.NoError(t, err, wrapper.name)
			assert.Equal(t, want, x, wrapper.name)
		}
		x, err := wrapper.noise(0)
		require.NoError(t, err, wrapper.name)
		assert.NotNil(t, x, wrapper.name)
		assert.Empty(t, x, wrapper.name)
		_, err = wrapper.noise(-1)
		assert.ErrorIs(t, err, ErrInvalidLength, wrapper.name)
		_, err = wrapper.noise(10, KasdinTaps(0))
		assert.ErrorIs(t, err, ErrInvalidLength, wrapper.name)
		_, err = wrapper.noise(10, Phase(90))
		assert.ErrorIs(t, err, ErrInvalidOption, wrapper.name)
	}
}

// Kasdin, FFTShaping and KasdinTaps apply to coloured noise only.
func TestNoiseMethodInvalidElsewhere(t *testing.T) {
	for _, opt := range []Option{Kasdin(), FFTShaping(), KasdinTaps(64)} {
		_, err := Tone([]float64{0}, 440, opt)
		assert.ErrorIs(t, err, ErrInvalidOption, "Tone")
		_, err = Chirp([]float64{0}, 1, 1, 2, opt)
		assert.ErrorIs(t, err, ErrInvalidOption, "Chirp")
	}
}
