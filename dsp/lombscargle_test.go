package dsp

import (
	"math"
	"slices"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// unevenTimes is n times about a second apart, each up to 0.4 s late.
func unevenTimes(n int) (times []float64) {
	times = make([]float64, n)
	for i, v := range noise(n, 30) {
		times[i] = float64(i) + 0.4*math.Abs(math.Sin(v))
	}
	return
}

// sineAt is offset + amplitude·sin(2π·f·t + 1) at each of times.
func sineAt(times []float64, f, amplitude, offset float64) (x []float64) {
	x = make([]float64, len(times))
	for i, t := range times {
		x[i] = offset + amplitude*math.Sin(2*math.Pi*f*t+1)
	}
	return
}

// Even samples at the FFT's bins give the periodogram with the mean removed, at even and odd lengths.
// That includes DC, and Nyquist, where the sine is 0 at every sample.
func TestLombScargleEvenIsPeriodogram(t *testing.T) {
	const fs = 8.0
	for _, n := range []int{64, 65} {
		x, times, boxcar := noise(n, 31), make([]float64, n), make([]float64, n)
		for i := range times {
			x[i] += 5
			times[i], boxcar[i] = float64(i)/fs, 1
		}
		for name, scaling := range map[string]SpectralOption{"density": ScalingDensity(), "spectrum": ScalingSpectrum()} {
			t.Run(name+"/"+map[bool]string{true: "even", false: "odd"}[n%2 == 0], func(t *testing.T) {
				want, err := Periodogram(x, fs, boxcar, scaling, SegmentDetrend(DetrendConstant()))
				require.NoError(t, err)
				got, err := LombScargle(x, times, want.Frequencies, scaling)
				require.NoError(t, err)
				assert.Equal(t, want.Frequencies, got.Frequencies)
				assert.InDeltaSlice(t, want.Power, got.Power, 1e-13*slices.Max(want.Power))
			})
		}
	}
}

// A sine of amplitude A reads about A²/2, below and well above half the average sample rate.
// The density is that times the duration, for the n samples over the average rate of n-1 in that duration.
func TestLombScargleSine(t *testing.T) {
	const n, amplitude = 2000, 3.0
	times := unevenTimes(n)
	duration := times[n-1] - times[0]
	for _, f := range []float64{0.123, 1.7} {
		x := sineAt(times, f, amplitude, 0)
		power, err := LombScargle(x, times, []float64{f}, ScalingSpectrum())
		require.NoError(t, err)
		assert.InEpsilon(t, amplitude*amplitude/2, power.Power[0], 0.01, "%g Hz", f)
		density, err := LombScargle(x, times, []float64{f})
		require.NoError(t, err)
		assert.InEpsilon(t, power.Power[0]*n*duration/(n-1), density.Power[0], 1e-14, "%g Hz", f)
	}
}

// Samples from only the top of each cycle have a mean that isn't the signal's.
// A fitted mean still explains all of a sine with an offset, where subtracting the samples' mean doesn't.
func TestLombScargleFittedMean(t *testing.T) {
	const f = 0.05
	var tops []float64
	for _, v := range unevenTimes(400) {
		if math.Sin(2*math.Pi*f*v+1) > 0 {
			tops = append(tops, v)
		}
	}
	x := sineAt(tops, f, 2, 10)
	fitted, err := LombScargle(x, tops, []float64{0, f}, ScalingNormalized(), FittedMean())
	require.NoError(t, err)
	assert.Zero(t, fitted.Power[0], "at 0 Hz the mean explains everything")
	assert.InDelta(t, 1, fitted.Power[1], 1e-12)
	subtracted, err := LombScargle(x, tops, []float64{f}, ScalingNormalized())
	require.NoError(t, err)
	assert.Less(t, subtracted.Power[0], 0.9)
}

// The share never passes 1, and doesn't depend on the signal's size or offset.
func TestLombScargleNormalized(t *testing.T) {
	frequencies := []float64{0.01, 0.13, 0.4}
	for n := 2; n < 60; n++ {
		times := unevenTimes(n)
		x := sineAt(times, 0.13, 1, 0)
		for _, opts := range [][]SpectralOption{{ScalingNormalized()}, {ScalingNormalized(), FittedMean()}} {
			got, err := LombScargle(x, times, frequencies, opts...)
			require.NoError(t, err)
			assert.LessOrEqual(t, slices.Max(got.Power), 1.0, "n=%d", n)
		}
	}
	times, x := unevenTimes(100), noise(100, 32)
	changed := make([]float64, len(x))
	for i, v := range x {
		changed[i] = 7 - 1e-6*v
	}
	want, err := LombScargle(x, times, frequencies, ScalingNormalized())
	require.NoError(t, err)
	got, err := LombScargle(changed, times, frequencies, ScalingNormalized())
	require.NoError(t, err)
	assert.InDeltaSlice(t, want.Power, got.Power, 1e-9)
}

// A constant has no power, and so no share of its variance.
// 0.1 isn't its own mean to rounding at some lengths, which mustn't be taken for a signal.
func TestLombScargleConstant(t *testing.T) {
	for n := 2; n < 60; n++ {
		times, x := unevenTimes(n), slices.Repeat([]float64{0.1}, n)
		power, err := LombScargle(x, times, []float64{0.01, 0.2})
		require.NoError(t, err)
		assert.Equal(t, []float64{0, 0}, power.Power, "n=%d", n)
		share, err := LombScargle(x, times, []float64{0.01, 0.2}, ScalingNormalized())
		require.NoError(t, err)
		assert.True(t, math.IsNaN(share.Power[0]) && math.IsNaN(share.Power[1]), "n=%d: %v", n, share.Power)
	}
}

// Only the time since the first sample matters, and a frequency's sign doesn't.
// These times are whole 64ths of a second, so moving them to a clock's 1.7e9 s is exact.
func TestLombScargleTimeOrigin(t *testing.T) {
	x, times, clock := noise(300, 33), unevenTimes(300), make([]float64, 300)
	for i, v := range times {
		times[i] = math.Round(v*64) / 64
		clock[i] = times[i] + 1.7e9
	}
	want, err := LombScargle(x, times, []float64{0.1, 0.37, 2.2})
	require.NoError(t, err)
	late, err := LombScargle(x, clock, []float64{0.1, 0.37, 2.2})
	require.NoError(t, err)
	assert.Equal(t, want.Power, late.Power)
	negative, err := LombScargle(x, times, []float64{-0.1, -0.37, -2.2})
	require.NoError(t, err)
	assert.InDeltaSlice(t, want.Power, negative.Power, 1e-14*slices.Max(want.Power))
}

// Angles of many cycles are reduced before they're rounded, so a whole number of extra cycles changes nothing.
func TestSincosCycles(t *testing.T) {
	for _, cycles := range []float64{0.125, -0.125, 0.3125, -0.8125} {
		wantSin, wantCos := math.Sincos(2 * math.Pi * cycles)
		for _, extra := range []float64{0, 1 << 20, 1 << 40} {
			sin, cos := sincosCycles(1, cycles+math.Copysign(extra, cycles))
			assert.Equal(t, wantSin, sin, "%g cycles and %g more", cycles, extra)
			assert.Equal(t, wantCos, cos, "%g cycles and %g more", cycles, extra)
		}
	}
	// 0.1·(1e9+1) rounds to a float64, and the part it loses, a few billionths of a cycle, has to be put back
	sin, _ := sincosCycles(0.1, 1e9+1)
	wantSin, _ := math.Sincos(2 * math.Pi * (0.1 + (1e9+1)*0x1.999999999999ap-58)) // 0.1 is this much above 1/10
	assert.InDelta(t, wantSin, sin, 1e-15)
}

func TestLombScargleDoesNotShareInputs(t *testing.T) {
	x, times, frequencies := noise(50, 34), unevenTimes(50), []float64{0.1, 0.2}
	got, err := LombScargle(x, times, frequencies)
	require.NoError(t, err)
	assert.Equal(t, noise(50, 34), x)
	assert.Equal(t, unevenTimes(50), times)
	frequencies[0] = 9
	assert.Equal(t, []float64{0.1, 0.2}, got.Frequencies)
}

func TestLombScargleInvalid(t *testing.T) {
	x, times, f := []float64{1, 2, 4, 3}, []float64{0, 1, 2.5, 3}, []float64{0.1, 0.2}
	nan, inf := math.NaN(), math.Inf(1)
	cases := []struct {
		name                  string
		x, times, frequencies []float64
		opts                  []SpectralOption
		want                  error
	}{
		{"too few times", x, times[:3], f, nil, ErrInvalidLength},
		{"too many times", x[:3], times, f, nil, ErrInvalidLength},
		{"no frequencies", x, times, nil, nil, ErrInvalidLength},
		{"no samples", nil, nil, f, nil, ErrSignalTooShort},
		{"one sample", x[:1], times[:1], f, nil, ErrSignalTooShort},
		{"repeated time", x, []float64{0, 1, 1, 2}, f, nil, ErrInvalidSamplePoints},
		{"decreasing times", x, []float64{0, 2, 1, 3}, f, nil, ErrInvalidSamplePoints},
		{"NaN time", x, []float64{0, 1, nan, 3}, f, nil, ErrInvalidSamplePoints},
		{"infinite last time", x, []float64{0, 1, 2, inf}, f, nil, ErrInvalidSamplePoints},
		{"NaN frequency", x, times, []float64{0.1, nan}, nil, ErrInvalidParameter},
		{"infinite frequency", x, times, []float64{inf}, nil, ErrInvalidParameter},
		{"Overlap", x, times, f, []SpectralOption{Overlap(1)}, ErrInvalidOption},
		{"NFFT", x, times, f, []SpectralOption{NFFT(8)}, ErrInvalidOption},
		{"AtFrequencies", x, times, f, []SpectralOption{AtFrequencies(f)}, ErrInvalidOption},
		{"TwoSided", x, times, f, []SpectralOption{TwoSided()}, ErrInvalidOption},
		{"SegmentDetrend", x, times, f, []SpectralOption{SegmentDetrend(DetrendLinear())}, ErrInvalidOption},
		{"AverageMedian", x, times, f, []SpectralOption{AverageMedian()}, ErrInvalidOption},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			_, err := LombScargle(c.x, c.times, c.frequencies, c.opts...)
			assert.ErrorIs(t, err, c.want)
		})
	}
	// and its own options don't apply to the others
	for name, option := range map[string]SpectralOption{"ScalingNormalized": ScalingNormalized(), "FittedMean": FittedMean()} {
		_, err := Periodogram(x, 1, []float64{1, 1, 1, 1}, option)
		assert.ErrorIs(t, err, ErrInvalidOption, "%s on Periodogram", name)
	}
}
