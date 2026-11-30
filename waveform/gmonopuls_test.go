package waveform

import (
	"math"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// An empty t gives an empty, non-nil slice.
func TestGMonoPulsEmpty(t *testing.T) {
	x, err := GMonoPuls([]float64{}, 1e3)
	require.NoError(t, err)
	assert.NotNil(t, x)
	assert.Empty(t, x)
}

// It's -1 at t = -1/(2π·fc), 0 at t = 0, and 1 at t = 1/(2π·fc), for every fc.
func TestGMonoPulsPeaks(t *testing.T) {
	for _, fc := range []float64{1, 1e3, 2e9} {
		peak := 1 / (2 * math.Pi * fc)
		x, err := GMonoPuls([]float64{-peak, 0, peak}, fc)
		require.NoError(t, err)
		assert.InDeltaSlice(t, []float64{-1, 0, 1}, x, 1.2e-16, "fc %g", fc)
	}
}

// It's the formula, 2√e·π·fc·t·exp(-2·(π·fc·t)²).
func TestGMonoPulsFormula(t *testing.T) {
	const fc = 1e3
	for i := -40; i <= 40; i++ {
		ti := float64(i) * 5e-5
		u := math.Pi * fc * ti
		want := 2 * math.Sqrt(math.E) * u * math.Exp(-2*u*u)
		x, err := GMonoPuls([]float64{ti}, fc)
		require.NoError(t, err)
		assert.InDelta(t, want, x[0], 1e-15, "t %g", ti)
	}
}

// It's odd in t, exactly.
func TestGMonoPulsOdd(t *testing.T) {
	times := []float64{1e-9, 3e-5, 1.5915e-4, 2.2e-4, 7e-4, 3e-3, 6e-3}
	negated := make([]float64, len(times))
	for i, ti := range times {
		negated[i] = -ti
	}
	x, err := GMonoPuls(times, 1e3)
	require.NoError(t, err)
	mirror, err := GMonoPuls(negated, 1e3)
	require.NoError(t, err)
	for i := range x {
		assert.Equal(t, -x[i], mirror[i], "t %g", times[i])
	}
}

// It depends on fc·t only, so scaling t by a power of 2 and fc by its inverse gives the same pulse, exactly.
func TestGMonoPulsScaling(t *testing.T) {
	times := []float64{-3e-4, -1e-4, 2e-5, 1.6e-4, 5e-4}
	scaled := make([]float64, len(times))
	for i, ti := range times {
		scaled[i] = ti * 1024
	}
	x, err := GMonoPuls(times, 1e3)
	require.NoError(t, err)
	y, err := GMonoPuls(scaled, 1e3/1024)
	require.NoError(t, err)
	assert.Equal(t, x, y)
}

// A NaN time gives NaN at that sample only, and an infinite time 0, the limit of the pulse.
func TestGMonoPulsNonFinite(t *testing.T) {
	x, err := GMonoPuls([]float64{0, math.NaN(), math.Inf(1), math.Inf(-1)}, 1e3)
	require.NoError(t, err)
	assert.Equal(t, 0.0, x[0])
	assert.True(t, math.IsNaN(x[1]), "x[1] is %g", x[1])
	assert.Equal(t, []float64{0, 0}, x[2:])
}

func TestGMonoPulsInvalidParameter(t *testing.T) {
	for _, fc := range []float64{0, -1e3, math.NaN(), math.Inf(1), math.Inf(-1)} {
		_, err := GMonoPuls([]float64{0}, fc)
		assert.ErrorIs(t, err, ErrInvalidParameter, "fc %g", fc)
	}
}
