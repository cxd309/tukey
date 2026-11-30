package waveform

import (
	"math"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// An empty t gives an empty, non-nil slice.
func TestTriPulsEmpty(t *testing.T) {
	x, err := TriPuls([]float64{})
	require.NoError(t, err)
	assert.NotNil(t, x)
	assert.Empty(t, x)
}

// By default it's a symmetric triangle of base 1, peaking at 1 at t = 0, and 0 outside -0.5 to 0.5 and at ±∞.
func TestTriPulsDefault(t *testing.T) {
	x, err := TriPuls([]float64{-0.75, -0.5, -0.25, 0, 0.25, 0.5, 0.75, math.Inf(-1), math.Inf(1)})
	require.NoError(t, err)
	assert.Equal(t, []float64{0, 0, 0.5, 1, 0.5, 0, 0, 0, 0}, x)
}

// It peaks at exactly 1 at s·w/2, for every Skew s.
func TestTriPulsPeak(t *testing.T) {
	for _, s := range []float64{-1, -0.5, 0, 0.3, 0.75, 1} {
		x, err := TriPuls([]float64{s}, Width(2), Skew(s))
		require.NoError(t, err)
		assert.Equal(t, []float64{1}, x, "Skew %g", s)
	}
}

// At a Skew of ±1 it jumps at one end, and keeps its peak of 1 there.
func TestTriPulsFullSkew(t *testing.T) {
	x, err := TriPuls([]float64{-0.5, 0, 0.5, math.Nextafter(0.5, 1)}, Skew(1))
	require.NoError(t, err)
	assert.Equal(t, []float64{0, 0.5, 1, 0}, x)

	x, err = TriPuls([]float64{math.Nextafter(-0.5, -1), -0.5, 0, 0.5}, Skew(-1))
	require.NoError(t, err)
	assert.Equal(t, []float64{0, 1, 0.5, 0}, x)
}

// Negating both t and the Skew mirrors the pulse, exactly.
func TestTriPulsMirror(t *testing.T) {
	times := []float64{-0.6, -0.5, -0.31, -0.1, 0, 0.07, 0.2, 0.333, 0.5, 0.6}
	negated := make([]float64, len(times))
	for i, ti := range times {
		negated[i] = -ti
	}
	for _, s := range []float64{-1, -0.4, 0, 0.3, 1} {
		x, err := TriPuls(times, Width(1.1), Skew(s))
		require.NoError(t, err)
		mirror, err := TriPuls(negated, Width(1.1), Skew(-s))
		require.NoError(t, err)
		assert.Equal(t, x, mirror, "Skew %g", s)
	}
}

// A NaN time gives NaN at that sample only.
func TestTriPulsNaN(t *testing.T) {
	x, err := TriPuls([]float64{0, math.NaN()})
	require.NoError(t, err)
	assert.Equal(t, 1.0, x[0])
	assert.True(t, math.IsNaN(x[1]), "x[1] is %g", x[1])
}

func TestTriPulsInvalidParameter(t *testing.T) {
	cases := []struct {
		name string
		opt  Option
	}{
		{"zero Width", Width(0)},
		{"negative Width", Width(-1)},
		{"NaN Width", Width(math.NaN())},
		{"infinite Width", Width(math.Inf(1))},
		{"Skew above 1", Skew(1.5)},
		{"Skew below -1", Skew(math.Nextafter(-1, -2))},
		{"NaN Skew", Skew(math.NaN())},
	}
	for _, c := range cases {
		_, err := TriPuls([]float64{0}, c.opt)
		assert.ErrorIs(t, err, ErrInvalidParameter, c.name)
	}
}

// TriPuls takes Width and Skew only.
func TestTriPulsInvalidOption(t *testing.T) {
	for _, opt := range []Option{Phase(90), Duty(0.5), Bandwidth(0.5), Linear()} {
		_, err := TriPuls([]float64{0}, opt)
		assert.ErrorIs(t, err, ErrInvalidOption)
	}
}
