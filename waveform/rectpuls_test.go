package waveform

import (
	"math"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// An empty t gives an empty, non-nil slice.
func TestRectPulsEmpty(t *testing.T) {
	x, err := RectPuls([]float64{})
	require.NoError(t, err)
	assert.NotNil(t, x)
	assert.Empty(t, x)
}

// At the default width of 1, it's 1 from -0.5 up to but not including 0.5, and 0 at ±∞.
func TestRectPulsEdges(t *testing.T) {
	times := []float64{
		math.Nextafter(-0.5, -1), -0.5, 0, math.Nextafter(0.5, 0), 0.5, math.Inf(-1), math.Inf(1),
	}
	x, err := RectPuls(times)
	require.NoError(t, err)
	assert.Equal(t, []float64{0, 1, 1, 1, 0, 0, 0}, x)
}

// Width sets where the edges are.
func TestRectPulsWidth(t *testing.T) {
	x, err := RectPuls([]float64{-6e-4, -5e-4, 4.9e-4, 5e-4}, Width(1e-3))
	require.NoError(t, err)
	assert.Equal(t, []float64{0, 1, 1, 0}, x)
}

// A NaN time gives NaN at that sample only.
func TestRectPulsNaN(t *testing.T) {
	x, err := RectPuls([]float64{0, math.NaN()})
	require.NoError(t, err)
	assert.Equal(t, 1.0, x[0])
	assert.True(t, math.IsNaN(x[1]), "x[1] is %g", x[1])
}

func TestRectPulsInvalidWidth(t *testing.T) {
	for _, w := range []float64{0, -1, math.NaN(), math.Inf(1)} {
		_, err := RectPuls([]float64{0}, Width(w))
		assert.ErrorIs(t, err, ErrInvalidParameter, "Width %g", w)
	}
}

// RectPuls takes Width only.
func TestRectPulsInvalidOption(t *testing.T) {
	for _, opt := range []Option{Skew(0), Phase(90), Duty(0.5), Bandwidth(0.5)} {
		_, err := RectPuls([]float64{0}, opt)
		assert.ErrorIs(t, err, ErrInvalidOption)
	}
}

// Width and Skew don't apply to the waveforms before the pulses.
func TestPulseOptionsInvalidElsewhere(t *testing.T) {
	for _, opt := range []Option{Width(1), Skew(0)} {
		_, err := Chirp([]float64{0}, 1, 1, 2, opt)
		assert.ErrorIs(t, err, ErrInvalidOption, "Chirp")
		_, err = SweepPoly([]float64{0}, []float64{1}, opt)
		assert.ErrorIs(t, err, ErrInvalidOption, "SweepPoly")
		_, err = Square([]float64{0}, opt)
		assert.ErrorIs(t, err, ErrInvalidOption, "Square")
		_, err = Sawtooth([]float64{0}, opt)
		assert.ErrorIs(t, err, ErrInvalidOption, "Sawtooth")
		_, err = GaussPulse([]float64{0}, 1000, opt)
		assert.ErrorIs(t, err, ErrInvalidOption, "GaussPulse")
		_, err = Tone([]float64{0}, 440, opt)
		assert.ErrorIs(t, err, ErrInvalidOption, "Tone")
	}
}
