package waveform

import (
	"math"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// An empty t gives an empty, non-nil slice.
func TestToneEmpty(t *testing.T) {
	x, err := Tone([]float64{}, 440)
	require.NoError(t, err)
	assert.NotNil(t, x)
	assert.Empty(t, x)
}

// A tone starts at cos(phi), Phase(-90) gives a sine and Phase(90) its negative.
// Each sample is within an ULP of exact, 1.1e-16 at √2/2.
func TestTonePhase(t *testing.T) {
	times := []float64{0, 0.125, 0.25, 0.5}
	cases := []struct {
		name string
		phi  float64
		want []float64
	}{
		{"cosine", 0, []float64{1, math.Sqrt2 / 2, 0, -1}},
		{"sine", -90, []float64{0, math.Sqrt2 / 2, 1, 0}},
		{"negated sine", 90, []float64{0, -math.Sqrt2 / 2, -1, 0}},
	}
	for _, c := range cases {
		x, err := Tone(times, 1, Phase(c.phi))
		require.NoError(t, err, c.name)
		assert.InDeltaSlice(t, c.want, x, 2e-16, c.name)
	}
}

// Tone is Chirp with f0 = f1 = f, and both are exact in double-double, so they agree sample for sample.
func TestToneIsChirp(t *testing.T) {
	times := make([]float64, 201)
	for i := range times {
		times[i] = 1e6 + float64(i)*0.013
	}
	for _, f := range []float64{440, -3.5, 0} {
		want, err := Chirp(times, f, 1, f, Linear(), Phase(30))
		require.NoError(t, err)
		got, err := Tone(times, f, Phase(30))
		require.NoError(t, err)
		assert.Equal(t, want, got, "f %g", f)
	}
}

// A negative frequency gives the same cosine as its positive, at the negated phase.
func TestToneNegativeFrequency(t *testing.T) {
	times := []float64{-0.7, 0, 0.1, 0.33, 2.5}
	want, err := Tone(times, 3.5, Phase(-30))
	require.NoError(t, err)
	got, err := Tone(times, -3.5, Phase(30))
	require.NoError(t, err)
	for i := range times {
		assert.InDelta(t, want[i], got[i], 1e-15, "sample %d", i)
	}
}

// A NaN or infinite time gives NaN at that sample only, including at f = 0, where 0·∞ is NaN.
func TestToneNonFiniteTime(t *testing.T) {
	for _, f := range []float64{440, 0} {
		x, err := Tone([]float64{0, math.NaN(), math.Inf(1), math.Inf(-1)}, f)
		require.NoError(t, err)
		assert.Equal(t, 1.0, x[0])
		for i := 1; i < len(x); i++ {
			assert.True(t, math.IsNaN(x[i]), "f %g sample %d is %g", f, i, x[i])
		}
	}
}

func TestToneInvalidParameter(t *testing.T) {
	cases := []struct {
		name string
		f    float64
		opts []Option
	}{
		{"NaN f", math.NaN(), nil},
		{"infinite f", math.Inf(1), nil},
		{"negative infinite f", math.Inf(-1), nil},
		{"NaN Phase", 440, []Option{Phase(math.NaN())}},
		{"infinite Phase", 440, []Option{Phase(math.Inf(1))}},
		{"negative infinite Phase", 440, []Option{Phase(math.Inf(-1))}},
	}
	for _, c := range cases {
		_, err := Tone([]float64{0}, c.f, c.opts...)
		assert.ErrorIs(t, err, ErrInvalidParameter, c.name)
	}
}

// Tone takes Phase only.
func TestToneInvalidOption(t *testing.T) {
	for _, opt := range []Option{Linear(), VertexAtT1(), Duty(0.5), Bandwidth(0.5), CutoffLevel(-60)} {
		_, err := Tone([]float64{0}, 440, opt)
		assert.ErrorIs(t, err, ErrInvalidOption)
	}
}
