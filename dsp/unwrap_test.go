package dsp

import (
	"math"
	"slices"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// wrap is phase with whole turns removed from each sample, to within half a turn of 0. Nothing is rounded.
func wrap(phase []float64, period float64) (wrapped []float64) {
	wrapped = make([]float64, len(phase))
	for i, p := range phase {
		wrapped[i] = math.Remainder(p, period)
	}
	return
}

// A phase that changes by less than half a turn between samples comes back exactly, however long it is.
// Adding up rounded corrections would leave an error of about 3e-5 radians by the end of the longest of these.
func TestUnwrapRecoversPhase(t *testing.T) {
	for _, period := range []float64{2 * math.Pi, 360, 1, 0.1} {
		steady := func(turnsPerSample float64, n int) (phase []float64) {
			phase = make([]float64, n)
			for i := range phase {
				phase[i] = turnsPerSample * period * float64(i)
			}
			return
		}
		walk := make([]float64, 10_000)
		for i, v := range noise(len(walk), 50)[1:] {
			walk[i+1] = walk[i] + 0.49*period*math.Tanh(v)
		}
		cases := map[string][]float64{
			"constant":        steady(0, 10),
			"slowly rising":   steady(0.01, 1000),
			"quickly falling": steady(-0.49, 1000),
			"long":            steady(2.9/(2*math.Pi), 1_000_000),
			"walk":            walk,
		}
		for name, want := range cases {
			got, err := Unwrap(wrap(want, period), UnwrapPeriod(period))
			require.NoError(t, err)
			assert.True(t, slices.Equal(want, got), "%s, period %g, is up to %g out", name, period, maxAbsDifference(want, got))
		}
	}
}

// Each step has the number of turns removed that brings it closest to 0, and the fewer of two that are as close.
func TestUnwrapSteps(t *testing.T) {
	cases := []struct{ step, want float64 }{
		{0, 0},
		{179, 179},
		{180, 180},
		{181, -179},
		{360, 0},
		{539, 179},
		{540, 180},
		{541, -179},
		{730, 10},
		{900, 180},
		{36_010, 10},
	}
	for _, c := range cases {
		for _, sign := range []float64{1, -1} {
			// the last sample checks that the turns stay removed
			phase := []float64{50, 50 + sign*c.step, 51 + sign*c.step}
			got, err := Unwrap(phase, UnwrapPeriod(360))
			require.NoError(t, err)
			assert.Equal(t, []float64{50, 50 + sign*c.want, 51 + sign*c.want}, got, "a step of %g", sign*c.step)
		}
	}
}

// The default period is 2π, and a step of exactly π stays.
func TestUnwrapDefaultPeriod(t *testing.T) {
	period := 2 * math.Pi // as a float64, as Go works out constants with a more exact π
	got, err := Unwrap([]float64{0, math.Pi, 0, -math.Pi, 3})
	require.NoError(t, err)
	assert.Equal(t, []float64{0, math.Pi, 0, -math.Pi, 3 - period}, got)
}

// A step smaller than the threshold stays, however many turns it is.
func TestUnwrapThreshold(t *testing.T) {
	cases := []struct{ threshold, step, want float64 }{
		{270, 269, 269},
		{270, 270, -90},
		{270, 271, -89},
		{1000, 999, 999},
		{1000, 1000, -80},
		{1, 100, 100}, // below half a turn it's the same as the default
		{1, 180, 180},
		{1, 181, -179},
	}
	for _, c := range cases {
		for _, sign := range []float64{1, -1} {
			got, err := Unwrap([]float64{0, sign * c.step}, UnwrapPeriod(360), UnwrapThreshold(c.threshold))
			require.NoError(t, err)
			assert.Equal(t, []float64{0, sign * c.want}, got, "a step of %g with a threshold of %g", sign*c.step, c.threshold)
		}
	}
}

// NaN and infinite samples stay, and the samples either side of them are compared with each other.
func TestUnwrapMissingSamples(t *testing.T) {
	nan, inf := math.NaN(), math.Inf(1)
	cases := []struct {
		name        string
		phase, want []float64
	}{
		{"in the middle", []float64{170, nan, -170, -160}, []float64{170, nan, 190, 200}},
		{"infinite", []float64{170, inf, -170, -inf, 170}, []float64{170, inf, 190, -inf, 170}},
		{"several", []float64{170, nan, inf, nan, -170}, []float64{170, nan, inf, nan, 190}},
		{"after a jump", []float64{170, -170, nan, -160}, []float64{170, 190, nan, 200}},
		{"at the start", []float64{nan, inf, 1000, 1010}, []float64{nan, inf, 1000, 1010}},
		{"at the end", []float64{170, -170, nan}, []float64{170, 190, nan}},
		{"all", []float64{nan, inf, nan}, []float64{nan, inf, nan}},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			got, err := Unwrap(c.phase, UnwrapPeriod(360))
			require.NoError(t, err)
			assertEqualNaN(t, c.want, got)
		})
	}
}

func TestUnwrapShort(t *testing.T) {
	for _, phase := range [][]float64{nil, {}} {
		got, err := Unwrap(phase)
		require.NoError(t, err)
		assert.NotNil(t, got)
		assert.Empty(t, got)
	}
	got, err := Unwrap([]float64{100})
	require.NoError(t, err)
	assert.Equal(t, []float64{100}, got, "the first sample is unchanged, however large")
}

func TestUnwrapLeavesInput(t *testing.T) {
	phase := []float64{3, -3, 3}
	_, err := Unwrap(phase)
	require.NoError(t, err)
	assert.Equal(t, []float64{3, -3, 3}, phase)
}

func TestUnwrapErrors(t *testing.T) {
	for _, v := range []float64{0, -1, math.NaN(), math.Inf(1), math.Inf(-1)} {
		for name, opt := range map[string]UnwrapOption{"period": UnwrapPeriod(v), "threshold": UnwrapThreshold(v)} {
			got, err := Unwrap([]float64{1, 2}, opt)
			require.ErrorIs(t, err, ErrInvalidParameter, "a %s of %g", name, v)
			assert.ErrorContains(t, err, name)
			assert.Nil(t, got)
		}
	}
	_, err := Unwrap(nil, UnwrapPeriod(math.Inf(1)), UnwrapThreshold(1))
	require.ErrorIs(t, err, ErrInvalidParameter, "a threshold doesn't make up for an infinite period")
}

func BenchmarkUnwrap(b *testing.B) {
	phase := make([]float64, 1_000_000)
	for i := range phase {
		phase[i] = 2.9 * float64(i)
	}
	phase = wrap(phase, 2*math.Pi)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if _, err := Unwrap(phase); err != nil {
			b.Fatal(err)
		}
	}
}
