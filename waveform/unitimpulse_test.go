package waveform

import (
	"math"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// The 1 lands at index, from the first sample to the last, and every other sample is 0.
func TestUnitImpulse(t *testing.T) {
	cases := []struct {
		n, index int
		want     []float64
	}{
		{1, 0, []float64{1}},
		{5, 0, []float64{1, 0, 0, 0, 0}},
		{5, 2, []float64{0, 0, 1, 0, 0}},
		{5, 4, []float64{0, 0, 0, 0, 1}},
	}
	for _, c := range cases {
		x, err := UnitImpulse(c.n, c.index)
		require.NoError(t, err)
		assert.Equal(t, c.want, x, "n %d index %d", c.n, c.index)
	}
}

func TestUnitImpulseInvalidLength(t *testing.T) {
	for _, n := range []int{-1, math.MinInt} {
		_, err := UnitImpulse(n, 0)
		assert.ErrorIs(t, err, ErrInvalidLength, "n %d", n)
	}
}

// An index outside 0 to n - 1 has no sample to put the 1 in, including any index when n is 0.
func TestUnitImpulseInvalidIndex(t *testing.T) {
	cases := []struct{ n, index int }{
		{0, 0},
		{5, 5},
		{5, -1},
		{5, math.MaxInt},
		{5, math.MinInt},
	}
	for _, c := range cases {
		_, err := UnitImpulse(c.n, c.index)
		assert.ErrorIs(t, err, ErrInvalidParameter, "n %d index %d", c.n, c.index)
	}
}
