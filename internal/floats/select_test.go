package floats

import (
	"math"
	"math/rand/v2"
	"slices"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// assertSelected asserts that x, after Select(x, k), is a reordering of original
// with x[k] where sorting would put it, nothing larger before it and nothing smaller after it.
func assertSelected(t *testing.T, original, x []float64, k int) {
	t.Helper()
	sorted := slices.Clone(original)
	slices.Sort(sorted)
	require.Equal(t, sorted[k], x[k], "x[%d] of %v", k, original)
	for i, v := range x {
		if i < k {
			require.LessOrEqual(t, v, x[k], "x[%d] of %v, selecting %d", i, original, k)
		} else {
			require.GreaterOrEqual(t, v, x[k], "x[%d] of %v, selecting %d", i, original, k)
		}
	}
	reordered := slices.Clone(x)
	slices.Sort(reordered)
	require.Equal(t, sorted, reordered, "Select only reorders")
}

func TestSelect(t *testing.T) {
	cases := []struct {
		name string
		x    []float64
	}{
		{"one", []float64{3}},
		{"two", []float64{2, 1}},
		{"sorted", []float64{1, 2, 3, 4, 5, 6, 7, 8}},
		{"reversed", []float64{8, 7, 6, 5, 4, 3, 2, 1}},
		{"all equal", []float64{2, 2, 2, 2, 2}},
		{"ties", []float64{3, 1, 2, 2, 1, 3, 3, 1}},
		{"infinities", []float64{0, math.Inf(1), -1, math.Inf(-1), 1, math.Inf(1)}},
		// found by searching shuffles: its pivots split it so unevenly that Select finishes by sorting
		{"unlucky pivots", []float64{1, 2, 3, 5, 4, 0, 10, 6, 7, 8, 9}},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			for k := range c.x {
				x := slices.Clone(c.x)
				Select(x, k)
				assertSelected(t, c.x, x, k)
			}
		})
	}
}

// Against sorting, on random lengths, values and positions, with many ties.
func TestSelectMatchesSorting(t *testing.T) {
	rng := rand.New(rand.NewPCG(1, 2))
	for range 20_000 {
		original := make([]float64, 1+rng.IntN(40))
		spread := float64(1 + rng.IntN(20)) // small spreads give many ties
		for i := range original {
			original[i] = math.Round(rng.NormFloat64() * spread)
		}
		k := rng.IntN(len(original))
		x := slices.Clone(original)
		Select(x, k)
		assertSelected(t, original, x, k)
	}
}

// An empty x has nothing to select, and Select leaves it alone.
func TestSelectEmpty(t *testing.T) {
	assert.NotPanics(t, func() { Select(nil, 0) })
}

// Selecting from the part of x after a position leaves that position alone,
// which Percentile relies on to find the value after the one it selected.
func TestSelectNext(t *testing.T) {
	original := []float64{5, 3, 9, 1, 7, 3, 8}
	x := slices.Clone(original)
	Select(x, 2)
	Select(x[3:], 0)
	sorted := slices.Clone(original)
	slices.Sort(sorted)
	assert.Equal(t, sorted[2:4], x[2:4])
}
