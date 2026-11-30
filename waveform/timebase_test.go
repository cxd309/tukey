package waveform

import (
	"math"
	"math/big"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// n = 0 gives an empty, non-nil slice.
func TestTimebaseEmpty(t *testing.T) {
	times, err := Timebase(0, 48000)
	require.NoError(t, err)
	assert.NotNil(t, times)
	assert.Empty(t, times)
}

func TestTimebase(t *testing.T) {
	times, err := Timebase(5, 4)
	require.NoError(t, err)
	assert.Equal(t, []float64{0, 0.25, 0.5, 0.75, 1}, times)
}

// Each time is i/fs correctly rounded, the exact quotient rounded once to the nearest float64.
func TestTimebaseCorrectlyRounded(t *testing.T) {
	for _, fs := range []float64{48000, 44100, 3, 0.1, 1e9, 7.3e-5} {
		times, err := Timebase(20000, fs)
		require.NoError(t, err)
		for i, ti := range times {
			want, _ := new(big.Float).SetPrec(53).SetMode(big.ToNearestEven).
				Quo(new(big.Float).SetInt64(int64(i)), big.NewFloat(fs)).Float64()
			if ti != want {
				t.Fatalf("fs %g, t[%d] is %v, want %v", fs, i, ti, want)
			}
		}
	}
}

func TestTimebaseInvalidLength(t *testing.T) {
	for _, n := range []int{-1, math.MinInt} {
		_, err := Timebase(n, 48000)
		assert.ErrorIs(t, err, ErrInvalidLength, "n %d", n)
	}
}

func TestTimebaseInvalidRate(t *testing.T) {
	for _, fs := range []float64{0, -48000, math.NaN(), math.Inf(1), math.Inf(-1)} {
		_, err := Timebase(10, fs)
		assert.ErrorIs(t, err, ErrInvalidParameter, "fs %g", fs)
	}
}
