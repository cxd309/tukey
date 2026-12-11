package dsp

import (
	"fmt"
	"math"
	"slices"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestMovMean(t *testing.T) {
	x := []float64{5, 1, 4, 2, 8, 3, 9}
	cases := []struct {
		n    int
		want []float64
	}{
		{1, x},
		{2, []float64{5, 3, 2.5, 3, 5, 5.5, 6}}, // an even window takes one more before than after
		{3, []float64{3, 10.0 / 3, 7.0 / 3, 14.0 / 3, 13.0 / 3, 20.0 / 3, 6}},
		{4, []float64{3, 10.0 / 3, 3, 3.75, 4.25, 5.5, 20.0 / 3}},
		{100, []float64{32.0 / 7, 32.0 / 7, 32.0 / 7, 32.0 / 7, 32.0 / 7, 32.0 / 7, 32.0 / 7}},
		{math.MaxInt, []float64{32.0 / 7, 32.0 / 7, 32.0 / 7, 32.0 / 7, 32.0 / 7, 32.0 / 7, 32.0 / 7}},
	}
	for _, c := range cases {
		t.Run(fmt.Sprintf("n=%d", c.n), func(t *testing.T) {
			y, err := MovMean(x, c.n)
			require.NoError(t, err)
			assert.Equal(t, c.want, y)
		})
	}
}

// Against Mean of each window, for every n up to past the signal's length.
func TestMovMeanMatchesMeanOfEachWindow(t *testing.T) {
	x := noise(60, 1)
	for n := 1; n <= len(x)*2+2; n++ {
		y, err := MovMean(x, n)
		require.NoError(t, err)
		for i := range x {
			want, err := Mean(x[max(i-n/2, 0):min(i+(n-1)/2+1, len(x))])
			require.NoError(t, err)
			assert.InDelta(t, want, y[i], 1e-15, "n = %d, y[%d]", n, i)
		}
	}
}

// A sample affects only the windows that hold it, however large it is, and even if it's NaN or infinite,
// where a running sum would keep its rounding error, or the NaN, to the end of the signal.
func TestMovMeanLeavesNothingBehind(t *testing.T) {
	const at = 40
	clean := noise(100, 2)
	for _, n := range []int{1, 2, 7, 24} {
		want, err := MovMean(clean, n)
		require.NoError(t, err)
		for _, bad := range []float64{1e16, 1e300, math.Inf(1), math.Inf(-1), nan} {
			x := slices.Clone(clean)
			x[at] = bad
			y, err := MovMean(x, n)
			require.NoError(t, err)
			for i := range x {
				if i-n/2 <= at && at <= i+(n-1)/2 {
					if !isFinite(bad) {
						assertEqualNaN(t, []float64{bad}, y[i:i+1])
					}
					continue
				}
				assert.Equal(t, want[i], y[i], "n = %d, x[%d] = %g, y[%d]", n, at, bad, i)
			}
		}
	}
}

func TestMovMeanOmitNaN(t *testing.T) {
	x := []float64{nan, 2, nan, nan, nan, 6, 8}
	y, err := MovMean(x, 3, MovOmitNaN())
	require.NoError(t, err)
	// the fourth window holds nothing but NaN
	assertEqualNaN(t, []float64{2, 2, 2, nan, 6, 7, 7}, y)

	y, err = MovMean(x, 3)
	require.NoError(t, err)
	assertEqualNaN(t, []float64{nan, nan, nan, nan, nan, nan, 7}, y)
}

// Without a NaN to leave out, MovOmitNaN changes nothing.
func TestMovMeanOmitNaNWithoutNaN(t *testing.T) {
	x := noise(50, 3)
	want, err := MovMean(x, 8)
	require.NoError(t, err)
	y, err := MovMean(x, 8, MovOmitNaN())
	require.NoError(t, err)
	assert.Equal(t, want, y)
}

func TestMovMeanEmpty(t *testing.T) {
	y, err := MovMean(nil, 3)
	require.NoError(t, err)
	assert.NotNil(t, y)
	assert.Empty(t, y)
}

func TestMovMeanRejectsInvalidWindow(t *testing.T) {
	for _, n := range []int{0, -1} {
		_, err := MovMean([]float64{1, 2, 3}, n)
		assert.ErrorIs(t, err, ErrInvalidLength)
	}
}

func TestMovMeanDoesNotModifyInput(t *testing.T) {
	x := noise(20, 4)
	before := slices.Clone(x)
	_, err := MovMean(x, 5)
	require.NoError(t, err)
	assert.Equal(t, before, x)
}

// movExtremes is MovMax and MovMin, named, each with the function that picks from two values.
var movExtremes = []struct {
	name string
	mov  func(x []float64, n int, opts ...MovOption) (y []float64, err error)
	pick func(a, b float64) float64
}{
	{"MovMax", MovMax, math.Max},
	{"MovMin", MovMin, math.Min},
}

func TestMovMax(t *testing.T) {
	x := []float64{-5, -1, -4, -2, -8, -3, -9} // negative, to tell an empty window from 0
	cases := []struct {
		n    int
		want []float64
	}{
		{1, x},
		{2, []float64{-5, -1, -1, -2, -2, -3, -3}}, // an even window takes one more before than after
		{3, []float64{-1, -1, -1, -2, -2, -3, -3}},
		{4, []float64{-1, -1, -1, -1, -2, -2, -3}},
		{100, []float64{-1, -1, -1, -1, -1, -1, -1}},
		{math.MaxInt, []float64{-1, -1, -1, -1, -1, -1, -1}},
	}
	for _, c := range cases {
		t.Run(fmt.Sprintf("n=%d", c.n), func(t *testing.T) {
			y, err := MovMax(x, c.n)
			require.NoError(t, err)
			assert.Equal(t, c.want, y)
		})
	}
}

func TestMovMin(t *testing.T) {
	x := []float64{5, 1, 4, 2, 8, 3, 9}
	cases := []struct {
		n    int
		want []float64
	}{
		{1, x},
		{2, []float64{5, 1, 1, 2, 2, 3, 3}}, // an even window takes one more before than after
		{3, []float64{1, 1, 1, 2, 2, 3, 3}},
		{4, []float64{1, 1, 1, 1, 2, 2, 3}},
		{100, []float64{1, 1, 1, 1, 1, 1, 1}},
		{math.MaxInt, []float64{1, 1, 1, 1, 1, 1, 1}},
	}
	for _, c := range cases {
		t.Run(fmt.Sprintf("n=%d", c.n), func(t *testing.T) {
			y, err := MovMin(x, c.n)
			require.NoError(t, err)
			assert.Equal(t, c.want, y)
		})
	}
}

// Against every sample of each window in turn, for every n up to past the signal's length:
// on noise, on noise rounded to a few values, so windows hold ties, and with NaN and infinities.
func TestMovExtremesMatchSearchingEachWindow(t *testing.T) {
	special := noise(60, 7)
	special[10], special[11], special[40] = nan, nan, nan
	special[25], special[50] = math.Inf(1), math.Inf(-1)
	ties := noise(60, 8)
	for i, v := range ties {
		ties[i] = math.Round(v)
	}
	signals := map[string][]float64{"noise": noise(60, 6), "ties": ties, "special": special}

	for _, e := range movExtremes {
		for name, x := range signals {
			for n := 1; n <= len(x)*2+2; n++ {
				want, wantOmit := make([]float64, len(x)), make([]float64, len(x))
				for i := range x {
					want[i], wantOmit[i] = searchWindow(x[max(i-n/2, 0):min(i+(n-1)/2+1, len(x))], e.pick)
				}

				y, err := e.mov(x, n)
				require.NoError(t, err)
				assertEqualNaN(t, want, y)
				y, err = e.mov(x, n, MovOmitNaN())
				require.NoError(t, err)
				assertEqualNaN(t, wantOmit, y)
				if t.Failed() {
					t.Fatalf("%s of %s, n = %d", e.name, name, n)
				}
			}
		}
	}
}

// searchWindow is the extreme of every value in a window, with a NaN giving NaN, and with NaN left out.
func searchWindow(window []float64, pick func(a, b float64) float64) (extreme, omittingNaN float64) {
	omittingNaN = nan
	for _, v := range window {
		switch {
		case math.IsNaN(v):
			extreme = nan
		case math.IsNaN(omittingNaN):
			omittingNaN = v
		default:
			omittingNaN = pick(omittingNaN, v)
		}
	}
	if !math.IsNaN(extreme) {
		extreme = omittingNaN
	}
	return
}

func TestMovExtremesEdgeCases(t *testing.T) {
	for _, e := range movExtremes {
		t.Run(e.name, func(t *testing.T) {
			y, err := e.mov(nil, 3)
			require.NoError(t, err)
			assert.NotNil(t, y)
			assert.Empty(t, y)

			for _, n := range []int{0, -1} {
				_, err = e.mov([]float64{1, 2, 3}, n)
				assert.ErrorIs(t, err, ErrInvalidLength)
			}

			x := noise(20, 9)
			before := slices.Clone(x)
			_, err = e.mov(x, 5)
			require.NoError(t, err)
			assert.Equal(t, before, x)
		})
	}
}

// The time shouldn't grow with n.
func BenchmarkMovMax(b *testing.B) {
	x := noise(100_000, 5)
	for _, n := range []int{5, 250, 3000} {
		b.Run(fmt.Sprintf("n=%d", n), func(b *testing.B) {
			for i := 0; i < b.N; i++ {
				_, _ = MovMax(x, n)
			}
		})
	}
}

// The time shouldn't grow with n.
func BenchmarkMovMean(b *testing.B) {
	x := noise(100_000, 5)
	for _, n := range []int{5, 250, 3000} {
		b.Run(fmt.Sprintf("n=%d", n), func(b *testing.B) {
			for i := 0; i < b.N; i++ {
				_, _ = MovMean(x, n)
			}
		})
	}
}
