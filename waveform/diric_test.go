package waveform

import (
	"math"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// An empty x gives an empty, non-nil slice.
func TestDiricEmpty(t *testing.T) {
	y, err := Diric([]float64{}, 3)
	require.NoError(t, err)
	assert.NotNil(t, y)
	assert.Empty(t, y)
}

// At n = 1 the Dirichlet function is 1 everywhere, exactly, on either side of diricReduced.
func TestDiricOrderOne(t *testing.T) {
	x := []float64{0, 1, math.Pi, 2 * math.Pi, -3.7, 100, 1e10, -1e300}
	y, err := Diric(x, 1)
	require.NoError(t, err)
	assert.Equal(t, []float64{1, 1, 1, 1, 1, 1, 1, 1}, y)
}

// For small n it's the cosine sum it comes from, (1/n)·Σ cos((2m - n + 1)·x/2):
// cos(x/2) at n = 2, (1 + 2·cos(x))/3 at n = 3, and (cos(x/2) + cos(3x/2))/2 at n = 4.
func TestDiricCosineSum(t *testing.T) {
	sums := map[int]func(x float64) float64{
		2: func(x float64) float64 { return math.Cos(x / 2) },
		3: func(x float64) float64 { return (1 + 2*math.Cos(x)) / 3 },
		4: func(x float64) float64 { return (math.Cos(x/2) + math.Cos(3*x/2)) / 2 },
	}
	for n, sum := range sums {
		for i := -40; i <= 40; i++ {
			x := float64(i) * 0.3
			y, err := Diric([]float64{x}, n)
			require.NoError(t, err)
			assert.InDelta(t, sum(x), y[0], 1e-15, "n %d x %g", n, x)
		}
	}
}

// At each peak, x = 2π·k, it's 1 for an odd n, and (-1)^k for an even n.
func TestDiricPeaks(t *testing.T) {
	for _, n := range []int{3, 4, 7, 1000, 1024} {
		for k := -3; k <= 3; k++ {
			want := 1.0
			if n%2 == 0 && k%2 != 0 {
				want = -1
			}
			y, err := Diric([]float64{2 * math.Pi * float64(k)}, n)
			require.NoError(t, err)
			assert.InDelta(t, want, y[0], 1e-16, "n %d k %d", n, k)
		}
	}
}

// Its period is 2π for an odd n, and for an even n a shift of 2π negates it.
func TestDiricPeriod(t *testing.T) {
	for _, n := range []int{3, 4, 7, 8} {
		sign := 1.0
		if n%2 == 0 {
			sign = -1
		}
		for _, x := range []float64{0.1, 0.5, 1, 2, 3, 4.5, 6} {
			y, err := Diric([]float64{x, x + 2*math.Pi}, n)
			require.NoError(t, err)
			assert.InDelta(t, sign*y[0], y[1], 1e-14, "n %d x %g", n, x)
		}
	}
}

// It's even in x, exactly, on either side of diricReduced.
func TestDiricEven(t *testing.T) {
	x := []float64{1e-9, 0.1, 1, math.Pi, 2 * math.Pi, 7.5, 1e6 + 0.3, 2e9, 1e15}
	negated := make([]float64, len(x))
	for i, xi := range x {
		negated[i] = -xi
	}
	for _, n := range []int{3, 4} {
		y, err := Diric(x, n)
		require.NoError(t, err)
		mirror, err := Diric(negated, n)
		require.NoError(t, err)
		assert.Equal(t, y, mirror, "n %d", n)
	}
}

// Either side of the switch to the series, where n·x/2 = sincSeries,
// it agrees with the series to the next term to within 2 ULP, as the doc says.
// The division, above the switch, rounds its numerator, denominator, product and quotient, so it can be 2 ULP off.
func TestDiricSeriesBoundary(t *testing.T) {
	const n = 7
	edge := 2 * sincSeries / n
	for _, x := range []float64{math.Nextafter(edge, 0), edge, math.Nextafter(edge, 1)} {
		d := x / 2
		want := 1 - (n*n-1)*d*d/6 + (n*n-1)*(3*n*n-7)*d*d*d*d/360
		y, err := Diric([]float64{x}, n)
		require.NoError(t, err)
		assert.InDelta(t, want, y[0], 2.3e-16, "x %g", x)
	}
}

// A NaN or infinite x gives NaN at that point only.
func TestDiricNonFinite(t *testing.T) {
	y, err := Diric([]float64{0, math.NaN(), math.Inf(1), math.Inf(-1)}, 4)
	require.NoError(t, err)
	assert.Equal(t, 1.0, y[0])
	for i := 1; i < len(y); i++ {
		assert.True(t, math.IsNaN(y[i]), "y[%d] is %g", i, y[i])
	}
}

func TestDiricInvalidOrder(t *testing.T) {
	for _, n := range []int{0, -1, math.MinInt} {
		_, err := Diric([]float64{0}, n)
		assert.ErrorIs(t, err, ErrInvalidParameter, "n %d", n)
	}
}
