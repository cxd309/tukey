package waveform

import (
	"math"
	"testing"

	"github.com/stretchr/testify/assert"
)

// An empty x gives an empty, non-nil slice.
func TestSincEmpty(t *testing.T) {
	y := Sinc([]float64{})
	assert.NotNil(t, y)
	assert.Empty(t, y)
}

// Sinc is 1 at 0 and exactly 0 at every nonzero integer, up to the largest float64.
func TestSincZeros(t *testing.T) {
	x := []float64{0, math.Copysign(0, -1), 1, -1, 2, -7, 1e6, 0x1p52 - 1, 0x1p52, 0x1p53, 1e300, math.MaxFloat64}
	want := []float64{1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}
	assert.Equal(t, want, Sinc(x))
}

// At a half-integer n + 1/2, sin(π·x) is ±1, so sinc is ±1/(π·x).
func TestSincHalfIntegers(t *testing.T) {
	x := []float64{0.5, -0.5, 1.5, 2.5, 100.5, 0x1p52 - 0.5}
	want := []float64{2 / math.Pi, 2 / math.Pi, -2 / (3 * math.Pi), 2 / (5 * math.Pi), 2 / (201 * math.Pi),
		-1 / (math.Pi * (0x1p52 - 0.5))}
	assert.InEpsilonSlice(t, want, Sinc(x), 1e-15)
}

// Sinc is even, exactly.
func TestSincEven(t *testing.T) {
	x := []float64{1e-9, 0.1, 0.25, 0.5, 0.75, 1.3, 2.5, 7.77, 12345.678, 1e10 + 0.5}
	negated := make([]float64, len(x))
	for i, xi := range x {
		negated[i] = -xi
	}
	assert.Equal(t, Sinc(x), Sinc(negated))
}

// Either side of sincSeries, the series and the division agree with the exact value to within an ULP.
func TestSincSeriesBoundary(t *testing.T) {
	for _, x := range []float64{math.Nextafter(sincSeries, 0), sincSeries, math.Nextafter(sincSeries, 1)} {
		p := math.Pi * x
		want := 1 - p*p/6 + p*p*p*p/120
		assert.InDelta(t, want, Sinc([]float64{x})[0], 1.2e-16, "x %g", x)
	}
}

// A NaN gives NaN at that point only, and ±∞ gives 0, the limit of sinc.
func TestSincNonFinite(t *testing.T) {
	y := Sinc([]float64{0, math.NaN(), math.Inf(1), math.Inf(-1)})
	assert.Equal(t, 1.0, y[0])
	assert.True(t, math.IsNaN(y[1]), "y[1] is %g", y[1])
	assert.Equal(t, []float64{0, 0}, y[2:])
}
