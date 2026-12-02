package waveform

import (
	"math"
	"math/cmplx"
	"testing"

	"github.com/cxd309/tukey/fft"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// The shaped noise's spectrum is the white noise's times (2πf)^(-alpha/2), with 0 at 0 Hz,
// for even, power-of-2 and odd lengths, to within the FFTs' rounding relative to the peak bin.
// Measured: worst 5.7e-16 of the peak, at n = 4097.
func TestFFTShapingSpectrum(t *testing.T) {
	for _, n := range []int{1000, 1024, 4097} {
		w, err := WhiteNoise(n, Seed(3))
		require.NoError(t, err)
		white, err := fft.ForwardReal(w)
		require.NoError(t, err)
		for _, alpha := range []float64{-2, -1, 0.5, 1, 2} {
			shaped, err := fft.ForwardReal(fftShaping(w, alpha))
			require.NoError(t, err)
			want := make([]complex128, len(white))
			peak := 0.0
			for k := 1; k < len(white); k++ {
				f := float64(k) / float64(n)
				want[k] = white[k] * complex(math.Pow(2*math.Pi*f, -alpha/2), 0)
				peak = max(peak, cmplx.Abs(want[k]))
			}
			for k := range want {
				assert.InDelta(t, 0, cmplx.Abs(shaped[k]-want[k]), 2e-15*peak, "n %d, alpha %g, bin %d", n, alpha, k)
			}
		}
	}
}

// At alpha = 0, and for no samples, the noise is returned as it is.
func TestFFTShapingPassThrough(t *testing.T) {
	w, err := WhiteNoise(100, Seed(1))
	require.NoError(t, err)
	assert.Equal(t, w, fftShaping(w, 0))
	assert.Empty(t, fftShaping([]float64{}, 1))
}

// A single sample is all 0 Hz, which the shaping removes.
func TestFFTShapingSingle(t *testing.T) {
	assert.Equal(t, []float64{0}, fftShaping([]float64{1.5}, 1))
}
