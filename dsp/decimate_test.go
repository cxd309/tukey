package dsp

import (
	"math"
	"slices"
	"testing"

	"github.com/cxd309/tukey/window"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// decimateIIRDirect is Decimate's IIR mode the direct way: Cheby1, SOSFiltFilt, then every q-th sample from start.
func decimateIIRDirect(t testing.TB, x []float64, q, order, start int, opts ...FiltOption) (y []float64) {
	f, err := Cheby1(order, 0.05, Lowpass(0.8/float64(q)))
	require.NoError(t, err)
	sos, err := f.SOS()
	require.NoError(t, err)
	filtered, err := SOSFiltFilt(sos, x, opts...)
	require.NoError(t, err)
	for i := start; i < len(filtered); i += q {
		y = append(y, filtered[i])
	}
	return
}

// decimateFIRFilter is DecimateFIR's design: a Hamming window of order + 1 taps, cutting off at 1/q.
func decimateFIRFilter(t testing.TB, q, order int) (h []float64) {
	w, err := window.Hamming(order + 1)
	require.NoError(t, err)
	h, err = FIRWin(w, Lowpass(1/float64(q)))
	require.NoError(t, err)
	return
}

// The IIR mode is Cheby1(8, 0.05, 0.8/q) through SOSFiltFilt, keeping every q-th sample from the first,
// and DecimateOrder changes the order.
func TestDecimateIIRDefinition(t *testing.T) {
	x := noise(200, 1)
	for _, q := range []int{2, 3, 5} {
		got, err := Decimate(x, q)
		require.NoError(t, err)
		assert.Equal(t, decimateIIRDirect(t, x, q, 8, 0), got, "q %d", q)
		got, err = Decimate(x, q, DecimateOrder(5))
		require.NoError(t, err)
		assert.Equal(t, decimateIIRDirect(t, x, q, 5, 0), got, "q %d, order 5", q)
	}
}

// With MATLABDecimate, the padding is 3·order, even for an odd order whose sections count higher,
// and the samples kept end at the last one.
func TestDecimateIIRMATLAB(t *testing.T) {
	for _, n := range []int{200, 201, 202} {
		x := noise(n, uint64(n))
		for _, q := range []int{2, 3} {
			got, err := Decimate(x, q, MATLABDecimate())
			require.NoError(t, err)
			assert.Equal(t, decimateIIRDirect(t, x, q, 8, (n-1)%q, PadLen(24)), got, "n %d, q %d", n, q)
			got, err = Decimate(x, q, MATLABDecimate(), DecimateOrder(5))
			require.NoError(t, err)
			assert.Equal(t, decimateIIRDirect(t, x, q, 5, (n-1)%q, PadLen(15)), got, "n %d, q %d, order 5", n, q)
		}
	}
}

// The FIR mode is ResamplePoly by 1/q with the Hamming design of 20·q + 1 taps,
// and DecimatePaddingOdd is its ResamplePaddingOdd.
func TestDecimateFIRDefinition(t *testing.T) {
	x := noise(200, 2)
	for _, q := range []int{2, 3, 5} {
		h := decimateFIRFilter(t, q, 20*q)
		want, err := ResamplePoly(x, 1, q, ResampleFilter(h))
		require.NoError(t, err)
		got, err := Decimate(x, q, DecimateFIR())
		require.NoError(t, err)
		assert.Equal(t, want, got, "q %d", q)

		want, err = ResamplePoly(x, 1, q, ResampleFilter(h), ResamplePaddingOdd())
		require.NoError(t, err)
		got, err = Decimate(x, q, DecimateFIR(), DecimatePaddingOdd())
		require.NoError(t, err)
		assert.Equal(t, want, got, "q %d, odd padding", q)
	}
}

// With MATLABDecimate, DecimateFIR's default order is 30, padded by odd reflection,
// and DecimateOrder still changes it.
func TestDecimateFIRMATLAB(t *testing.T) {
	x := noise(200, 3)
	for _, q := range []int{2, 3, 5} {
		for _, order := range []int{30, 20} {
			want, err := ResamplePoly(x, 1, q, ResampleFilter(decimateFIRFilter(t, q, order)), ResamplePaddingOdd())
			require.NoError(t, err)
			opts := []DecimateOption{DecimateFIR(), MATLABDecimate()}
			if order != 30 {
				opts = append(opts, DecimateOrder(order))
			}
			got, err := Decimate(x, q, opts...)
			require.NoError(t, err)
			assert.Equal(t, want, got, "q %d, order %d", q, order)
		}
	}
}

// DecimatePaddingOdd doesn't change the IIR mode, which always pads by odd reflection.
func TestDecimatePaddingOddIIR(t *testing.T) {
	x := noise(100, 4)
	want, err := Decimate(x, 3)
	require.NoError(t, err)
	got, err := Decimate(x, 3, DecimatePaddingOdd())
	require.NoError(t, err)
	assert.Equal(t, want, got)
}

// A tone well inside the new Nyquist keeps its shape, sampled at every q-th input sample.
// Both modes are zero phase, so there's no delay to allow for.
// The bound is the IIR filter's passband ripple, 0.05 dB on each pass and so up to about 1.2% after both,
// away from the ends, where the FIR mode's zero padding droops.
// Measured: worst 1.0e-2 for IIR and 2.6e-3 for FIR.
func TestDecimateTone(t *testing.T) {
	const n, f = 1000, 0.01 // f in cycles per input sample
	x := make([]float64, n)
	for k := range x {
		x[k] = math.Cos(2 * math.Pi * f * float64(k))
	}
	for _, q := range []int{2, 4, 10} {
		for name, opts := range map[string][]DecimateOption{"iir": nil, "fir": {DecimateFIR()}} {
			y, err := Decimate(x, q, opts...)
			require.NoError(t, err)
			require.Len(t, y, (n+q-1)/q)
			edge := len(y) / 10
			for k := edge; k < len(y)-edge; k++ {
				want := math.Cos(2 * math.Pi * f * float64(k*q))
				assert.InDelta(t, want, y[k], 1.5e-2, "q %d, %s, sample %d", q, name, k)
			}
		}
	}
}

// The output has ceil(len(x)/q) samples, in every mode.
func TestDecimateLength(t *testing.T) {
	modes := map[string][]DecimateOption{
		"iir":        nil,
		"fir":        {DecimateFIR()},
		"matlab iir": {MATLABDecimate()},
		"matlab fir": {DecimateFIR(), MATLABDecimate()},
	}
	for n := 28; n <= 40; n++ {
		x := noise(n, uint64(n))
		for q := 2; q <= 6; q++ {
			for name, opts := range modes {
				y, err := Decimate(x, q, opts...)
				require.NoError(t, err, "n %d, q %d, %s", n, q, name)
				assert.Len(t, y, (n+q-1)/q, "n %d, q %d, %s", n, q, name)
			}
		}
	}
}

// A q of 1 returns a copy of x, unfiltered.
func TestDecimateOne(t *testing.T) {
	x := noise(10, 5)
	y, err := Decimate(x, 1)
	require.NoError(t, err)
	assert.Equal(t, x, y)
	y[0]++
	assert.NotEqual(t, x[0], y[0], "a q of 1 returns a copy, not x itself")
}

func TestDecimateLeavesInputUnchanged(t *testing.T) {
	x := noise(100, 6)
	xCopy := slices.Clone(x)
	for _, opts := range [][]DecimateOption{nil, {DecimateFIR(), DecimatePaddingOdd()}, {MATLABDecimate()}} {
		_, err := Decimate(x, 3, opts...)
		require.NoError(t, err)
		assert.Equal(t, xCopy, x)
	}
}

func TestDecimateEmpty(t *testing.T) {
	for _, opts := range [][]DecimateOption{nil, {DecimateFIR()}, {MATLABDecimate()}} {
		y, err := Decimate([]float64{}, 3, opts...)
		require.NoError(t, err)
		assert.NotNil(t, y)
		assert.Empty(t, y)
	}
}

func TestDecimateErrors(t *testing.T) {
	x := noise(100, 7)
	for _, q := range []int{0, -1, math.MinInt} {
		_, err := Decimate(x, q)
		assert.ErrorIs(t, err, ErrInvalidParameter, "q %d", q)
	}
	for _, n := range []int{0, -1} {
		_, err := Decimate(x, 3, DecimateOrder(n))
		assert.ErrorIs(t, err, ErrInvalidParameter, "order %d", n)
	}
}

// Each mode needs x longer than its padding:
// 27 samples for the default IIR filter, 24 for MATLAB's, and 15 for MATLAB's FIR filter.
// The FIR mode pads with zeros by default, so any length works.
func TestDecimateShortest(t *testing.T) {
	for _, tc := range []struct {
		name    string
		opts    []DecimateOption
		padding int
	}{
		{"iir", nil, 27},
		{"matlab iir", []DecimateOption{MATLABDecimate()}, 24},
		{"matlab fir", []DecimateOption{DecimateFIR(), MATLABDecimate()}, 15},
		{"fir odd", []DecimateOption{DecimateFIR(), DecimatePaddingOdd()}, 30},
	} {
		_, err := Decimate(noise(tc.padding, 8), 3, tc.opts...)
		assert.ErrorIs(t, err, ErrSignalTooShort, tc.name)
		_, err = Decimate(noise(tc.padding+1, 8), 3, tc.opts...)
		assert.NoError(t, err, tc.name)
	}
	y, err := Decimate(noise(2, 8), 3, DecimateFIR())
	require.NoError(t, err)
	assert.Len(t, y, 1)
}
