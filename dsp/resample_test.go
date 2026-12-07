package dsp

import (
	"fmt"
	"math"
	"slices"
	"testing"

	"github.com/cxd309/tukey/window"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// upFirDnDirect is UpFirDn the direct way: zeros inserted, the full convolution by method, then every down-th output.
func upFirDnDirect(t testing.TB, h, x []float64, up, down int, method ConvolveOption) (y []float64) {
	upsampled := make([]float64, (len(x)-1)*up+1)
	for i, v := range x {
		upsampled[i*up] = v
	}
	full, err := Convolve(upsampled, h, method)
	require.NoError(t, err)
	for k := 0; k < len(full); k += down {
		y = append(y, full[k])
	}
	return
}

// The polyphase sum leaves out only products with an inserted zero, which add nothing to a compensated sum,
// so it equals the direct form exactly, at every length and ratio, including filters shorter than up.
func TestUpFirDnDirect(t *testing.T) {
	for up := 1; up <= 5; up++ {
		for down := 1; down <= 5; down++ {
			for nh := 1; nh <= 9; nh++ {
				for nx := 1; nx <= 12; nx++ {
					h, x := noise(nh, uint64(nh)), noise(nx, uint64(100+nx))
					y, err := UpFirDn(h, x, up, down)
					require.NoError(t, err)
					want := upFirDnDirect(t, h, x, up, down, ConvolveDirect())
					require.Equal(t, want, y, "up %d, down %d, len(h) %d, len(x) %d", up, down, nh, nx)
					assert.Len(t, y, ((nx-1)*up+nh+down-1)/down)
				}
			}
		}
	}
}

// At up = down = 1 it's the full convolution.
func TestUpFirDnConvolve(t *testing.T) {
	h, x := noise(7, 1), noise(40, 2)
	y, err := UpFirDn(h, x, 1, 1)
	require.NoError(t, err)
	want, err := Convolve(x, h, ConvolveDirect())
	require.NoError(t, err)
	assert.Equal(t, want, y)
}

// Small integers are summed exactly: x = [1, 10, 100, 1000] upsampled by 2 is [1, 0, 10, 0, 100, 0, 1000].
func TestUpFirDnIntegers(t *testing.T) {
	y, err := UpFirDn([]float64{1, 2, 3}, []float64{1, 10, 100, 1000}, 2, 1)
	require.NoError(t, err)
	assert.Equal(t, []float64{1, 2, 13, 20, 130, 200, 1300, 2000, 3000}, y)
}

// An infinite product has no finite rounding error, so it gives an infinite output rather than NaN.
func TestUpFirDnInfinite(t *testing.T) {
	y, err := UpFirDn([]float64{1e300, 0.5}, []float64{1e300, 1}, 1, 1)
	require.NoError(t, err)
	require.Len(t, y, 3)
	assert.Equal(t, math.Inf(1), y[0])
	assert.False(t, math.IsNaN(y[1]) || math.IsInf(y[1], 0))
	assert.Equal(t, 0.5, y[2])
}

func TestUpFirDnEmpty(t *testing.T) {
	y, err := UpFirDn([]float64{1, 2, 3}, []float64{}, 2, 1)
	require.NoError(t, err)
	assert.NotNil(t, y)
	assert.Empty(t, y)
}

func TestUpFirDnLeavesInputsUnchanged(t *testing.T) {
	h, x := noise(9, 1), noise(30, 2)
	hCopy, xCopy := slices.Clone(h), slices.Clone(x)
	_, err := UpFirDn(h, x, 3, 2)
	require.NoError(t, err)
	assert.Equal(t, hCopy, h)
	assert.Equal(t, xCopy, x)
}

func TestUpFirDnErrors(t *testing.T) {
	x := []float64{1, 2, 3}
	_, err := UpFirDn(nil, x, 1, 1)
	assert.ErrorIs(t, err, ErrSignalTooShort)
	_, err = UpFirDn([]float64{}, x, 1, 1)
	assert.ErrorIs(t, err, ErrSignalTooShort)
	for _, ratio := range [][2]int{{0, 1}, {1, 0}, {-1, 1}, {1, -1}, {math.MinInt, 1}} {
		_, err = UpFirDn([]float64{1}, x, ratio[0], ratio[1])
		assert.ErrorIs(t, err, ErrInvalidParameter, "up %d, down %d", ratio[0], ratio[1])
	}
}

// UpFirDn against the direct form it replaces, at resample_poly's filter lengths, half-length 10·max(up, down).
// The direct form convolves by whichever of direct or FFT is faster, as it would in practice.
func BenchmarkUpFirDn(b *testing.B) {
	for _, ratio := range [][2]int{{3, 2}, {2, 3}, {1, 4}, {160, 147}} {
		up, down := ratio[0], ratio[1]
		h, x := noise(2*10*max(up, down)+1, 1), noise(1<<14, 2)
		b.Run(fmt.Sprintf("%d_%d/polyphase", up, down), func(b *testing.B) {
			b.ReportAllocs()
			for range b.N {
				if _, err := UpFirDn(h, x, up, down); err != nil {
					b.Fatal(err)
				}
			}
		})
		b.Run(fmt.Sprintf("%d_%d/direct", up, down), func(b *testing.B) {
			b.ReportAllocs()
			for range b.N {
				upFirDnDirect(b, h, x, up, down, ConvolveAuto())
			}
		})
	}
}

// defaultResampleFilter is ResamplePoly's default design for up and down, already reduced.
func defaultResampleFilter(t *testing.T, up, down int) (h []float64) {
	rate := max(up, down)
	w, err := window.Kaiser(2*10*rate+1, 5)
	require.NoError(t, err)
	h, err = FIRWin(w, Lowpass(1/float64(rate)))
	require.NoError(t, err)
	return
}

// A tone well inside both Nyquists keeps its shape, sampled at the new rate, away from the zero-padded ends.
// The bound is the Kaiser design's passband ripple at beta 5, about 0.3%, not rounding.
// Measured: worst 1.5e-3 at 3/2, 5.2e-4 at 2/3 and 1.7e-3 at 160/147.
func TestResamplePolyTone(t *testing.T) {
	const n, f = 600, 0.05 // f in cycles per input sample
	x := make([]float64, n)
	for k := range x {
		x[k] = math.Cos(2 * math.Pi * f * float64(k))
	}
	for _, ratio := range [][2]int{{3, 2}, {2, 3}, {160, 147}} {
		up, down := ratio[0], ratio[1]
		y, err := ResamplePoly(x, up, down)
		require.NoError(t, err)
		require.Len(t, y, (n*up+down-1)/down)
		edge := len(y) / 6
		for k := edge; k < len(y)-edge; k++ {
			want := math.Cos(2 * math.Pi * f * float64(k) * float64(down) / float64(up))
			assert.InDelta(t, want, y[k], 5e-3, "up %d, down %d, sample %d", up, down, k)
		}
	}
}

// The output has ceil(len(x)·up/down) samples, at every small ratio and length.
func TestResamplePolyLength(t *testing.T) {
	for up := 1; up <= 6; up++ {
		for down := 1; down <= 6; down++ {
			for n := 1; n <= 9; n++ {
				y, err := ResamplePoly(noise(n, uint64(n)), up, down)
				require.NoError(t, err)
				assert.Len(t, y, (n*up+down-1)/down, "up %d, down %d, n %d", up, down, n)
			}
		}
	}
}

// up and down are reduced by their gcd first, so 6/4 is 3/2 exactly, and 3/3 is a copy of x.
func TestResamplePolyReduces(t *testing.T) {
	x := noise(100, 1)
	want, err := ResamplePoly(x, 3, 2)
	require.NoError(t, err)
	got, err := ResamplePoly(x, 6, 4)
	require.NoError(t, err)
	assert.Equal(t, want, got)

	same, err := ResamplePoly(x, 3, 3)
	require.NoError(t, err)
	assert.Equal(t, x, same)
	same[0]++
	assert.NotEqual(t, x[0], same[0], "a ratio of 1 returns a copy, not x itself")
}

// The default design is window.Kaiser with FIRWin, and ResampleKaiser(10, 5) is the default.
func TestResamplePolyDefaultFilter(t *testing.T) {
	x := noise(100, 2)
	want, err := ResamplePoly(x, 3, 2)
	require.NoError(t, err)
	got, err := ResamplePoly(x, 3, 2, ResampleFilter(defaultResampleFilter(t, 3, 2)))
	require.NoError(t, err)
	assert.Equal(t, want, got)
	got, err = ResamplePoly(x, 3, 2, ResampleKaiser(10, 5))
	require.NoError(t, err)
	assert.Equal(t, want, got)
}

// Of ResampleKaiser and ResampleFilter, the last given is used.
func TestResamplePolyLastOptionWins(t *testing.T) {
	x := noise(100, 3)
	h := []float64{0.25, 0.5, 0.25}
	kaiser, err := ResamplePoly(x, 2, 1, ResampleKaiser(4, 8))
	require.NoError(t, err)
	filter, err := ResamplePoly(x, 2, 1, ResampleFilter(h))
	require.NoError(t, err)
	got, err := ResamplePoly(x, 2, 1, ResampleKaiser(4, 8), ResampleFilter(h))
	require.NoError(t, err)
	assert.Equal(t, filter, got)
	got, err = ResamplePoly(x, 2, 1, ResampleFilter(h), ResampleKaiser(4, 8))
	require.NoError(t, err)
	assert.Equal(t, kaiser, got)
}

// ResampleFilter keeps its own copy of h, and ResamplePoly leaves x unchanged.
func TestResamplePolyLeavesInputsUnchanged(t *testing.T) {
	x, h := noise(50, 4), []float64{0.25, 0.5, 0.25}
	xCopy := slices.Clone(x)
	option := ResampleFilter(h)
	want, err := ResamplePoly(x, 2, 1, option)
	require.NoError(t, err)
	h[1] = 100
	got, err := ResamplePoly(x, 2, 1, option)
	require.NoError(t, err)
	assert.Equal(t, want, got)
	assert.Equal(t, xCopy, x)
}

func TestResamplePolyEmpty(t *testing.T) {
	y, err := ResamplePoly([]float64{}, 3, 2)
	require.NoError(t, err)
	assert.NotNil(t, y)
	assert.Empty(t, y)
}

func TestResamplePolyErrors(t *testing.T) {
	x := noise(20, 5)
	for _, ratio := range [][2]int{{0, 1}, {1, 0}, {-1, 1}, {1, math.MinInt}} {
		_, err := ResamplePoly(x, ratio[0], ratio[1])
		assert.ErrorIs(t, err, ErrInvalidParameter, "up %d, down %d", ratio[0], ratio[1])
	}
	for _, opt := range []ResampleOption{ResampleKaiser(0, 5), ResampleKaiser(-1, 5),
		ResampleKaiser(10, math.NaN()), ResampleKaiser(10, math.Inf(1))} {
		_, err := ResamplePoly(x, 3, 2, opt)
		assert.ErrorIs(t, err, ErrInvalidParameter)
	}
	for _, h := range [][]float64{nil, {}} {
		_, err := ResamplePoly(x, 3, 2, ResampleFilter(h))
		assert.ErrorIs(t, err, ErrSignalTooShort)
	}
}
