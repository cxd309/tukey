package dsp

import (
	"fmt"
	"math"
	"slices"
	"testing"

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
