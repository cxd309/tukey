package dsp

import (
	"fmt"

	"github.com/cxd309/tukey/internal/floats"
)

// UpFirDn upsamples x by up, filters it with the FIR filter h, then downsamples it by down, in a single pass:
// up - 1 zeros go between each pair of samples, the result is convolved with h, and every down-th output is kept, from the first.
// It computes only the outputs it keeps, each from the taps that meet a sample of x rather than an inserted zero,
// so it costs about len(x)·len(h)/down multiply-adds.
//
//	y, err := dsp.UpFirDn(h, x, 3, 2) // 3/2 the rate, with h as the anti-aliasing filter
//
// There are ceil(((len(x)-1)·up + len(h))/down) outputs, the whole convolution, so h's delay is kept.
// Each output is summed with compensation from exact products, the same as Convolve's direct sum.
// An empty x gives an empty slice.
//
// Units:
//   - y is in x's unit times h's
//   - up and down are counts of samples
//
// Returns:
//   - ErrSignalTooShort for an empty h
//   - ErrInvalidParameter for an up or down below 1
//
// Equivalent to:
//   - scipy.signal.upfirdn(h, x, up, down), except that an empty x gives ceil((len(h) - up) / down) zeros there
//   - matlab upfirdn(x, h, up, down), which takes x first, and errors for an empty x
func UpFirDn(h, x []float64, up, down int) (y []float64, err error) {
	if len(h) == 0 {
		return nil, fmt.Errorf("%w: UpFirDn's h is empty", ErrSignalTooShort)
	}
	if up < 1 || down < 1 {
		return nil, fmt.Errorf("%w: UpFirDn's up and down are %d and %d, must be at least 1", ErrInvalidParameter, up, down)
	}
	if len(x) == 0 {
		return []float64{}, nil
	}
	y = make([]float64, ((len(x)-1)*up+len(h)+down-1)/down)
	for m := range y {
		i, phase := m*down/up, m*down%up // the latest sample of x at or before this output, and how far past it
		var sum floats.Sum
		for t := max(0, i-len(x)+1); t <= i && phase+t*up < len(h); t++ {
			sum.AddProduct(h[phase+t*up], x[i-t])
		}
		y[m] = sum.Total()
	}
	return
}
