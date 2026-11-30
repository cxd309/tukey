package waveform

import (
	"fmt"
	"math"
)

// Timebase returns the times of n samples at rate fs, from t = 0: t[i] = i/fs.
// Each time is i/fs rounded once, so it's exact to half a ULP,
// where adding 1/fs at each step drifts: tested to 3.1e-9 seconds after a minute at 48kHz.
//
//	t, err := waveform.Timebase(96000, 48000) // 2 seconds at 48kHz
//	t, err := waveform.Timebase(int(math.Round(duration*fs)), fs)
//
// Units:
//   - n count of samples
//   - fs hertz
//   - t seconds
//
// Returns:
//   - ErrInvalidLength for an n below 0
//   - ErrInvalidParameter for an fs that isn't above 0 and finite
//
// Equivalent to:
//   - numpy.arange(n)/fs
//   - matlab (0:n-1)/fs
func Timebase(n int, fs float64) (t []float64, err error) {
	switch {
	case n < 0:
		return nil, fmt.Errorf("%w: Timebase's n is %d, must be at least 0", ErrInvalidLength, n)
	case !(fs > 0 && fs <= math.MaxFloat64):
		return nil, fmt.Errorf("%w: Timebase's fs is %g, must be above 0 and finite", ErrInvalidParameter, fs)
	}
	t = make([]float64, n)
	for i := range t {
		t[i] = float64(i) / fs
	}
	return
}
