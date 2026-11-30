package waveform

import "fmt"

// UnitImpulse returns n samples of a unit impulse, 0 everywhere apart from 1 at index.
// Unlike the other waveforms it takes a length rather than sample times, as it's a sequence, not a function of t.
//
//	x, err := waveform.UnitImpulse(1024, 512) // an impulse at the centre, idx='mid' in scipy
//
// Units:
//   - n is a count of samples
//   - index is a sample index, from 0
//   - x is dimensionless, 0 or 1
//
// Returns:
//   - ErrInvalidLength for an n below 0
//   - ErrInvalidParameter for an index outside 0 to n - 1, including any index when n is 0
//
// Equivalent to:
//   - scipy.signal.unit_impulse(n, index), with scipy's idx='mid' as n/2,
//     and without its negative indicies, which count from the end
//   - matlab has no equivalent
func UnitImpulse(n, index int) (x []float64, err error) {
	switch {
	case n < 0:
		return nil, fmt.Errorf("%w: UnitImpulse's n is %d, must be at least 0", ErrInvalidLength, n)
	case index < 0 || index >= n:
		return nil, fmt.Errorf("%w: UnitImpulse's index is %d, must be from 0 to n-1 = %d", ErrInvalidParameter, index, n-1)
	}
	x = make([]float64, n)
	x[index] = 1
	return
}
