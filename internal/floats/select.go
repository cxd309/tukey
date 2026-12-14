package floats

import (
	"math/bits"
	"slices"
)

// Select reorders x so that x[k] is the value sorting would put there,
// with nothing larger before it and nothing smaller after it.
// It's faster than sorting, as only position k is guaranteed in the sorted position,
// either side is not put in order.
// NaN in x is not well handled, NaN is neither smaller or larger than a value so sorting doesn't really work.
func Select(x []float64, k int) {
	first, last := 0, len(x)-1 // the part of x that x[k] is still somewhere in
	for rounds := 2 * bits.Len(uint(len(x))); first < last; rounds-- {
		if rounds == 0 { // the pivots have been unlocky, so finish with a sort
			slices.Sort(x[first : last+1])
			return
		}
		// the median of three samples, as a guess at the middle
		a, b, c := x[first], x[first+(last-first)/2], x[last]
		pivot := max(min(a, b), min(max(a, b), c))

		// move smaller values left and larger ones right, until i and j cross
		i, j := first, last
		for i <= j {
			for x[i] < pivot {
				i++
			}
			for x[j] > pivot {
				j--
			}
			if i <= j {
				x[i], x[j] = x[j], x[i]
				i++
				j--
			}
		}

		switch {
		case k <= j:
			last = j
		case k >= i:
			first = i
		default: // between them is only the pivot's value
			return
		}
	}
}
