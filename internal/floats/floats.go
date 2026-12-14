package floats

import (
	"math"
	"slices"
)

// Epsilon is the gap between 1 and the next float64, 2^-52:
// the relative size of one rounding, and so the unit for expressing relative error in ULPs.
// It can undercount by up to a factor of 2,
// as the relative gap between neighbouring float64s varies between 2^-53 and 2^-52 within each power of two.
const Epsilon = 0x1p-52

// Sum is a running sum with Neumaier's compensation:
// it keeps the low bits each addition round off, and adds them back in Total.
// A sum of many small values with a few large ones stays accurate,
// where a plain sum loses the small values' low bits.
// The zero Sum is empty.
type Sum struct {
	sum  float64
	lost float64 // the low bits rounded off so far
}

// Add adds v to the sum.
func (s *Sum) Add(v float64) {
	s.sum, s.lost = compensatedAdd(s.sum, s.lost, v)
}

// AddSum adds everything other holds
func (s *Sum) AddSum(other Sum) {
	s.Add(other.sum)
	s.lost += other.lost
}

// compensatedAdd is one step of Neumaier's sum: sum + v, with the bits that addition rounds of added to lost.
// It takes and returns plan values, so a loop can keep sum and lost in registers.
func compensatedAdd(sum, lost, v float64) (newSum, newLost float64) {
	newSum = sum + v
	if math.Abs(sum) >= math.Abs(v) {
		newLost = lost + ((sum - newSum) + v)
	} else {
		newLost = lost + ((v - newSum) + sum)
	}
	return
}

// Total is the sum of everything added, with the lost bits restored.
// An infinite or NaN sum is returned as it is,
// as its lost bits are then Inf - Inf, which is NaN, and mean nothing beside it.
func (s Sum) Total() (total float64) {
	if math.IsInf(s.sum, 0) || math.IsNaN(s.sum) {
		total = s.sum
		return
	}
	total = s.sum + s.lost
	return
}

// Scaled returns a new slice holding v multiplied by s.
func Scaled(v []float64, s float64) (out []float64) {
	out = make([]float64, len(v))
	for i := range v {
		out[i] = v[i] * s
	}
	return
}

// Reversed returns a new slice holding v in reverse order.
func Reversed(v []float64) (r []float64) {
	r = slices.Clone(v)
	slices.Reverse(r)
	return
}

// Dot is Σ w[k]·x[k], as if summed exactly and rounded once.
// Each product's rounding error is recovered by FMA, and every term is summed with compensation.
// The one exception is terms that cancel to far below their own size.
// An infinite product has no rounding error to recover, and is summed as it is.
func Dot(w, x []float64) (dot float64) {
	// The sum is kept in locals rather than a Sum, whose fields would go to memory and back on every add.
	var sum, lost float64
	for k := range w {
		product := float64(w[k] * x[k])
		sum, lost = compensatedAdd(sum, lost, product)
		if !math.IsInf(product, 0) {
			sum, lost = compensatedAdd(sum, lost, math.FMA(w[k], x[k], -product))
		}
	}
	dot = Sum{sum: sum, lost: lost}.Total()
	return
}

// Midpoint is (a + b)/2, rounded once.
// a + b rounds once, and halving it is exact unless the half is subnormal.
// A subnormal half means a + b was on the subnormals' grid, so it was exact.
// Only an overflowing a + b needs a/2 + b/2, where each half is exact.
func Midpoint(a, b float64) (mid float64) {
	sum := a + b
	if math.IsInf(sum, 0) && !math.IsInf(a, 0) && !math.IsInf(b, 0) {
		mid = a/2 + b/2
		return
	}
	mid = sum / 2
	return
}

// InfiniteEnd is the value fraction t of the way along the line from a to b,
// when a or b is infinite, as its limit.
// t may be outside [0, 1], to extrapolate.
// With one end infinite, the line is that infinity on its side of the finite end,
// the finite end itself, and the opposite infinity beyond it.
// With both ends infinite it's a at t = 0, b at t = 1, and the shared infinity between them,
// and NaN anywhere else.
// Plain interpolation gives NaN instead, from Inf - Inf or 0·Inf.
// ok is false when neither end is infinite, for the caller to interpolate as usual.
func InfiniteEnd(a, b, t float64) (v float64, ok bool) {
	aInf, bInf := math.IsInf(a, 0), math.IsInf(b, 0)
	switch {
	case !aInf && !bInf:
		return 0, false
	case t == 0:
		return a, true
	case t == 1:
		return b, true
	case aInf && bInf:
		if a == b && t > 0 && t < 1 {
			return a, true
		}
		return math.NaN(), true
	case aInf && t < 1:
		return a, true
	case aInf:
		return -a, true
	case t > 0:
		return b, true
	}
	return -b, true
}

// AddProduct adds a·b exactly: its rounded product, then that product's rounding error.
// An infinite product has no finite rounding error, so only the product is added.
func (s *Sum) AddProduct(a, b float64) {
	p := float64(a * b) // the conversion rounds, so p can't be fused into the sum
	s.Add(p)
	if !math.IsInf(p, 0) {
		s.Add(math.FMA(a, b, -p))
	}
}
