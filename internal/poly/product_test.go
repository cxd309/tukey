package poly

import (
	"math"
	"testing"

	"github.com/stretchr/testify/assert"
)

func TestProduct(t *testing.T) {
	for _, c := range []struct {
		name    string
		factors [][]float64
		want    []float64
	}{
		{"nothing", nil, []float64{1}},
		{"one factor", [][]float64{{2, 0, -3}}, []float64{2, 0, -3}},
		{"constants", [][]float64{{2}, {-3}, {0.5}}, []float64{-3}},
		{"(z + 1)(z - 2)(2z + 1)", [][]float64{{1, 1}, {1, -2}, {2, 1}}, []float64{2, -1, -5, -2}},
		{"zeros at either end stay", [][]float64{{0, 1}, {1, 0}}, []float64{0, 1, 0}},
		// the middle is (1 + ε)² - (1 + 2ε) = ε², where float64 gives 0
		{"cancelling", [][]float64{{1 + 0x1p-30, -1 - 0x1p-29}, {1, 1 + 0x1p-30}}, []float64{1 + 0x1p-30, 0x1p-60, -1 - 3*0x1p-30}},
		// the first two make 1 + 3·2^-27 and half a last bit, which float64 rounds away before the third adds another
		{"rounded only once", [][]float64{{1 + 0x1p-27}, {1 + 0x1p-26}, {1 + 0x1p-52}}, []float64{1 + 3*0x1p-27 + 0x1p-51}},
		{"past the range on the way", [][]float64{{0x1p1000}, {0x1p1000}, {0x1p-1000}}, []float64{0x1p1000}},
		{"too large", [][]float64{{1e300}, {-1e300}}, []float64{math.Inf(-1)}},
	} {
		assert.Equal(t, c.want, Product(c.factors), c.name)
	}
}
