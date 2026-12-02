package waveform

import (
	"math"

	"github.com/cxd309/tukey/fft"
)

// fftShaping scales the white noise w's spectrum by (2πf)^(-alpha/2), with f as a fraction of the sample rate.
// Its power spectral density is (2πf)^-alpha at every frequency up to fs/2, with nothing at 0Hz.
// That's the low-frequecy limit of Kasdin's filter's density, so the two agree in level there.
// The shaping is circular, so the noise is perioodic: it has no start-up transient and its ends join.
// At an alpha of 0 the shaping is 1, so w is returned as is.
func fftShaping(w []float64, alpha float64) (x []float64) {
	n := len(w)
	if alpha == 0 || n == 0 {
		x = w
		return
	}
	spectrum, err := fft.ForwardReal(w)
	if err != nil {
		panic(err) // w isn't empty and there are no option, so ForwardReal really shouldn't fail
	}
	spectrum[0] = 0
	for k := 1; k < len(spectrum); k++ {
		f := float64(k) / float64(n)
		spectrum[k] *= complex(math.Pow(2*math.Pi*f, -alpha/2), 0)
	}
	x, err = fft.InverseReal(spectrum, n)
	if err != nil {
		panic(err) // n is at least 1 and there are no options, so InverseReal really shouldn't fail
	}
	return
}
