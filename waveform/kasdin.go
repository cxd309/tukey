package waveform

import (
	"github.com/cxd309/tukey/dsp"
	"github.com/cxd309/tukey/internal/special"
)

// kasdin filters the white noise w by Kasdin's filter starting from rest
//
//	(1 - z^-1)^(-alpha/2)
//
// The filter is as long as w, so no output sample loses any of its history to truncation.
// Its power spectral density of |2 sin(πf)|^-alpha which is is close to f^-alpha below about fs/4.
// At an alpha of 0 the filter is 1, so w is returned as is
func kasdin(w []float64, alpha float64) (x []float64) {
	if alpha == 0 || len(w) == 0 {
		x = w
		return
	}
	c, err := dsp.Convolve(w, kasdinCoefficients(alpha, len(w)))
	if err != nil {
		panic(err) // w and the coefficients aren't empty and there are no options, so Convolve can't fail
	}
	x = c[:len(w):len(w)]
	return
}

// kasdinTaps filters the white noise w by Kasdin's filter truncated to m coefficients, starting from rest.
// For an alpha above 0 it truncates the filter's inverse, (1 - z^-1)^(alpha/2), and runs it as an all-pole filter.
// For an alpha below 0 it truncates the filter itself, (1 - z^-1)^(-alpha/2), and runs it as an FIR filter.
// At an alpha of 0 the filter is 1, so w is returned as is.
func kasdinTaps(w []float64, alpha float64, m int) (x []float64) {
	if alpha == 0 || len(w) == 0 {
		x = w
		return
	}
	var err error
	if alpha > 0 {
		x, err = dsp.Filter([]float64{1}, kasdinCoefficients(-alpha, m), w)
	} else {
		x, err = dsp.Filter(kasdinCoefficients(alpha, m), []float64{1}, w)
	}
	if err != nil {
		panic(err) // the coefficients are finite, at least 1 long and start with 1, so Filter really shouldn't fail
	}
	return
}

// kasdinCoefficients is the first m terms of the impulse response of
//
//	(1 - z^-1)^(-alpha/2)
//
// They follow h[0] = 1 and h[k] = h[k-1]·(k-1+alpha/2)/k.
// The recurrence runs in double-double, so each term is within about a ULP of exact.
// In float64 it drifts by over 1000 ULP across 2^20 terms
func kasdinCoefficients(alpha float64, m int) (h []float64) {
	h = make([]float64, m)
	if m == 0 {
		return
	}
	half := alpha / 2
	term := special.Exact(1)
	h[0] = 1
	for k := 1; k < m; k++ {
		term = term.Mul(special.SumOf(float64(k-1), half)).Div(special.Exact(float64(k)))
		h[k] = term.Float64()
	}
	return
}
