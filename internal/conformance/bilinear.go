package conformance

import (
	"strings"

	"github.com/cxd309/tukey/dsp"
	"github.com/cxd309/tukey/internal/reference"
)

type bilinearVector struct {
	reference.Meta
	Params struct {
		B  reference.Floats `json:"b"`
		A  reference.Floats `json:"a"`
		Fs float64          `json:"fs"`
	} `json:"params"`
	Output struct {
		B reference.Floats `json:"b"`
		A reference.Floats `json:"a"`
	} `json:"output"`
}

// The bilinear suites, measured on both architectures.
// The SciPy side is the exact answer, rounded once,
// as scipy.signal.bilinear drops leading values of b of 1e-14 or less, so it has 1 value of 5 for butter4_2hz_at_48k.
// Measured: worst 1.9e-16 against it, so the tolerance stays at 1e-14.
//
// MATLAB goes through state space, and finds b as a difference of two polynomials the size of a, which cancels when b is small.
// Without the Butterworth cases it's worst at 4.8e-15, on a_weighting's b.
// butter4_bandpass, whose b is about 1e-3 beside an a of 30, is 3.8e-11 off, so it has a suite of its own.
// butter4_2hz_at_48k, whose b is about 1e-16, is 3.5 times its own size off, so it isn't compared.
// Tolerance: about 10 times the worst.
//
// MATLAB has no vectors for a b of higher degree than a, which it doesn't allow,
// or for a plain gain, which it reads as zeros and poles.
var (
	bilinearSciPySuite  = newSuite("Bilinear", reference.SourceSciPy, "bilinear", tolerance(1e-14), bilinearOutputs)
	bilinearMATLABSuite = newSuiteOf("Bilinear", reference.SourceMATLAB, "bilinear", tolerance(1e-13), bilinearOutputs,
		func(file string) bool { return !strings.HasPrefix(file, "butter4_") })
	bilinearSmallBMATLABSuite = newSuiteOf("Bilinear small b", reference.SourceMATLAB, "bilinear", tolerance(1e-9), bilinearOutputs,
		func(file string) bool { return strings.HasPrefix(file, "butter4_bandpass") })
)

// bilinearOutputs pairs dsp.Bilinear's b and a with a vector's.
func bilinearOutputs(v bilinearVector) (outputs []Output, err error) {
	bz, az, err := dsp.Bilinear(v.Params.B, v.Params.A, v.Params.Fs)
	if err != nil {
		return nil, err
	}
	outputs = []Output{
		{Name: "b", Got: bz, Want: v.Output.B},
		{Name: "a", Got: az, Want: v.Output.A},
	}
	return
}
