package conformance

import (
	"fmt"
	"slices"

	"github.com/cxd309/tukey/dsp"
	"github.com/cxd309/tukey/internal/reference"
)

type tf2zpkVector struct {
	reference.Meta
	Params struct {
		B []float64 `json:"b"`
		A []float64 `json:"a"`
	} `json:"params"`
	Output zpkOutput `json:"output"`
}

type zpkOutput struct {
	Z reference.Complex `json:"z"`
	P reference.Complex `json:"p"`
	K float64           `json:"k"`
}

// The tf2zpk suites, measured on both architectures.
// The SciPy side is the exact roots, each rounded once, as scipy.signal.tf2zpk loses digits on crowded roots,
// 7.7e-3 off at worst, on butter8's zeros, drops leading values of b of 1e-14 or less,
// and doesn't pad b and a to the same length.
// ZPKFromBA rounds the exact roots too, so it's exact.
//
// MATLAB finds the same eigenvalues as SciPy, so it's only compared where the roots are well separated,
// worst 6.8e-15, on ellip6's poles.
// It's 6.6e-6 from exact on a triple root, and 1.1e-2 on butter8's zeros and 1.7e-2 on butter8_low's poles.
// Tolerance: about 10 times the worst.
var (
	tf2zpkSciPySuite  = newSuite("ZPKFromBA", reference.SourceSciPy, "tf2zpk", tolerance(0), tf2zpkOutputs)
	tf2zpkMATLABSuite = newSuiteOf("ZPKFromBA", reference.SourceMATLAB, "tf2zpk", tolerance(1e-13), tf2zpkOutputs,
		func(file string) bool { return !slices.Contains(tf2zpkCrowded, file) })
)

// tf2zpkCrowded are the vectors with repeated or crowded roots, which MATLAB loses digits on.
var tf2zpkCrowded = []string{
	"a_weighting.json",
	"butter4.json",
	"butter4_2hz_at_48k.json",
	"butter4_narrow.json",
	"butter8.json",
	"butter8_low.json",
	"close.json",
	"repeated.json",
}

// tf2zpkOutputs pairs dsp.ZPKFromBA's zeros, poles and gain with a vector's.
func tf2zpkOutputs(v tf2zpkVector) (outputs []Output, err error) {
	f, err := dsp.ZPKFromBA(v.Params.B, v.Params.A)
	if err != nil {
		return nil, err
	}
	zeros, poles, err := v.Output.roots()
	if err != nil {
		return nil, err
	}
	return zpkOutputs(f, zeros, poles, v.Output.K)
}

// roots is the vector's zeros and poles.
func (o zpkOutput) roots() (zeros, poles []complex128, err error) {
	if zeros, err = o.Z.Values(); err != nil {
		return nil, nil, err
	}
	if poles, err = o.P.Values(); err != nil {
		return nil, nil, err
	}
	return
}

// zpkOutputs pairs f with the zeros, poles and gain wanted, each root against the nearest.
func zpkOutputs(f dsp.ZPK, zeros, poles []complex128, gain float64) (outputs []Output, err error) {
	gotZeros, err := nearestRoots(f.Zeros, zeros)
	if err != nil {
		return nil, fmt.Errorf("zeros: %w", err)
	}
	gotPoles, err := nearestRoots(f.Poles, poles)
	if err != nil {
		return nil, fmt.Errorf("poles: %w", err)
	}
	outputs = []Output{
		{Name: "z", GotComplex: gotZeros, WantComplex: zeros},
		{Name: "p", GotComplex: gotPoles, WantComplex: poles},
		{Name: "k", Got: []float64{f.Gain}, Want: []float64{gain}},
	}
	return
}
