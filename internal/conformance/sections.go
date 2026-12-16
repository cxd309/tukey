package conformance

import (
	"slices"

	"github.com/cxd309/tukey/dsp"
	"github.com/cxd309/tukey/internal/reference"
)

type sos2zpkVector struct {
	reference.Meta
	Params sosParams `json:"params"`
	Output zpkOutput `json:"output"`
}

type sos2tfVector struct {
	reference.Meta
	Params sosParams `json:"params"`
	Output struct {
		B []float64 `json:"b"`
		A []float64 `json:"a"`
	} `json:"output"`
}

type sosParams struct {
	Sos dsp.SOS `json:"sos"`
}

// The sos2zpk and sos2tf suites, measured on both architectures.
// The SciPy side is the exact answer, rounded once, as scipy.signal.sos2zpk moves zeros to 0 in a section
// whose b0 is 1e-14 or less, and scipy.signal.sos2tf drops a delay.
// SOS.ZPK and SOS.BA round the exact answer too, so they're exact.
//
// MATLAB's sos2zp keeps zeros and poles at 0 that cancel if there's more than one section,
// and its sos2tf the zeros at the end of b and a if there's only one, so they're left out before comparing.
// Measured: sos2zp worst 1.5e-14, on butter8_lp0.01's poles, and sos2tf worst 3.9e-14, on butter10_bp0.3-0.31's b.
// Tolerance: about 10 times the worst.
var (
	sos2zpkSciPySuite  = newSuite("SOS.ZPK", reference.SourceSciPy, "sos2zpk", tolerance(0), sos2zpkOutputs)
	sos2zpkMATLABSuite = newSuite("SOS.ZPK", reference.SourceMATLAB, "sos2zpk", tolerance(2e-13), sos2zpkOutputs)

	sos2tfSciPySuite  = newSuite("SOS.BA", reference.SourceSciPy, "sos2tf", tolerance(0), sos2tfOutputs)
	sos2tfMATLABSuite = newSuite("SOS.BA", reference.SourceMATLAB, "sos2tf", tolerance(5e-13), sos2tfOutputs)
)

// sos2zpkOutputs pairs SOS.ZPK's zeros, poles and gain with a vector's, each root against the nearest.
func sos2zpkOutputs(v sos2zpkVector) (outputs []Output, err error) {
	f, err := v.Params.Sos.ZPK()
	if err != nil {
		return nil, err
	}
	zeros, poles, err := v.Output.roots()
	if err != nil {
		return nil, err
	}
	for slices.Contains(zeros, 0) && slices.Contains(poles, 0) {
		zero, pole := slices.Index(zeros, 0), slices.Index(poles, 0)
		zeros, poles = slices.Delete(zeros, zero, zero+1), slices.Delete(poles, pole, pole+1)
	}
	return zpkOutputs(f, zeros, poles, v.Output.K)
}

// sos2tfOutputs pairs SOS.BA's b and a with a vector's.
func sos2tfOutputs(v sos2tfVector) (outputs []Output, err error) {
	b, a, err := v.Params.Sos.BA()
	if err != nil {
		return nil, err
	}
	wantB, wantA := v.Output.B, v.Output.A
	for n := len(wantB); n == len(wantA) && n > 1 && wantB[n-1] == 0 && wantA[n-1] == 0; n-- {
		wantB, wantA = wantB[:n-1], wantA[:n-1]
	}
	outputs = []Output{
		{Name: "b", Got: b, Want: wantB},
		{Name: "a", Got: a, Want: wantA},
	}
	return
}
