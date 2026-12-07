package conformance

import (
	"github.com/cxd309/tukey/dsp"
	"github.com/cxd309/tukey/internal/reference"
)

type upFirDnVector struct {
	reference.Meta
	Params struct {
		H    []float64 `json:"h"`
		X    []float64 `json:"x"`
		Up   int       `json:"up"`
		Down int       `json:"down"`
	} `json:"params"`
	Output struct {
		Y []float64 `json:"y"`
	} `json:"output"`
}

// UpFirDn, measured on both architectures.
// The SciPy side is exact, each output its exact sum of exact products, and UpFirDn matches it exactly.
// MATLAB's upfirdn is within 2.9e-16 of the largest output, on resample_filter's 61 taps.
var (
	upFirDnSciPySuite  = newSuite("UpFirDn", reference.SourceSciPy, "upfirdn", tolerance(1e-14), upFirDnOutputs)
	upFirDnMATLABSuite = newSuite("UpFirDn", reference.SourceMATLAB, "upfirdn", tolerance(1e-14), upFirDnOutputs)
)

// upFirDnOutputs pairs dsp.UpFirDn with a vector's output.
func upFirDnOutputs(v upFirDnVector) (outputs []Output, err error) {
	y, err := dsp.UpFirDn(v.Params.H, v.Params.X, v.Params.Up, v.Params.Down)
	if err != nil {
		return nil, err
	}
	outputs = []Output{{Name: "y", Got: y, Want: v.Output.Y}}
	return
}
