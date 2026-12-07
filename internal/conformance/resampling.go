package conformance

import (
	"github.com/cxd309/tukey/dsp"
	"github.com/cxd309/tukey/internal/floats"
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

type resamplePolyVector struct {
	reference.Meta
	Params struct {
		X    []float64 `json:"x"`
		Up   int       `json:"up"`
		Down int       `json:"down"`
		Half *int      `json:"half"` // null for the default design
		Beta *float64  `json:"beta"`
		H    []float64 `json:"h"` // null for a Kaiser design
	} `json:"params"`
	Output struct {
		Y []float64 `json:"y"`
	} `json:"output"`
}

// ResamplePoly, measured on both architectures.
var (
	resamplePolySciPySuite  = newSuite("ResamplePoly", reference.SourceSciPy, "resample_poly", tolerance(1e-14), resamplePolyOutputs(reference.SourceSciPy))
	resamplePolyMATLABSuite = newSuite("ResamplePoly", reference.SourceMATLAB, "resample_poly", tolerance(1e-14), resamplePolyOutputs(reference.SourceMATLAB))
)

// resamplePolyOutputs pairs dsp.ResamplePoly with a vector's output.
// MATLAB's resample(x, p, q, b) doesn't scale b by p, so its b is ResampleFilter's h divided by up.
// For an even len(b) its delay is one upsampled sample longer, a documented difference, so those aren't compared.
func resamplePolyOutputs(source reference.Source) func(v resamplePolyVector) ([]Output, error) {
	return func(v resamplePolyVector) (outputs []Output, err error) {
		p := v.Params
		var opts []dsp.ResampleOption
		switch {
		case p.H != nil && source == reference.SourceMATLAB:
			if len(p.H)%2 == 0 {
				return nil, nil
			}
			opts = append(opts, dsp.ResampleFilter(floats.Scaled(p.H, 1/float64(p.Up))))
		case p.H != nil:
			opts = append(opts, dsp.ResampleFilter(p.H))
		case p.Half != nil:
			opts = append(opts, dsp.ResampleKaiser(*p.Half, *p.Beta))
		}
		y, err := dsp.ResamplePoly(p.X, p.Up, p.Down, opts...)
		if err != nil {
			return nil, err
		}
		outputs = []Output{{Name: "y", Got: y, Want: v.Output.Y}}
		return
	}
}
