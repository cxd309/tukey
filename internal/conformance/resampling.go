package conformance

import (
	"slices"
	"strings"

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
		// Padtype is "constant" or "antireflect", empty in vectors from before it was written.
		Padtype string `json:"padtype"`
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
		if p.Padtype == "antireflect" {
			opts = append(opts, dsp.ResamplePaddingOdd())
		}
		y, err := dsp.ResamplePoly(p.X, p.Up, p.Down, opts...)
		if err != nil {
			return nil, err
		}
		outputs = []Output{{Name: "y", Got: y, Want: v.Output.Y}}
		return
	}
}

type decimateVector struct {
	reference.Meta
	Params struct {
		X     []float64 `json:"x"`
		Q     int       `json:"q"`
		N     *int      `json:"n"`     // null for the default order
		Ftype string    `json:"ftype"` // "iir" or "fir"
	} `json:"params"`
	Output struct {
		Y []float64 `json:"y"`
	} `json:"output"`
}

// largeDecimations are the decimate vectors whose IIR cutoff, 0.8/q, puts the poles near z = 1,
// so MATLAB's filtering by b and a and Decimate's by sections differ far more than rounding.
var largeDecimations = []string{"iir_q8", "iir_q13"}

// isLargeDecimation reports whether a vector file is one of largeDecimations.
func isLargeDecimation(file string) (ok bool) {
	ok = slices.Contains(largeDecimations, strings.TrimSuffix(file, ".json"))
	return
}

// isSmallDecimation reports whether a vector file is any but largeDecimations.
func isSmallDecimation(file string) (ok bool) {
	ok = !isLargeDecimation(file)
	return
}

// Decimate, measured on both architectures, each tolerance about 10 times the worst.
// SciPy also filters by sections, and is within 3.3e-14, on iir_q13, from Cheby1's design rounding magnified near z = 1.
// MATLAB filters by b and a, which loses more as q grows: 2.6e-11 at q = 5 and 2.6e-8 at q = 13.
// Its FIR cases, padded by odd reflection, are within 6.7e-16.
var (
	decimateSciPySuite       = newSuite("Decimate", reference.SourceSciPy, "decimate", tolerance(3e-13), decimateOutputs(reference.SourceSciPy))
	decimateMATLABSuite      = newSuiteOf("Decimate", reference.SourceMATLAB, "decimate", tolerance(3e-10), decimateOutputs(reference.SourceMATLAB), isSmallDecimation)
	decimateLargeMATLABSuite = newSuiteOf("Decimate (large q)", reference.SourceMATLAB, "decimate", tolerance(3e-7), decimateOutputs(reference.SourceMATLAB), isLargeDecimation)
)

// decimateOutputs pairs dsp.Decimate with a vector's output, with MATLABDecimate for MATLAB's.
func decimateOutputs(source reference.Source) func(v decimateVector) ([]Output, error) {
	return func(v decimateVector) (outputs []Output, err error) {
		p := v.Params
		var opts []dsp.DecimateOption
		if p.Ftype == "fir" {
			opts = append(opts, dsp.DecimateFIR())
		}
		if p.N != nil {
			opts = append(opts, dsp.DecimateOrder(*p.N))
		}
		if source == reference.SourceMATLAB {
			opts = append(opts, dsp.MATLABDecimate())
		}
		y, err := dsp.Decimate(p.X, p.Q, opts...)
		if err != nil {
			return nil, err
		}
		outputs = []Output{{Name: "y", Got: y, Want: v.Output.Y}}
		return
	}
}

type resampleVector struct {
	reference.Meta
	Params struct {
		X   []float64 `json:"x"`
		Num int       `json:"num"`
	} `json:"params"`
	Output struct {
		Y []float64 `json:"y"`
	} `json:"output"`
}

// Resample, measured on both architectures.
// The SciPy side is exact, the DFT definition summed in 40 digits, and Resample is within 4.6e-16 of it, on up_prime.
// MATLAB's interpft has the upsampling cases only, and Resample is within 5.9e-16 of it, on up_prime.
var (
	resampleSciPySuite  = newSuite("Resample", reference.SourceSciPy, "resample", tolerance(1e-14), resampleOutputs)
	resampleMATLABSuite = newSuite("Resample", reference.SourceMATLAB, "resample", tolerance(1e-14), resampleOutputs)
)

// resampleOutputs pairs dsp.Resample with a vector's output.
func resampleOutputs(v resampleVector) (outputs []Output, err error) {
	y, err := dsp.Resample(v.Params.X, v.Params.Num)
	if err != nil {
		return nil, err
	}
	outputs = []Output{{Name: "y", Got: y, Want: v.Output.Y}}
	return
}
