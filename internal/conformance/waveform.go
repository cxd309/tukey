package conformance

import (
	"fmt"
	"strings"

	"github.com/cxd309/tukey/internal/reference"
	"github.com/cxd309/tukey/waveform"
)

type chirpVector struct {
	reference.Meta
	Params struct {
		T          []float64 `json:"t"`
		F0         float64   `json:"f0"`
		T1         float64   `json:"t1"`
		F1         float64   `json:"f1"`
		Method     string    `json:"method"`
		Phi        float64   `json:"phi"`
		VertexZero bool      `json:"vertex_zero"`
	} `json:"params"`
	Output struct {
		X []float64 `json:"x"`
	} `json:"output"`
}

// Chirp, measured on both architectures.
// The SciPy vectors are the exact chirp, computed with mpmath at 50 digits and rounded once, rather than scipy.signal's output.
// tukey is within 1 ULP of them on every vector, where scipy.signal is up to 1.8e-10 away on the audio grid,
// as it takes the cosine of the phase in radians, which loses digits as the phase grows.
//
// MATLAB's chirp does the same, and its vectors skip the sweeps it doesn't have:
// hyperbolic, the quadratic with its vertex at t1, and the logarithmic at f0 = f1.
// Over the unit grid it's worst at 8.0e-14, on linear_unit_down.
// Where the phase runs to many cycles, on the beyond and audio grids, it's worst at 1.3e-10, on linear_audio,
// so those vectors have a looser suite of their own.
// Tolerance: about 10 times the worst.
var (
	chirpSciPySuite  = newSuite("Chirp", reference.SourceSciPy, "waveform/chirp", tolerance(2e-15), chirpOutputs)
	chirpMATLABSuite = newSuiteOf("Chirp", reference.SourceMATLAB, "waveform/chirp", tolerance(1e-12), chirpOutputs,
		func(file string) bool { return !isLongChirp(file) })
	chirpLongMATLABSuite = newSuiteOf("Chirp (long)", reference.SourceMATLAB, "waveform/chirp", tolerance(2e-9),
		chirpOutputs, isLongChirp)
)

// isLongChirp reports whether a vector's phase runs to many cycles:
// the beyond grid, out to 3·t1, and the audio grid, ten seconds from 20 Hz to 20 kHz.
func isLongChirp(file string) (ok bool) {
	ok = strings.Contains(file, "_beyond") || strings.Contains(file, "_audio")
	return
}

// chirpMethods is each SciPy method's Option.
var chirpMethods = map[string]func() waveform.Option{
	"linear":      waveform.Linear,
	"quadratic":   waveform.Quadratic,
	"logarithmic": waveform.Logarithmic,
	"hyperbolic":  waveform.Hyperbolic,
}

// chirpOutputs pairs Chirp's output with a vector's.
func chirpOutputs(v chirpVector) (outputs []Output, err error) {
	method, ok := chirpMethods[v.Params.Method]
	if !ok {
		return nil, fmt.Errorf("unknown chirp method %q", v.Params.Method)
	}
	opts := []waveform.Option{method(), waveform.Phase(v.Params.Phi)}
	if !v.Params.VertexZero {
		opts = append(opts, waveform.VertexAtT1())
	}
	x, err := waveform.Chirp(v.Params.T, v.Params.F0, v.Params.T1, v.Params.F1, opts...)
	if err != nil {
		return nil, err
	}
	// Scale 1, as a chirp swings between -1 and 1, and its zero crossings would otherwise have to match exactly
	outputs = []Output{{Name: "x", Got: x, Want: v.Output.X, Scale: 1}}
	return
}

type sweepPolyVector struct {
	reference.Meta
	Params struct {
		T    []float64 `json:"t"`
		Poly []float64 `json:"poly"`
		Phi  float64   `json:"phi"`
	} `json:"params"`
	Output struct {
		X []float64 `json:"x"`
	} `json:"output"`
}

// SweepPoly, measured on both architectures.
// The SciPy vectors are the exact sweep, computed with mpmath at 50 digits and rounded once, rather than scipy.signal's output,
// tukey is within 1 ULP of them on every vector, worst on audio,
// where scipy.signal is up to 1.2e-10 away, for the same reason as Chirp.
// Tolerance: about 10 times the worst.
// MATLAB has none.
var sweepPolySciPySuite = newSuite("SweepPoly", reference.SourceSciPy, "waveform/sweep_poly", tolerance(2e-15), sweepPolyOutputs)

// sweepPolyOutputs pairs SweepPoly's output with a vector's.
func sweepPolyOutputs(v sweepPolyVector) (outputs []Output, err error) {
	x, err := waveform.SweepPoly(v.Params.T, v.Params.Poly, waveform.Phase(v.Params.Phi))
	if err != nil {
		return nil, err
	}
	// Scale 1, same as Chirp
	outputs = []Output{{Name: "x", Got: x, Want: v.Output.X, Scale: 1}}
	return
}

type squareVector struct {
	reference.Meta
	Params struct {
		T    []float64 `json:"t"`
		Duty float64   `json:"duty"`
	} `json:"params"`
	Output struct {
		X []float64 `json:"x"`
	} `json:"output"`
}

// Square, measured on both architectures.
// The SciPy vectors are scipy.signal's own output, which reduces t by the float64 2π, same as tukey,
// so every sample matches exactly.
//
// MATLAB's mod puts a t within round-off of 2π·k at the start of a cycle,
// so it's +1 where SciPy and tukey are -1 at the 2 samples on the steps grid
// one ULP beyond -4π and -2π, at every duty but 0 and 1.
// Those vectors are left out of its suite, and it matches exactly on the rest.
var (
	squareSciPySuite  = newSuite("Square", reference.SourceSciPy, "waveform/square", reference.Tolerance{}, squareOutputs)
	squareMATLABSuite = newSuiteOf("Square", reference.SourceMATLAB, "waveform/square", reference.Tolerance{}, squareOutputs,
		func(file string) bool { return !strings.HasPrefix(file, "steps_") })
)

// squareOutputs pairs Square's output with a vector's.
func squareOutputs(v squareVector) (outputs []Output, err error) {
	x, err := waveform.Square(v.Params.T, waveform.Duty(v.Params.Duty))
	if err != nil {
		return nil, err
	}
	outputs = []Output{{Name: "x", Got: x, Want: v.Output.X, Scale: 1}}
	return
}

type sawtoothVector struct {
	reference.Meta
	Params struct {
		T    []float64 `json:"t"`
		Duty float64   `json:"duty"`
	} `json:"params"`
	Output struct {
		X []float64 `json:"x"`
	} `json:"output"`
}

// Sawtooth, measured on both architectures.
// The SciPy vectors are exact, from mpmath, reducing t by the float64 2π, same as tukey,
// and tukey is within an ULP of them.
//
// MATLAB's rem puts a t within round-off of 2π·k at the start of a cycle,
// so at duty 0 and 1, where the wave jumps by 2 at the start of a cycle,
// it's on the other side of the jump at the 2 samples on the steps grid one ULP beyond -4π and -2π.
// Those vectors are left out of its suite.
// On the rest MATLAB is 9.0e-15 from tukey, from scaling t to a fraction of a cycle before its ramps.
var (
	sawtoothSciPySuite  = newSuite("Sawtooth", reference.SourceSciPy, "waveform/sawtooth", tolerance(2e-15), sawtoothOutputs)
	sawtoothMATLABSuite = newSuiteOf("Sawtooth", reference.SourceMATLAB, "waveform/sawtooth", tolerance(1e-13), sawtoothOutputs,
		func(file string) bool { return file != "steps_duty0.json" && file != "steps_duty1.json" })
)

// sawtoothOutputs pairs Sawtooth's output with a vector's.
func sawtoothOutputs(v sawtoothVector) (outputs []Output, err error) {
	x, err := waveform.Sawtooth(v.Params.T, waveform.Duty(v.Params.Duty))
	if err != nil {
		return nil, err
	}
	outputs = []Output{{Name: "x", Got: x, Want: v.Output.X, Scale: 1}}
	return
}

type gaussPulseVector struct {
	reference.Meta
	Params struct {
		T   []float64 `json:"t"`
		Fc  float64   `json:"fc"`
		Bw  float64   `json:"bw"`
		Bwr float64   `json:"bwr"`
	} `json:"params"`
	Output struct {
		InPhase    []float64 `json:"in_phase"`
		Quadrature []float64 `json:"quadrature"`
		Envelope   []float64 `json:"envelope"`
	} `json:"output"`
}

type gaussPulseCutoffVector struct {
	reference.Meta
	Params struct {
		Fc  float64 `json:"fc"`
		Bw  float64 `json:"bw"`
		Bwr float64 `json:"bwr"`
		Tpr float64 `json:"tpr"`
	} `json:"params"`
	Output struct {
		Tc []float64 `json:"tc"`
	} `json:"output"`
}

// GaussPulse and GaussPulseCutoff, measured on both architectures.
// The SciPy vectors are exact, from mpmath.
// tukey's pulse is within an ULP of 1 of them, at a zero of the carrier, where its phase is rounded to a float64,
// and its cutoff matches exactly.
//
// MATLAB is 1.1e-15 from tukey's pulse, on the narrow grid's quadrature part,
// as it rounds its envelope's variance and its carrier's 2·fc·t before cospi and sinpi,
// and 2.5e-16 relative from its cutoff.
var (
	gaussPulseSciPySuite = newSuite("GaussPulse", reference.SourceSciPy, "waveform/gausspulse",
		tolerance(2e-15), gaussPulseOutputs)
	gaussPulseCutoffSciPySuite = newSuite("GaussPulseCutoff", reference.SourceSciPy, "waveform/gausspulse_cutoff",
		tolerance(2e-15), gaussPulseCutoffOutputs)
	gaussPulseMATLABSuite = newSuite("GaussPulse", reference.SourceMATLAB, "waveform/gausspulse",
		tolerance(1e-14), gaussPulseOutputs)
	gaussPulseCutoffMATLABSuite = newSuite("GaussPulseCutoff", reference.SourceMATLAB, "waveform/gausspulse_cutoff",
		tolerance(2e-15), gaussPulseCutoffOutputs)
)

// gaussPulseOutputs pairs GaussPulse's output with a vector's.
func gaussPulseOutputs(v gaussPulseVector) (outputs []Output, err error) {
	pulse, err := waveform.GaussPulse(v.Params.T, v.Params.Fc,
		waveform.Bandwidth(v.Params.Bw), waveform.BandwidthLevel(v.Params.Bwr))
	if err != nil {
		return nil, err
	}
	// Scale 1, the pulse's peak, so samples near a zero of the carrier or out in the tails are measured against it
	outputs = []Output{
		{Name: "in_phase", Got: pulse.InPhase, Want: v.Output.InPhase, Scale: 1},
		{Name: "quadrature", Got: pulse.Quadrature, Want: v.Output.Quadrature, Scale: 1},
		{Name: "envelope", Got: pulse.Envelope, Want: v.Output.Envelope, Scale: 1},
	}
	return
}

// gaussPulseCutoffOutputs pairs GaussPulseCutoff's output with a vector's.
func gaussPulseCutoffOutputs(v gaussPulseCutoffVector) (outputs []Output, err error) {
	tc, err := waveform.GaussPulseCutoff(v.Params.Fc, waveform.Bandwidth(v.Params.Bw),
		waveform.BandwidthLevel(v.Params.Bwr), waveform.CutoffLevel(v.Params.Tpr))
	if err != nil {
		return nil, err
	}
	outputs = []Output{{Name: "tc", Got: []float64{tc}, Want: v.Output.Tc}}
	return
}

type toneVector struct {
	reference.Meta
	Params struct {
		T   []float64 `json:"t"`
		F   float64   `json:"f"`
		Phi float64   `json:"phi"`
	} `json:"params"`
	Output struct {
		X []float64 `json:"x"`
	} `json:"output"`
}

// Tone, measured on both architectures.
// The SciPy vectors are the exact tone, computed with mpmath at 50 digits and rounded once,
// as scipy.signal has no tone, and checked there against the exact constant chirp.
// tukey is within an ULP of them on every vector, worst on audio,
// where numpy's cos(2*pi*f*t + phi) is up to 4.6e-7 away on the long grid,
// as it rounds 2·pi·f·t, which loses digits as f·t grows.
// Tolerance: about 10 times the worst.
// MATLAB has none.
var toneSciPySuite = newSuite("Tone", reference.SourceSciPy, "waveform/tone", tolerance(2e-15), toneOutputs)

// toneOutputs pairs Tone's output with a vector's.
func toneOutputs(v toneVector) (outputs []Output, err error) {
	x, err := waveform.Tone(v.Params.T, v.Params.F, waveform.Phase(v.Params.Phi))
	if err != nil {
		return nil, err
	}
	// Scale 1, same as Chirp
	outputs = []Output{{Name: "x", Got: x, Want: v.Output.X, Scale: 1}}
	return
}

type sincVector struct {
	reference.Meta
	Params struct {
		X []float64 `json:"x"`
	} `json:"params"`
	Output struct {
		Y []float64 `json:"y"`
	} `json:"output"`
}

// Sinc, measured on both architectures.
// The SciPy vectors are the exact sinc, computed with mpmath at 50 digits and rounded once, rather than numpy's output,
// and tukey is measured against each value, as sinc decays as 1/x and is exactly 0 at the integers.
// tukey is within an ULP of them on every vector, worst on tiny, and exact at the integers,
// where numpy.sinc is 3.5e-10 away, relative, on the large grid, and up to 7.1e-17 at the integers,
// as it rounds π·x before the sine.
//
// MATLAB's sinc gives the same 7.1e-17 at the integers, where tukey's 0 is exact,
// so its vectors are measured against sinc's peak of 1, where it's 1.7e-16 from tukey, on unit.
// Tolerance: about 10 times the worst.
var (
	sincSciPySuite  = newSuite("Sinc", reference.SourceSciPy, "waveform/sinc", tolerance(2e-15), sincOutputs)
	sincMATLABSuite = newSuite("Sinc", reference.SourceMATLAB, "waveform/sinc", tolerance(2e-15), sincPeakOutputs)
)

// sincOutputs pairs Sinc's output with a vector's, measured against each value.
func sincOutputs(v sincVector) (outputs []Output, err error) {
	y := waveform.Sinc(v.Params.X)
	outputs = []Output{{Name: "y", Got: y, Want: v.Output.Y}}
	return
}

// sincPeakOutputs pairs Sinc's output with a vector's, measured against sinc's peak of 1.
func sincPeakOutputs(v sincVector) (outputs []Output, err error) {
	y := waveform.Sinc(v.Params.X)
	outputs = []Output{{Name: "y", Got: y, Want: v.Output.Y, Scale: 1}}
	return
}

type diricVector struct {
	reference.Meta
	Params struct {
		X []float64 `json:"x"`
		N int       `json:"n"`
	} `json:"params"`
	Output struct {
		Y []float64 `json:"y"`
	} `json:"output"`
}

// Diric, measured on both architectures.
// The SciPy vectors are the exact Dirichlet function, computed with mpmath at 50 digits and rounded once,
// rather than scipy.special.diric's output.
// tukey is within 2 ULP of them on every vector, worst on large_x,
// where scipy.special.diric is up to 2.4e-9 away near the peaks and 1.2e-7 on large_x, as it rounds n·x/2 before the sine,
// and returns exactly ±1 where |sin(x/2)| < 1e-7.
//
// MATLAB's diric matches SciPy's to rounding on these vectors, so on the peaks, large_x and huge grids
// it's up to 1.2e-7 away, on large_x, and those vectors have a looser suite of their own.
// On the rest it's worst at 3.8e-14, on unit_n3, as SciPy's.
// Tolerance: about 10 times the worst.
var (
	diricSciPySuite  = newSuite("Diric", reference.SourceSciPy, "waveform/diric", tolerance(5e-15), diricOutputs)
	diricMATLABSuite = newSuiteOf("Diric", reference.SourceMATLAB, "waveform/diric", tolerance(4e-13), diricOutputs,
		func(file string) bool { return !isRoundedDiric(file) })
	diricRoundedMATLABSuite = newSuiteOf("Diric (rounded)", reference.SourceMATLAB, "waveform/diric", tolerance(2e-6),
		diricOutputs, isRoundedDiric)
)

// isRoundedDiric reports whether a vector is one where rounding n·x/2 costs MATLAB many digits:
// around the peaks, where the numerator and denominator are both small, and far from 0.
func isRoundedDiric(file string) (ok bool) {
	ok = strings.HasPrefix(file, "peaks_") || strings.HasPrefix(file, "large_x_") || strings.HasPrefix(file, "huge_")
	return
}

// diricOutputs pairs Diric's output with a vector's.
func diricOutputs(v diricVector) (outputs []Output, err error) {
	y, err := waveform.Diric(v.Params.X, v.Params.N)
	if err != nil {
		return nil, err
	}
	// Scale 1, the peak, as the function swings between -1 and 1
	outputs = []Output{{Name: "y", Got: y, Want: v.Output.Y, Scale: 1}}
	return
}

type unitImpulseVector struct {
	reference.Meta
	Params struct {
		N     int `json:"n"`
		Index int `json:"index"`
	} `json:"params"`
	Output struct {
		X []float64 `json:"x"`
	} `json:"output"`
}

// UnitImpulse, measured on both architectures.
// The SciPy vectors are scipy.signal.unit_impulse's own output, which is exact, and tukey matches it exactly.
// MATLAB has none.
var unitImpulseSciPySuite = newSuite("UnitImpulse", reference.SourceSciPy, "waveform/unit_impulse",
	reference.Tolerance{}, unitImpulseOutputs)

// unitImpulseOutputs pairs UnitImpulse's output with a vector's.
func unitImpulseOutputs(v unitImpulseVector) (outputs []Output, err error) {
	x, err := waveform.UnitImpulse(v.Params.N, v.Params.Index)
	if err != nil {
		return nil, err
	}
	outputs = []Output{{Name: "x", Got: x, Want: v.Output.X}}
	return
}

type rectPulsVector struct {
	reference.Meta
	Params struct {
		T     []float64 `json:"t"`
		Width float64   `json:"width"`
	} `json:"params"`
	Output struct {
		X []float64 `json:"x"`
	} `json:"output"`
}

// RectPuls, measured on both architectures.
// The SciPy vectors are exact, as SciPy has none, and tukey matches them exactly.
//
// MATLAB's edges sit an ULP to the left of the exact ones,
// so it's 1 at the float64 just below -w/2 and 0 at the one just below w/2, on every edges grid.
// Those vectors are left out of its suite, and it matches exactly on the rest.
var (
	rectPulsSciPySuite  = newSuite("RectPuls", reference.SourceSciPy, "waveform/rectpuls", reference.Tolerance{}, rectPulsOutputs)
	rectPulsMATLABSuite = newSuiteOf("RectPuls", reference.SourceMATLAB, "waveform/rectpuls", reference.Tolerance{},
		rectPulsOutputs, func(file string) bool { return !strings.HasPrefix(file, "edges_") })
)

// rectPulsOutputs pairs RectPuls's output with a vector's.
func rectPulsOutputs(v rectPulsVector) (outputs []Output, err error) {
	x, err := waveform.RectPuls(v.Params.T, waveform.Width(v.Params.Width))
	if err != nil {
		return nil, err
	}
	outputs = []Output{{Name: "x", Got: x, Want: v.Output.X, Scale: 1}}
	return
}

type triPulsVector struct {
	reference.Meta
	Params struct {
		T     []float64 `json:"t"`
		Width float64   `json:"width"`
		Skew  float64   `json:"skew"`
	} `json:"params"`
	Output struct {
		X []float64 `json:"x"`
	} `json:"output"`
}

// TriPuls, measured on both architectures.
// The SciPy vectors are exact, computed in rational arithmetic and rounded once, as SciPy has none,
// and tukey matches them exactly, its double-double sides rounding once too.
//
// MATLAB's tripuls is closed at both ends, as tukey's, and within 1.3e-16 of it, on corners_w0.3_s-1.
// Tolerance: about 10 times the worst.
var (
	triPulsSciPySuite  = newSuite("TriPuls", reference.SourceSciPy, "waveform/tripuls", tolerance(2e-15), triPulsOutputs)
	triPulsMATLABSuite = newSuite("TriPuls", reference.SourceMATLAB, "waveform/tripuls", tolerance(2e-15), triPulsOutputs)
)

// triPulsOutputs pairs TriPuls's output with a vector's.
func triPulsOutputs(v triPulsVector) (outputs []Output, err error) {
	x, err := waveform.TriPuls(v.Params.T, waveform.Width(v.Params.Width), waveform.Skew(v.Params.Skew))
	if err != nil {
		return nil, err
	}
	// Scale 1, the pulse's peak, so samples near its feet are measured against it
	outputs = []Output{{Name: "x", Got: x, Want: v.Output.X, Scale: 1}}
	return
}

type gMonoPulsVector struct {
	reference.Meta
	Params struct {
		T  []float64 `json:"t"`
		Fc float64   `json:"fc"`
	} `json:"params"`
	Output struct {
		X []float64 `json:"x"`
	} `json:"output"`
}

// GMonoPuls, measured on both architectures.
// The SciPy vectors are exact, computed with mpmath at 50 digits and rounded once, as SciPy has none.
//
// MATLAB's gmonopuls is 3.3e-16 from tukey, on low_fc1.
// Tolerance: about 10 times the worst.
var (
	gMonoPulsSciPySuite  = newSuite("GMonoPuls", reference.SourceSciPy, "waveform/gmonopuls", tolerance(2e-15), gMonoPulsOutputs)
	gMonoPulsMATLABSuite = newSuite("GMonoPuls", reference.SourceMATLAB, "waveform/gmonopuls", tolerance(4e-15), gMonoPulsOutputs)
)

// gMonoPulsOutputs pairs GMonoPuls's output with a vector's.
func gMonoPulsOutputs(v gMonoPulsVector) (outputs []Output, err error) {
	x, err := waveform.GMonoPuls(v.Params.T, v.Params.Fc)
	if err != nil {
		return nil, err
	}
	// Scale 1, the pulse's peak, so samples out in the tails are measured against it
	outputs = []Output{{Name: "x", Got: x, Want: v.Output.X, Scale: 1}}
	return
}
