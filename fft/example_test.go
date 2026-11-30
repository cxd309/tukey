package fft_test

import (
	"fmt"
	"log"
	"math/cmplx"

	"github.com/cxd309/tukey/fft"
	"github.com/cxd309/tukey/waveform"
)

func ExampleForwardReal() {
	// one second of a 50 Hz sine, sampled at 1 kHz
	const fs, n = 1000.0, 1000
	t, err := waveform.Timebase(n, fs)
	if err != nil {
		log.Fatal(err)
	}
	x, err := waveform.Tone(t, 50, waveform.Phase(-90))
	if err != nil {
		log.Fatal(err)
	}

	spectrum, err := fft.ForwardReal(x)
	if err != nil {
		log.Fatal(err)
	}
	freqs, err := fft.RealFreq(n, 1/fs) // d = 1/fs gives Hz
	if err != nil {
		log.Fatal(err)
	}

	peak := 0
	for k := range spectrum {
		if cmplx.Abs(spectrum[k]) > cmplx.Abs(spectrum[peak]) {
			peak = k
		}
	}
	fmt.Printf("peak at %.0f Hz\n", freqs[peak])
	// Output:
	// peak at 50 Hz
}

func ExampleShift() {
	// Forward's bins run from 0 up, then the negative frequencies,
	// and Shift puts them in ascending order, with 0 in the centre
	freqs, err := fft.Freq(8, 1.0/8)
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(freqs)
	fmt.Println(fft.Shift(freqs))
	// Output:
	// [0 1 2 3 -4 -3 -2 -1]
	// [-4 -3 -2 -1 0 1 2 3]
}
