package samutil

import (
	"image"
	"image/color"
	"math"
	"testing"
)

func refNormalizeImageNetCHW(src image.Image, targetW, targetH int, mean, std [3]float32) []float32 {
	bounds := src.Bounds()
	w, h := bounds.Dx(), bounds.Dy()
	if w > targetW {
		w = targetW
	}
	if h > targetH {
		h = targetH
	}
	data := make([]float32, 3*targetW*targetH)
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			r, g, b, _ := src.At(bounds.Min.X+x, bounds.Min.Y+y).RGBA()
			rf := float32(r) / 65535.0
			gf := float32(g) / 65535.0
			bf := float32(b) / 65535.0
			rf = (rf - mean[0]) / std[0]
			gf = (gf - mean[1]) / std[1]
			bf = (bf - mean[2]) / std[2]
			idx := y*targetW + x
			data[idx] = rf
			data[targetW*targetH+idx] = gf
			data[2*targetW*targetH+idx] = bf
		}
	}
	return data
}

func refUpscaleMaskLogitsNearest(logits []float32, logitsDim, validW, validH, dstW, dstH int, threshold float32) []uint8 {
	output := make([]uint8, dstW*dstH)
	if validW == 0 || validH == 0 || dstW == 0 || dstH == 0 {
		return output
	}
	xRatio := float32(validW) / float32(dstW)
	yRatio := float32(validH) / float32(dstH)
	for y := 0; y < dstH; y++ {
		srcY := int(float32(y) * yRatio)
		if srcY >= validH {
			srcY = validH - 1
		}
		for x := 0; x < dstW; x++ {
			srcX := int(float32(x) * xRatio)
			if srcX >= validW {
				srcX = validW - 1
			}
			val := logits[srcY*logitsDim+srcX]
			if val > threshold {
				output[y*dstW+x] = 255
			}
		}
	}
	return output
}

func TestNormalizeImageNetCHWMatchesSam2Reference(t *testing.T) {
	mean := [3]float32{0.485, 0.456, 0.406}
	std := [3]float32{0.229, 0.224, 0.225}

	makeImage := func() (image.Image, image.Image) {
		rgba := image.NewRGBA(image.Rect(0, 0, 7, 5))
		nrgba := image.NewNRGBA(image.Rect(0, 0, 7, 5))
		for y := 0; y < 5; y++ {
			for x := 0; x < 7; x++ {
				c := color.RGBA{uint8(x * 31), uint8(y * 47), uint8((x + y) * 19), uint8(255 - x*7)}
				rgba.SetRGBA(x, y, c)
				nrgba.SetNRGBA(x, y, color.NRGBA(c))
			}
		}
		return rgba, nrgba
	}
	rgba, nrgba := makeImage()
	gray := image.NewGray(image.Rect(0, 0, 7, 5))
	for y := 0; y < 5; y++ {
		for x := 0; x < 7; x++ {
			gray.SetGray(x, y, color.Gray{Y: uint8(x*17 + y*29)})
		}
	}
	sub := image.NewRGBA(image.Rect(3, 2, 7, 5))
	for y := 2; y < 5; y++ {
		for x := 3; x < 7; x++ {
			sub.SetRGBA(x, y, color.RGBA{uint8(x * 13), uint8(y * 41), uint8(x * y), 255})
		}
	}

	for name, src := range map[string]image.Image{"rgba": rgba, "nrgba": nrgba, "gray": gray, "sub": sub} {
		for _, dims := range [][2]int{{7, 5}, {16, 16}, {32, 24}, {4, 4}} {
			got := NormalizeImageNetCHW(src, dims[0], dims[1], mean, std)
			want := refNormalizeImageNetCHW(src, dims[0], dims[1], mean, std)
			if len(got) != len(want) {
				t.Fatalf("%s dims=%v len=%d want=%d", name, dims, len(got), len(want))
			}
			for i := range want {
				if math.Float32bits(got[i]) != math.Float32bits(want[i]) {
					t.Fatalf("%s dims=%v index=%d got=%v want=%v", name, dims, i, got[i], want[i])
				}
			}
		}
	}
	if got := NormalizeImageNetCHW(rgba, 0, 5, mean, std); got != nil {
		t.Fatalf("invalid targetW returned %v", got)
	}
}

func TestUpscaleMaskLogitsNearestMatchesSam2Reference(t *testing.T) {
	const (
		logitsDim = 16
		validW    = 11
		validH    = 9
	)
	logits := make([]float32, logitsDim*logitsDim)
	state := uint32(0x12345678)
	for i := range logits {
		state = state*1664525 + 1013904223
		// Include exact threshold hits and negative/positive values.
		switch i % 7 {
		case 0:
			logits[i] = -1
		case 1:
			logits[i] = 0
		case 2:
			logits[i] = 1
		default:
			logits[i] = float32(int(state>>16)%1000-500) / 1000.0
		}
	}
	for _, dims := range [][2]int{{11, 9}, {32, 32}, {7, 5}, {13, 21}} {
		for _, threshold := range []float32{0, 0.25, -0.5} {
			got := UpscaleMaskLogitsNearest(logits, logitsDim, validW, validH, dims[0], dims[1], threshold)
			want := refUpscaleMaskLogitsNearest(logits, logitsDim, validW, validH, dims[0], dims[1], threshold)
			if len(got) != len(want) {
				t.Fatalf("dims=%v len=%d want=%d", dims, len(got), len(want))
			}
			for i := range want {
				if got[i] != want[i] {
					t.Fatalf("dims=%v threshold=%v index=%d got=%d want=%d", dims, threshold, i, got[i], want[i])
				}
			}
		}
	}
	// Strict '>' threshold: equality maps to zero.
	eqLogits := make([]float32, 4*4)
	for i := range eqLogits {
		eqLogits[i] = 0.25
	}
	for i, v := range UpscaleMaskLogitsNearest(eqLogits, 4, 4, 4, 8, 8, 0.25) {
		if v != 0 {
			t.Fatalf("strict threshold index=%d value=%d want 0", i, v)
		}
	}
	// Degenerate/invalid inputs return zero-filled masks instead of panicking.
	for _, tc := range []struct {
		validW, validH, dstW, dstH, logitsDim int
	}{
		{0, 4, 4, 4, 4},
		{4, 0, 4, 4, 4},
		{4, 4, 0, 4, 4},
		{4, 4, 4, 0, 4},
		{5, 4, 4, 4, 4},
		{4, 4, 4, 4, 0},
	} {
		got := UpscaleMaskLogitsNearest(make([]float32, 16), tc.logitsDim, tc.validW, tc.validH, tc.dstW, tc.dstH, 0)
		if len(got) != max0(tc.dstW*tc.dstH) {
			t.Fatalf("degenerate %+v len=%d", tc, len(got))
		}
		for i, v := range got {
			if v != 0 {
				t.Fatalf("degenerate %+v index=%d value=%d", tc, i, v)
			}
		}
	}
}
