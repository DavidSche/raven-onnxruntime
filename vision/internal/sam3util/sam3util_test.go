package sam3util

import (
	"image"
	"image/color"
	"math"
	"testing"
)

func referencePreprocessImage(src image.Image, targetW, targetH int) []float32 {
	bounds := src.Bounds()
	w, h := bounds.Dx(), bounds.Dy()
	data := make([]float32, 3*targetW*targetH)

	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			r, g, b, _ := src.At(bounds.Min.X+x, bounds.Min.Y+y).RGBA()
			rf := float32(r>>8)/127.5 - 1.0
			gf := float32(g>>8)/127.5 - 1.0
			bf := float32(b>>8)/127.5 - 1.0

			idx := y*targetW + x
			data[idx] = rf
			data[targetW*targetH+idx] = gf
			data[2*targetW*targetH+idx] = bf
		}
	}
	return data
}

func referenceFastExp(x float32) float32 {
	x = 1.0 + x/1024.0
	x *= x
	x *= x
	x *= x
	x *= x
	x *= x
	x *= x
	x *= x
	x *= x
	x *= x
	x *= x
	return x
}

func referenceSigmoid(x float32) float32 {
	if x >= 0 {
		return 1.0 / (1.0 + referenceFastExp(-x))
	}
	t := referenceFastExp(x)
	return t / (1.0 + t)
}

func referenceUpscaleMaskLogits(logits []float32, logitsH, logitsW, dstW, dstH int, maskThreshold float32) []uint8 {
	output := make([]uint8, dstW*dstH)
	if logitsH < 2 || logitsW < 2 || dstW == 0 || dstH == 0 {
		return output
	}
	xRatio := float32(logitsW) / float32(dstW)
	yRatio := float32(logitsH) / float32(dstH)

	for y := 0; y < dstH; y++ {
		srcYf := float32(y) * yRatio
		srcY0 := int(srcYf)
		if srcY0 >= logitsH-1 {
			srcY0 = logitsH - 2
		}
		srcY1 := srcY0 + 1
		fy := srcYf - float32(srcY0)

		for x := 0; x < dstW; x++ {
			srcXf := float32(x) * xRatio
			srcX0 := int(srcXf)
			if srcX0 >= logitsW-1 {
				srcX0 = logitsW - 2
			}
			srcX1 := srcX0 + 1
			fx := srcXf - float32(srcX0)

			v00 := logits[srcY0*logitsW+srcX0]
			v01 := logits[srcY0*logitsW+srcX1]
			v10 := logits[srcY1*logitsW+srcX0]
			v11 := logits[srcY1*logitsW+srcX1]

			val := v00*(1-fx)*(1-fy) + v01*fx*(1-fy) + v10*(1-fx)*fy + v11*fx*fy

			if val > maskThreshold {
				output[y*dstW+x] = 255
			} else {
				output[y*dstW+x] = 0
			}
		}
	}
	return output
}

func TestPreprocessImageParity(t *testing.T) {
	img := image.NewRGBA(image.Rect(0, 0, 5, 3))
	for y := 0; y < 3; y++ {
		for x := 0; x < 5; x++ {
			img.SetRGBA(x, y, color.RGBA{R: uint8(20 + x*40), G: uint8(10 + y*70), B: uint8(200 - x*30), A: 255})
		}
	}
	sub := img.SubImage(image.Rect(1, 1, 4, 3))
	for _, src := range []image.Image{img, sub, image.NewGray(image.Rect(0, 0, 3, 2))} {
		got := PreprocessImage(src, 8, 6)
		want := referencePreprocessImage(src, 8, 6)
		if len(got) != len(want) {
			t.Fatalf("len got=%d want=%d", len(got), len(want))
		}
		for i := range got {
			if math.Float32bits(got[i]) != math.Float32bits(want[i]) {
				t.Fatalf("value[%d] got=%v want=%v", i, got[i], want[i])
			}
		}
	}
}

func TestSigmoidParity(t *testing.T) {
	inputs := []float32{-100, -50, -10, -2, -1, -0.25, 0, 0.25, 1, 2, 10, 50, 100}
	for x := float32(-12); x <= 12; x += 0.125 {
		inputs = append(inputs, x)
	}
	for _, in := range inputs {
		got := Sigmoid(in)
		want := referenceSigmoid(in)
		if math.Float32bits(got) != math.Float32bits(want) {
			t.Fatalf("Sigmoid(%v) got=%v bits=%#x want=%v bits=%#x", in, got, math.Float32bits(got), want, math.Float32bits(want))
		}
	}
}

func TestUpscaleMaskLogitsParity(t *testing.T) {
	logits := []float32{
		-1, 0.5, 2, 0.1,
		1, -0.5, 0.25, 3,
		0, 1.5, -2, 0.75,
	}
	cases := []struct {
		name             string
		logitsH, logitsW int
		dstW, dstH       int
		threshold        float32
	}{
		{"upscale", 3, 4, 12, 9, 0},
		{"downscale", 3, 4, 2, 2, 0},
		{"high_threshold", 3, 4, 10, 7, 2.5},
		{"exact_boundary", 3, 4, 4, 3, 0.25},
		{"degenerate_height", 1, 4, 5, 5, 0},
		{"degenerate_width", 3, 1, 5, 5, 0},
		{"empty_destination", 3, 4, 0, 5, 0},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got := UpscaleMaskLogits(logits, tc.logitsH, tc.logitsW, tc.dstW, tc.dstH, tc.threshold)
			want := referenceUpscaleMaskLogits(logits, tc.logitsH, tc.logitsW, tc.dstW, tc.dstH, tc.threshold)
			if len(got) != len(want) {
				t.Fatalf("len got=%d want=%d", len(got), len(want))
			}
			for i := range got {
				if got[i] != want[i] {
					t.Fatalf("mask[%d] got=%d want=%d", i, got[i], want[i])
				}
			}
		})
	}
}
