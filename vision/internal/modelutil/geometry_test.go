package modelutil

import (
	"image"
	"image/color"
	"math"
	"testing"
)

func referenceSigmoid(x float32) float32 {
	return 1.0 / (1.0 + float32(math.Exp(float64(-x))))
}

func referenceBoxCxcywhToXyxy(cx, cy, w, h float32, origW, origH int) image.Rectangle {
	x1 := cx - w/2
	y1 := cy - h/2
	x2 := cx + w/2
	y2 := cy + h/2

	origX1 := max(0, int(x1*float32(origW)))
	origY1 := max(0, int(y1*float32(origH)))
	origX2 := min(origW, int(x2*float32(origW)))
	origY2 := min(origH, int(y2*float32(origH)))

	return image.Rect(origX1, origY1, origX2, origY2)
}

func referenceBoxXyxyToOrigScale(x1, y1, x2, y2 float32, inputSize, origW, origH int) image.Rectangle {
	scaleX := float32(origW) / float32(inputSize)
	scaleY := float32(origH) / float32(inputSize)

	origX1 := max(0, int(x1*scaleX))
	origY1 := max(0, int(y1*scaleY))
	origX2 := min(origW, int(x2*scaleX))
	origY2 := min(origH, int(y2*scaleY))

	return image.Rect(origX1, origY1, origX2, origY2)
}

func referenceLetterboxPointToOrig(x, y float32, p LetterboxImageParams) image.Point {
	ox := min(max(0, int((x-float32(p.PadX))/p.Scale)), p.OrigW)
	oy := min(max(0, int((y-float32(p.PadY))/p.Scale)), p.OrigH)
	return image.Point{X: ox, Y: oy}
}

func referenceLetterboxBoxToOrig(x1, y1, x2, y2 float32, p LetterboxImageParams) image.Rectangle {
	origX1 := max(0, int((x1-float32(p.PadX))/p.Scale))
	origY1 := max(0, int((y1-float32(p.PadY))/p.Scale))
	origX2 := min(p.OrigW, int((x2-float32(p.PadX))/p.Scale))
	origY2 := min(p.OrigH, int((y2-float32(p.PadY))/p.Scale))
	return image.Rect(origX1, origY1, origX2, origY2)
}

func referenceResizeMask(maskData []float32, maskH, maskW int, origBox image.Rectangle, origW, origH int, maskThreshold float32, applySigmoid bool) *image.Gray {
	finalMask := image.NewGray(image.Rect(0, 0, origW, origH))

	scaleX := float32(maskW) / float32(origW)
	scaleY := float32(maskH) / float32(origH)

	for y := origBox.Min.Y; y < origBox.Max.Y; y++ {
		for x := origBox.Min.X; x < origBox.Max.X; x++ {
			mx := int(float32(x) * scaleX)
			my := int(float32(y) * scaleY)

			if mx >= 0 && mx < maskW && my >= 0 && my < maskH {
				val := maskData[my*maskW+mx]
				if applySigmoid {
					val = referenceSigmoid(val)
				}
				if val > maskThreshold {
					finalMask.SetGray(x, y, color.Gray{Y: 255})
				}
			}
		}
	}

	return finalMask
}

func TestSigmoidParity(t *testing.T) {
	inputs := []float32{-100, -20, -10, -3.5, -1, 0, 0.25, 0.5, 1, 3.5, 10, 20, 100}
	for x := float32(-12); x <= 12; x += 0.25 {
		inputs = append(inputs, x)
	}
	for _, in := range inputs {
		got := Sigmoid(in)
		want := referenceSigmoid(in)
		if math.Float32bits(got) != math.Float32bits(want) {
			t.Fatalf("Sigmoid(%v)=%v bits=%#x want %v bits=%#x", in, got, math.Float32bits(got), want, math.Float32bits(want))
		}
	}
}

func TestBoxCxcywhToXyxyParity(t *testing.T) {
	sizes := [][2]int{{640, 480}, {1920, 1080}, {1, 1}, {100, 300}}
	boxes := [][4]float32{
		{0, 0, 0, 0},
		{0.5, 0.5, 0.2, 0.4},
		{0.1, 0.2, 0.3, 0.4},
		{1, 1, 0.5, 0.5},
		{-0.1, -0.1, 0.5, 0.5},
		{0.5, 0.5, 2, 2},
		{0.25, 0.75, 0.1, 0.01},
	}
	for _, size := range sizes {
		for _, b := range boxes {
			got := BoxCxcywhToXyxy(b[0], b[1], b[2], b[3], size[0], size[1])
			want := referenceBoxCxcywhToXyxy(b[0], b[1], b[2], b[3], size[0], size[1])
			if got != want {
				t.Fatalf("size=%v box=%v got=%v want=%v", size, b, got, want)
			}
		}
	}
}

func TestBoxXyxyToOrigScaleParity(t *testing.T) {
	sizes := [][3]int{{640, 640, 480}, {640, 1920, 1080}, {384, 640, 480}, {512, 1, 1}}
	boxes := [][4]float32{
		{0, 0, 0, 0},
		{10, 20, 100, 200},
		{-50, -30, 700, 700},
		{213, 160, 426, 320},
		{0.5, 0.5, 639.5, 639.5},
	}
	for _, size := range sizes {
		for _, b := range boxes {
			got := BoxXyxyToOrigScale(b[0], b[1], b[2], b[3], size[0], size[1], size[2])
			want := referenceBoxXyxyToOrigScale(b[0], b[1], b[2], b[3], size[0], size[1], size[2])
			if got != want {
				t.Fatalf("inputSize=%d orig=%dx%d box=%v got=%v want=%v", size[0], size[1], size[2], b, got, want)
			}
		}
	}
}

func TestLetterboxBoxToOrigParity(t *testing.T) {
	paramsList := []LetterboxImageParams{
		{OrigW: 1280, OrigH: 720, Scale: 0.5, PadX: 0, PadY: 160},
		{OrigW: 963, OrigH: 681, Scale: 0.66459876, PadX: 0, PadY: 0},
		{OrigW: 800, OrigH: 534, Scale: 0.8, PadX: 64, PadY: 0},
		{OrigW: 100, OrigH: 100, Scale: 1.0, PadX: 10, PadY: 20},
	}
	boxes := [][4]float32{
		{0, 0, 0, 0},
		{10, 20, 100, 200},
		{-20, -10, 700, 700},
		{0, 160, 640, 520},
		{320.5, 260.25, 319.75, 259.5},
	}
	for _, p := range paramsList {
		for _, b := range boxes {
			got := LetterboxBoxToOrig(b[0], b[1], b[2], b[3], p)
			want := referenceLetterboxBoxToOrig(b[0], b[1], b[2], b[3], p)
			if got != want {
				t.Fatalf("params=%+v box=%v got=%v want=%v", p, b, got, want)
			}
		}
	}
}

func TestLetterboxPointToOrigParity(t *testing.T) {
	paramsList := []LetterboxImageParams{
		{OrigW: 1280, OrigH: 720, Scale: 0.5, PadX: 0, PadY: 160},
		{OrigW: 963, OrigH: 681, Scale: 0.66459876, PadX: 0, PadY: 0},
		{OrigW: 100, OrigH: 100, Scale: 1.0, PadX: 10, PadY: 20},
	}
	points := [][2]float32{{0, 0}, {10, 20}, {-20, -10}, {700, 700}, {320.5, 260.25}}
	for _, p := range paramsList {
		for _, pt := range points {
			got := LetterboxPointToOrig(pt[0], pt[1], p)
			want := referenceLetterboxPointToOrig(pt[0], pt[1], p)
			if got != want {
				t.Fatalf("params=%+v point=%v got=%v want=%v", p, pt, got, want)
			}
		}
	}
}

func TestResizeMaskParity(t *testing.T) {
	cases := []struct {
		name           string
		maskH, maskW   int
		box            image.Rectangle
		origW, origH   int
		threshold      float32
		applySigmoid   bool
		withHotValue   float32
		withOtherValue float32
	}{
		{"basic_probability", 4, 4, image.Rect(2, 2, 6, 6), 8, 8, 0.5, false, 0.9, 0.1},
		{"basic_logits", 4, 4, image.Rect(2, 2, 6, 6), 8, 8, 0.5, true, 2.0, -2.0},
		{"thumbnail_box", 10, 10, image.Rect(1, 1, 3, 3), 5, 5, 0.5, false, 0.9, 0.0},
		{"logits_negative_bounds", 5, 7, image.Rect(-2, -1, 9, 7), 6, 5, 0.25, true, 4.0, -4.0},
		{"empty_box", 4, 4, image.Rect(0, 0, 0, 0), 8, 8, 0.5, true, 0.9, 0.0},
		{"larger_than_image", 3, 3, image.Rect(0, 0, 12, 9), 5, 4, 0.75, false, 0.8, 0.2},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			maskData := make([]float32, tc.maskH*tc.maskW)
			for i := range maskData {
				if i%3 == 0 {
					maskData[i] = tc.withHotValue
				} else {
					maskData[i] = tc.withOtherValue
				}
			}
			activation := MaskProbability
			if tc.applySigmoid {
				activation = MaskLogits
			}
			got := ResizeMask(maskData, tc.maskH, tc.maskW, tc.box, tc.origW, tc.origH, tc.threshold, activation)
			want := referenceResizeMask(maskData, tc.maskH, tc.maskW, tc.box, tc.origW, tc.origH, tc.threshold, tc.applySigmoid)
			if got.Bounds() != want.Bounds() {
				t.Fatalf("bounds got=%v want=%v", got.Bounds(), want.Bounds())
			}
			for i := range got.Pix {
				if got.Pix[i] != want.Pix[i] {
					t.Fatalf("pix[%d] got=%d want=%d", i, got.Pix[i], want.Pix[i])
				}
			}
		})
	}
}

func TestResizeMaskThresholdBoundary(t *testing.T) {
	maskData := []float32{0, 0.5, 0.9, 2}
	prob := ResizeMask(maskData, 2, 2, image.Rect(0, 0, 4, 4), 4, 4, 0.5, MaskProbability)
	// Pixel (0,0) maps to mask index 0 (value 0): black.
	if prob.GrayAt(0, 0).Y != 0 {
		t.Fatalf("probability below threshold got %d want 0", prob.GrayAt(0, 0).Y)
	}
	// Pixel (2,0) maps to mask index 1 (value exactly 0.5): strict > leaves it black.
	if prob.GrayAt(2, 0).Y != 0 {
		t.Fatalf("probability at threshold got %d want 0", prob.GrayAt(2, 0).Y)
	}
	// Pixel (0,2) maps to mask index 2 (0.9): white.
	if prob.GrayAt(0, 2).Y != 255 {
		t.Fatalf("probability above threshold got %d want 255", prob.GrayAt(0, 2).Y)
	}

	logits := ResizeMask([]float32{0, 0.9, 2, -2}, 2, 2, image.Rect(0, 0, 4, 4), 4, 4, 0.5, MaskLogits)
	// Sigmoid(0) == 0.5, strict > leaves black; Sigmoid(2) > 0.5 is white.
	if logits.GrayAt(0, 0).Y != 0 {
		t.Fatalf("logit zero got %d want 0", logits.GrayAt(0, 0).Y)
	}
	if logits.GrayAt(0, 2).Y != 255 {
		t.Fatalf("positive logit got %d want 255", logits.GrayAt(0, 2).Y)
	}
	if logits.GrayAt(2, 2).Y != 0 {
		t.Fatalf("negative logit got %d want 0", logits.GrayAt(2, 2).Y)
	}
}
