package sam2

import (
	"image"
	"image/color"
	"math"
	"testing"
)

func TestSAM2UtilsDelegateWithImageNetConstants(t *testing.T) {
	src := image.NewRGBA(image.Rect(0, 0, 3, 2))
	src.SetRGBA(0, 0, color.RGBA{10, 20, 30, 255})
	src.SetRGBA(1, 0, color.RGBA{40, 50, 60, 255})
	src.SetRGBA(2, 1, color.RGBA{70, 80, 90, 255})

	got := normalizeAndPad(src, 4, 4)
	const targetW, targetH = 4, 4
	checks := []struct {
		x, y int
		r    uint32
		mean float32
		std  float32
		ch   int
	}{
		{0, 0, 10 * 257, MeanR, StdR, 0},
		{0, 0, 20 * 257, MeanG, StdG, 1},
		{0, 0, 30 * 257, MeanB, StdB, 2},
		{2, 1, 70 * 257, MeanR, StdR, 0},
	}
	for _, c := range checks {
		v := float32(c.r) / 65535.0
		want := (v - c.mean) / c.std
		idx := c.ch*targetW*targetH + c.y*targetW + c.x
		if math.Float32bits(got[idx]) != math.Float32bits(want) {
			t.Fatalf("channel=%d (%d,%d) got=%v want=%v", c.ch, c.x, c.y, got[idx], want)
		}
	}
	// Padding region stays zero.
	if got[3] != 0 || got[targetW*targetH+3] != 0 || got[2*targetW*targetH+3] != 0 {
		t.Fatalf("padding not zero: %v", got[3])
	}

	logits := make([]float32, 2*2)
	logits[0] = 1
	logits[1] = 0
	mask := upscaleMaskLogits(logits, 2, 2, 2, 2, 2)
	// maskThreshold=0 uses strict '>' so equality is background.
	if mask[0] != 255 || mask[1] != 0 || mask[2] != 0 || mask[3] != 0 {
		t.Fatalf("mask=%v want [255 0 0 0]", mask)
	}
}
