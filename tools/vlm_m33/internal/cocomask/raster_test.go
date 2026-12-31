package cocomask

import (
	"math"
	"testing"
)

func TestRasterizeRectilinearSquare(t *testing.T) {
	// Unit square [1,4) x [1,4) covers pixel centers (1.5..3.5)^2 => 9 pixels.
	polys := [][]float64{{1, 1, 4, 1, 4, 4, 1, 4}}
	mask, area, err := RasterizePolygons(polys, 6, 6, 6, 6)
	if err != nil {
		t.Fatalf("RasterizePolygons: %v", err)
	}
	if area != 9 {
		t.Fatalf("area=%d want 9", area)
	}
	if len(mask) != 36 {
		t.Fatalf("mask len=%d want 36", len(mask))
	}
	for y := 0; y < 6; y++ {
		for x := 0; x < 6; x++ {
			want := float32(0)
			if x >= 1 && x <= 3 && y >= 1 && y <= 3 {
				want = 1
			}
			if got := mask[y*6+x]; got != want {
				t.Fatalf("mask[%d,%d]=%v want %v", y, x, got, want)
			}
		}
	}
}

func TestRasterizeMultipleRingsUnion(t *testing.T) {
	polys := [][]float64{
		{0, 0, 2, 0, 2, 2, 0, 2},
		{4, 4, 6, 4, 6, 6, 4, 6},
		// Overlapping ring must union, not double count.
		{0, 0, 1, 0, 1, 1, 0, 1},
	}
	_, area, err := RasterizePolygons(polys, 8, 8, 8, 8)
	if err != nil {
		t.Fatalf("RasterizePolygons: %v", err)
	}
	if area != 8 {
		t.Fatalf("area=%d want 8 (4+4 union)", area)
	}
}

func TestRasterizeClipsToImage(t *testing.T) {
	polys := [][]float64{{-1, -1, 2, -1, 2, 2, -1, 2}}
	mask, area, err := RasterizePolygons(polys, 4, 4, 4, 4)
	if err != nil {
		t.Fatalf("RasterizePolygons: %v", err)
	}
	if area != 4 {
		t.Fatalf("area=%d want 4", area)
	}
	for i, v := range mask {
		want := float32(0)
		if i == 0 || i == 1 || i == 4 || i == 5 {
			want = 1
		}
		if v != want {
			t.Fatalf("mask[%d]=%v want %v", i, v, want)
		}
	}
}

func TestRasterizeScalesSourceToTarget(t *testing.T) {
	polys := [][]float64{{0, 0, 4, 0, 4, 4, 0, 4}}
	_, area, err := RasterizePolygons(polys, 4, 4, 8, 8)
	if err != nil {
		t.Fatalf("RasterizePolygons: %v", err)
	}
	if area != 64 {
		t.Fatalf("area=%d want 64", area)
	}
}

func TestRasterizeTriangleAtPixelCenters(t *testing.T) {
	// Right triangle with vertices (0,0),(4,0),(0,4): pixel centers strictly
	// inside x+y<4 are row counts 3+2+1=6.
	polys := [][]float64{{0, 0, 4, 0, 0, 4}}
	_, area, err := RasterizePolygons(polys, 4, 4, 4, 4)
	if err != nil {
		t.Fatalf("RasterizePolygons: %v", err)
	}
	if area != 6 {
		t.Fatalf("area=%d want 6", area)
	}
}

func TestRasterizeDegenerateInputs(t *testing.T) {
	cases := []struct {
		name           string
		polys          [][]float64
		sw, sh, tw, th int
	}{
		{"bad_dims", [][]float64{{0, 0, 1, 0, 1, 1}}, 0, 4, 4, 4},
		{"no_polys", nil, 4, 4, 4, 4},
		{"short_ring", [][]float64{{0, 0, 1, 0}}, 4, 4, 4, 4},
		{"odd_coords", [][]float64{{0, 0, 1, 0, 1}}, 4, 4, 4, 4},
		{"nan_coord", [][]float64{{0, 0, math.NaN(), 0, 1, 1}}, 4, 4, 4, 4},
		{"inf_coord", [][]float64{{0, 0, math.Inf(1), 0, 1, 1}}, 4, 4, 4, 4},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if _, _, err := RasterizePolygons(tc.polys, tc.sw, tc.sh, tc.tw, tc.th); err == nil {
				t.Fatalf("expected error")
			}
		})
	}
}
