// Package cocomask provides a deterministic pure-Go COCO polygon mask
// rasterizer used by the Phase 28 human-annotated segmentation evaluation.
package cocomask

import (
	"fmt"
	"math"
	"sort"
)

// RasterizePolygons rasterizes one COCO instance segmentation (a list of flat
// [x0,y0,x1,y1,...] polygon rings in source-image pixel coordinates) into a
// row-major [targetH,targetW] binary probability map in {0,1}.
//
// The rasterization convention is intentionally fixed and documented in the
// Phase 28 report: polygon coordinates are scaled from source to target image
// dimensions, pixel centers (x+0.5, y+0.5) are tested with the even-odd rule,
// horizontal spans are half-open [xa,xb), and all polygon rings of the instance
// are unioned. This deterministic convention avoids any dependency on the
// Python pycocotools binary and is stable across hosts.
func RasterizePolygons(polys [][]float64, sourceW, sourceH, targetW, targetH int) ([]float32, int, error) {
	if sourceW <= 0 || sourceH <= 0 || targetW <= 0 || targetH <= 0 {
		return nil, 0, fmt.Errorf("cocomask: invalid dimensions source=%dx%d target=%dx%d", sourceW, sourceH, targetW, targetH)
	}
	if len(polys) == 0 {
		return nil, 0, fmt.Errorf("cocomask: instance has no polygon rings")
	}
	mask := make([]bool, targetW*targetH)
	sx := float64(targetW) / float64(sourceW)
	sy := float64(targetH) / float64(sourceH)
	for ringIdx, ring := range polys {
		if len(ring) < 6 || len(ring)%2 != 0 {
			return nil, 0, fmt.Errorf("cocomask: polygon[%d] has %d coordinates (want even and >=6)", ringIdx, len(ring))
		}
		for _, v := range ring {
			if math.IsNaN(v) || math.IsInf(v, 0) {
				return nil, 0, fmt.Errorf("cocomask: polygon[%d] has non-finite coordinate", ringIdx)
			}
		}
		// Scale ring coordinates once.
		ptsX := make([]float64, len(ring)/2)
		ptsY := make([]float64, len(ring)/2)
		for i := 0; i < len(ring); i += 2 {
			ptsX[i/2] = ring[i] * sx
			ptsY[i/2] = ring[i+1] * sy
		}
		n := len(ptsX)
		xs := make([]float64, 0, n)
		for y := 0; y < targetH; y++ {
			cy := float64(y) + 0.5
			xs = xs[:0]
			for i := 0; i < n; i++ {
				j := (i + 1) % n
				x1, y1 := ptsX[i], ptsY[i]
				x2, y2 := ptsX[j], ptsY[j]
				if y1 == y2 {
					continue
				}
				// Half-open vertical rule so a ray through a shared vertex is
				// counted exactly once.
				if (y1 <= cy && cy < y2) || (y2 <= cy && cy < y1) {
					x := x1 + (cy-y1)*(x2-x1)/(y2-y1)
					xs = append(xs, x)
				}
			}
			if len(xs) < 2 {
				continue
			}
			sort.Float64s(xs)
			for i := 0; i+1 < len(xs); i += 2 {
				xa, xb := xs[i], xs[i+1]
				if xb <= xa {
					continue
				}
				// Pixel center cx=x+0.5 in [xa,xb):
				// xa-0.5 <= x < xb-0.5 => start=ceil(xa-0.5), end=ceil(xb-0.5).
				start := int(math.Ceil(xa - 0.5))
				end := int(math.Ceil(xb - 0.5))
				if start < 0 {
					start = 0
				}
				if end > targetW {
					end = targetW
				}
				for x := start; x < end; x++ {
					mask[y*targetW+x] = true
				}
			}
		}
	}
	out := make([]float32, len(mask))
	area := 0
	for i, v := range mask {
		if v {
			out[i] = 1
			area++
		}
	}
	return out, area, nil
}
