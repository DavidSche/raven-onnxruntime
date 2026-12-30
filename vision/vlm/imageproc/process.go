package imageproc

import (
	"fmt"
	"image"
	"math"
)

// ImageGrid is the Qwen image_grid_thw triplet. For still images T is 1.
type ImageGrid struct {
	T int
	H int
	W int
}

// THW returns the triplet in [T,H,W] order (as used by image_grid_thw and
// M-RoPE).
func (g ImageGrid) THW() [3]int { return [3]int{g.T, g.H, g.W} }

// VisualTokens returns the number of merged visual tokens:
// T * (H/mergeSize) * (W/mergeSize).
func (g ImageGrid) VisualTokens(mergeSize int) (int, error) {
	if mergeSize <= 0 {
		return 0, fmt.Errorf("imageproc: invalid merge_size %d", mergeSize)
	}
	if g.T <= 0 || g.H <= 0 || g.W <= 0 {
		return 0, fmt.Errorf("imageproc: invalid image grid [%d,%d,%d]", g.T, g.H, g.W)
	}
	if g.H%mergeSize != 0 || g.W%mergeSize != 0 {
		return 0, fmt.Errorf("imageproc: grid [%d,%d,%d] not divisible by merge_size=%d", g.T, g.H, g.W, mergeSize)
	}
	tokens := int64(g.T) * int64(g.H/mergeSize) * int64(g.W/mergeSize)
	if tokens > int64(int(^uint(0)>>1)) {
		return 0, fmt.Errorf("imageproc: visual token count overflows int")
	}
	return int(tokens), nil
}

// Processed is the output of image preprocessing.
type Processed struct {
	ImageGrid       ImageGrid
	PixelValues     []float32 // flattened [grid.H*grid.W, 3*temporalPatchSize*patchSize*patchSize]
	SourceWidth     int
	SourceHeight    int
	ResizedWidth    int
	ResizedHeight   int
	TemporalPatchSz int
	PatchSize       int
	MergeSize       int
}

// PatchRows returns the first dimension of pixel_values
// (T*grid.H*grid.W for the general processor contract; still images T=1).
func (p *Processed) PatchRows() int { return p.ImageGrid.T * p.ImageGrid.H * p.ImageGrid.W }

// FeatureSize returns the second dimension of pixel_values
// (3*temporal_patch_size*patch_size*patch_size).
func (p *Processed) FeatureSize() int {
	return 3 * p.TemporalPatchSz * p.PatchSize * p.PatchSize
}

// SmartResize ports transformers' Qwen2-VL smart_resize exactly. It returns
// resized (height, width), both multiples of cfg.SmartResizeFactor.
func SmartResize(height, width int, cfg Config) (int, int, error) {
	if err := cfg.Validate(); err != nil {
		return 0, 0, err
	}
	if height <= 0 || width <= 0 {
		return 0, 0, fmt.Errorf("imageproc: invalid image dimensions %dx%d", width, height)
	}
	factor := cfg.SmartResizeFactor
	maxDim, minDim := height, width
	if width > height {
		maxDim, minDim = width, height
	}
	ratio := float64(maxDim) / float64(minDim)
	if ratio > 200.0 {
		return 0, 0, fmt.Errorf("imageproc: absolute aspect ratio must be smaller than 200, got %g", ratio)
	}
	hBar := int(math.RoundToEven(float64(height)/float64(factor))) * factor
	wBar := int(math.RoundToEven(float64(width)/float64(factor))) * factor
	area := int64(hBar) * int64(wBar)
	if area > int64(cfg.MaxPixels) {
		beta := math.Sqrt(float64(height) * float64(width) / float64(cfg.MaxPixels))
		hBar = int(math.Floor(float64(height)/beta/float64(factor))) * factor
		if hBar < factor {
			hBar = factor
		}
		wBar = int(math.Floor(float64(width)/beta/float64(factor))) * factor
		if wBar < factor {
			wBar = factor
		}
	} else if area < int64(cfg.MinPixels) {
		beta := math.Sqrt(float64(cfg.MinPixels) / (float64(height) * float64(width)))
		hBar = int(math.Ceil(float64(height)*beta/float64(factor))) * factor
		wBar = int(math.Ceil(float64(width)*beta/float64(factor))) * factor
	}
	if hBar <= 0 || wBar <= 0 {
		return 0, 0, fmt.Errorf("imageproc: smart_resize produced invalid size %dx%d for input %dx%d", wBar, hBar, width, height)
	}
	return hBar, wBar, nil
}

// Process runs the full Qwen2-VL still-image pipeline:
// RGB conversion → smart_resize → Pillow-exact bicubic resize → fused
// rescale+normalize (x-127.5)/127.5 in float32 → merge-block patch packing.
func Process(img image.Image, cfg Config) (*Processed, error) {
	if err := cfg.Validate(); err != nil {
		return nil, err
	}
	rgb, err := ToRGB(img)
	if err != nil {
		return nil, err
	}
	resizedH, resizedW, err := SmartResize(rgb.Height, rgb.Width, cfg)
	if err != nil {
		return nil, err
	}
	resized := rgb
	if resizedW != rgb.Width || resizedH != rgb.Height {
		resized, err = ResizeBicubic(rgb, resizedW, resizedH)
		if err != nil {
			return nil, err
		}
	}
	if resizedH%cfg.PatchSize != 0 || resizedW%cfg.PatchSize != 0 {
		return nil, fmt.Errorf("imageproc: resized size %dx%d not divisible by patch_size=%d", resizedW, resizedH, cfg.PatchSize)
	}
	gridH := resizedH / cfg.PatchSize
	gridW := resizedW / cfg.PatchSize
	if gridH%cfg.MergeSize != 0 || gridW%cfg.MergeSize != 0 {
		return nil, fmt.Errorf("imageproc: patch grid %dx%d not divisible by merge_size=%d", gridH, gridW, cfg.MergeSize)
	}
	grid := ImageGrid{T: 1, H: gridH, W: gridW}

	// HF's torchvision backend fuses mean/std and rescale_factor:
	//   mean_scaled = mean * (1/rescale_factor)
	//   std_scaled  = std  * (1/rescale_factor)
	//   do_rescale=False, normalize(x, mean_scaled, std_scaled)
	// For the official config this is (x - 127.5)/127.5 in float32, which
	// differs in the last bit from (x/255 - 0.5)/0.5 for 128/256 byte values.
	invRescale := float32(1.0 / cfg.RescaleFactor)
	var meanScaled, stdScaled [3]float32
	for c := 0; c < 3; c++ {
		meanScaled[c] = float32(cfg.ImageMean[c]) * invRescale
		stdScaled[c] = float32(cfg.ImageStd[c]) * invRescale
	}

	patchRows := gridH * gridW
	featureSize := 3 * cfg.TemporalPatchSize * cfg.PatchSize * cfg.PatchSize
	if int64(patchRows)*int64(featureSize) > int64(int(^uint(0)>>1)) {
		return nil, fmt.Errorf("imageproc: pixel_values size overflows int")
	}
	pv := make([]float32, 0, patchRows*featureSize)
	blocksH := gridH / cfg.MergeSize
	blocksW := gridW / cfg.MergeSize
	ps := cfg.PatchSize
	for blockY := 0; blockY < blocksH; blockY++ {
		for blockX := 0; blockX < blocksW; blockX++ {
			for intraY := 0; intraY < cfg.MergeSize; intraY++ {
				pyGrid := blockY*cfg.MergeSize + intraY
				baseY := pyGrid * ps
				for intraX := 0; intraX < cfg.MergeSize; intraX++ {
					pxGrid := blockX*cfg.MergeSize + intraX
					baseX := pxGrid * ps
					for c := 0; c < 3; c++ {
						for t := 0; t < cfg.TemporalPatchSize; t++ {
							for py := 0; py < ps; py++ {
								y := baseY + py
								rowStart := (y*resized.Width + baseX) * 3
								for px := 0; px < ps; px++ {
									v := float32(resized.Pix[rowStart+px*3+c])
									pv = append(pv, (v-meanScaled[c])/stdScaled[c])
								}
							}
						}
					}
				}
			}
		}
	}
	if len(pv) != patchRows*featureSize {
		return nil, fmt.Errorf("imageproc: internal pixel_values length mismatch got=%d want=%d", len(pv), patchRows*featureSize)
	}
	return &Processed{
		ImageGrid:       grid,
		PixelValues:     pv,
		SourceWidth:     rgb.Width,
		SourceHeight:    rgb.Height,
		ResizedWidth:    resizedW,
		ResizedHeight:   resizedH,
		TemporalPatchSz: cfg.TemporalPatchSize,
		PatchSize:       cfg.PatchSize,
		MergeSize:       cfg.MergeSize,
	}, nil
}
