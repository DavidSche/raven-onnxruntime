// Package imageproc implements the Qwen2-VL/Qwen3-VL image preprocessing
// pipeline used by WeVisOne-VL: smart_resize, Pillow-exact bicubic resizing,
// fused rescale+normalize and merge-block patch packing.
package imageproc

import "fmt"

// Config mirrors the relevant fields of processor_config.json and manifest
// params. Values must match the model artifact.
type Config struct {
	MinPixels         int
	MaxPixels         int
	PatchSize         int
	MergeSize         int
	TemporalPatchSize int
	SmartResizeFactor int
	RescaleFactor     float64
	ImageMean         [3]float64
	ImageStd          [3]float64
}

// DefaultConfig returns the WeVisOne-VL-2B / processor_config.json values
// (manifest params min_pixels=16384, max_pixels=2073600).
func DefaultConfig() Config {
	return Config{
		MinPixels:         16384,
		MaxPixels:         2073600,
		PatchSize:         16,
		MergeSize:         2,
		TemporalPatchSize: 2,
		SmartResizeFactor: 32,
		RescaleFactor:     0.00392156862745098,
		ImageMean:         [3]float64{0.5, 0.5, 0.5},
		ImageStd:          [3]float64{0.5, 0.5, 0.5},
	}
}

// Validate checks config consistency before processing.
func (c Config) Validate() error {
	if c.MinPixels <= 0 || c.MaxPixels <= 0 {
		return fmt.Errorf("imageproc: min_pixels=%d max_pixels=%d must be positive", c.MinPixels, c.MaxPixels)
	}
	if c.MinPixels > c.MaxPixels {
		return fmt.Errorf("imageproc: min_pixels=%d > max_pixels=%d", c.MinPixels, c.MaxPixels)
	}
	if c.PatchSize <= 0 || c.MergeSize <= 0 || c.TemporalPatchSize <= 0 {
		return fmt.Errorf("imageproc: patch_size=%d merge_size=%d temporal_patch_size=%d must be positive",
			c.PatchSize, c.MergeSize, c.TemporalPatchSize)
	}
	if c.SmartResizeFactor <= 0 {
		return fmt.Errorf("imageproc: smart_resize_factor=%d must be positive", c.SmartResizeFactor)
	}
	expectedFactor := c.PatchSize * c.MergeSize
	if expectedFactor != c.SmartResizeFactor {
		return fmt.Errorf("imageproc: smart_resize_factor=%d must equal patch_size*merge_size=%d",
			c.SmartResizeFactor, expectedFactor)
	}
	if c.RescaleFactor <= 0 {
		return fmt.Errorf("imageproc: rescale_factor=%g must be positive", c.RescaleFactor)
	}
	for i := 0; i < 3; i++ {
		if c.ImageStd[i] == 0 {
			return fmt.Errorf("imageproc: image_std[%d] is zero", i)
		}
	}
	return nil
}
