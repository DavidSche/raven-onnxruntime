// Command prepsha computes the exact WeVisOne-VL image preprocessing contract
// (grid_thw, pixel_values shape and float32 little-endian SHA-256) for a list
// of images using the same imageproc implementation as the Go runtime. It is
// paired with tools/vlm_m25/01_preprocess_parity.py to prove byte-level parity
// against the Hugging Face Qwen2VLImageProcessor reference.
package main

import (
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"flag"
	"fmt"
	"image"
	_ "image/jpeg"
	_ "image/png"
	"math"
	"os"
	"path/filepath"

	"github.com/DavidSche/raven-onnxruntime/vision/vlm/imageproc"
)

type manifestImageProc struct {
	Params struct {
		MinPixels int `json:"min_pixels"`
		MaxPixels int `json:"max_pixels"`
	} `json:"params"`
	VLM struct {
		ImageProcessor struct {
			MinPixels         int       `json:"min_pixels"`
			MaxPixels         int       `json:"max_pixels"`
			RescaleFactor     float64   `json:"rescale_factor"`
			ImageMean         []float64 `json:"image_mean"`
			ImageStd          []float64 `json:"image_std"`
			PatchSize         int       `json:"patch_size"`
			MergeSize         int       `json:"merge_size"`
			TemporalPatchSize int       `json:"temporal_patch_size"`
			SmartResizeFactor int       `json:"smart_resize_factor"`
		} `json:"image_processor"`
	} `json:"vlm"`
}

type caseResult struct {
	Path          string `json:"path"`
	Width         int    `json:"width"`
	Height        int    `json:"height"`
	ResizedWidth  int    `json:"resized_width"`
	ResizedHeight int    `json:"resized_height"`
	GridTHW       [3]int `json:"grid_thw"`
	PixelShape    [2]int `json:"pixel_shape"`
	PixelSHA256   string `json:"pixel_sha256"`
}

type output struct {
	SchemaVersion string       `json:"schema_version"`
	Cases         []caseResult `json:"cases"`
}

func loadConfig(path string) (imageproc.Config, error) {
	cfg := imageproc.DefaultConfig()
	if path == "" {
		return cfg, nil
	}
	raw, err := os.ReadFile(path)
	if err != nil {
		return cfg, err
	}
	var m manifestImageProc
	if err := json.Unmarshal(raw, &m); err != nil {
		return cfg, err
	}
	ip := m.VLM.ImageProcessor
	if ip.MinPixels > 0 {
		cfg.MinPixels = ip.MinPixels
	}
	if ip.MaxPixels > 0 {
		cfg.MaxPixels = ip.MaxPixels
	}
	if ip.RescaleFactor > 0 {
		cfg.RescaleFactor = ip.RescaleFactor
	}
	if len(ip.ImageMean) == 3 {
		cfg.ImageMean = [3]float64{ip.ImageMean[0], ip.ImageMean[1], ip.ImageMean[2]}
	}
	if len(ip.ImageStd) == 3 {
		cfg.ImageStd = [3]float64{ip.ImageStd[0], ip.ImageStd[1], ip.ImageStd[2]}
	}
	if ip.PatchSize > 0 {
		cfg.PatchSize = ip.PatchSize
	}
	if ip.MergeSize > 0 {
		cfg.MergeSize = ip.MergeSize
	}
	if ip.TemporalPatchSize > 0 {
		cfg.TemporalPatchSize = ip.TemporalPatchSize
	}
	if ip.SmartResizeFactor > 0 {
		cfg.SmartResizeFactor = ip.SmartResizeFactor
	}
	return cfg, nil
}

func pixelSHA256(values []float32) string {
	buf := make([]byte, 4*len(values))
	for i, v := range values {
		binary.LittleEndian.PutUint32(buf[i*4:], math.Float32bits(v))
	}
	sum := sha256.Sum256(buf)
	return hex.EncodeToString(sum[:])
}

func main() {
	manifest := flag.String("manifest", "", "optional model manifest.json for image processor config")
	outPath := flag.String("out", "", "optional output JSON path (default stdout)")
	dumpDir := flag.String("dump-dir", "", "optional directory to write each case's raw little-endian float32 pixel_values")
	flag.Parse()
	if flag.NArg() == 0 {
		fmt.Fprintln(os.Stderr, "usage: prepsha [-manifest PATH] [-out PATH] IMAGE...")
		os.Exit(2)
	}
	cfg, err := loadConfig(*manifest)
	if err != nil {
		fmt.Fprintf(os.Stderr, "load config: %v\n", err)
		os.Exit(1)
	}
	res := output{SchemaVersion: "m54-opencv-preprocess-parity-v1"}
	for idx, path := range flag.Args() {
		f, err := os.Open(path)
		if err != nil {
			fmt.Fprintf(os.Stderr, "open %s: %v\n", path, err)
			os.Exit(1)
		}
		img, _, err := image.Decode(f)
		_ = f.Close()
		if err != nil {
			fmt.Fprintf(os.Stderr, "decode %s: %v\n", path, err)
			os.Exit(1)
		}
		proc, err := imageproc.Process(img, cfg)
		if err != nil {
			fmt.Fprintf(os.Stderr, "process %s: %v\n", path, err)
			os.Exit(1)
		}
		if *dumpDir != "" {
			buf := make([]byte, 4*len(proc.PixelValues))
			for i, v := range proc.PixelValues {
				binary.LittleEndian.PutUint32(buf[i*4:], math.Float32bits(v))
			}
			if err := os.WriteFile(filepath.Join(*dumpDir, fmt.Sprintf("%04d.f32", idx)), buf, 0o644); err != nil {
				fmt.Fprintf(os.Stderr, "dump %d: %v\n", idx, err)
				os.Exit(1)
			}
		}
		res.Cases = append(res.Cases, caseResult{
			Path:          filepath.ToSlash(path),
			Width:         proc.SourceWidth,
			Height:        proc.SourceHeight,
			ResizedWidth:  proc.ResizedWidth,
			ResizedHeight: proc.ResizedHeight,
			GridTHW:       proc.ImageGrid.THW(),
			PixelShape:    [2]int{proc.PatchRows(), proc.FeatureSize()},
			PixelSHA256:   pixelSHA256(proc.PixelValues),
		})
	}
	raw, err := json.MarshalIndent(res, "", "  ")
	if err != nil {
		fmt.Fprintf(os.Stderr, "marshal: %v\n", err)
		os.Exit(1)
	}
	raw = append(raw, '\n')
	if *outPath == "" {
		_, _ = os.Stdout.Write(raw)
		return
	}
	if err := os.WriteFile(*outPath, raw, 0o644); err != nil {
		fmt.Fprintf(os.Stderr, "write %s: %v\n", *outPath, err)
		os.Exit(1)
	}
}
