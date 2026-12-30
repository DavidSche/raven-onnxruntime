// Command prepsample dumps the RGB bytes at each production preprocessing
// stage so 03_preprocess_parity.py can compare them with OpenCV/PIL.
package main

import (
	"bytes"
	"encoding/json"
	"flag"
	"fmt"
	"image"
	_ "image/gif"
	_ "image/jpeg"
	_ "image/png"
	"os"
	"path/filepath"

	"github.com/DavidSche/raven-onnxruntime/vision/vlm/eval"
	"github.com/DavidSche/raven-onnxruntime/vision/vlm/imageproc"
)

type stageInfo struct {
	OriginalWidth  int `json:"original_width"`
	OriginalHeight int `json:"original_height"`
	ResizedWidth   int `json:"resized_width"`
	ResizedHeight  int `json:"resized_height"`
	FinalWidth     int `json:"final_width"`
	FinalHeight    int `json:"final_height"`
}

func main() {
	imgPath := flag.String("image", "", "source image path")
	outDir := flag.String("out-dir", "", "directory for original.rgb, resized.rgb, final.rgb and stages.json")
	maxWidth := flag.Int("max-width", eval.DefaultPreprocessWidth, "resize images wider than this width")
	flag.Parse()
	if *imgPath == "" || *outDir == "" {
		fmt.Fprintln(os.Stderr, "prepsample: -image and -out-dir are required")
		os.Exit(2)
	}
	data, err := os.ReadFile(*imgPath)
	if err != nil {
		fmt.Fprintf(os.Stderr, "prepsample: read image: %v\n", err)
		os.Exit(1)
	}
	src, _, err := image.Decode(bytes.NewReader(data))
	if err != nil {
		fmt.Fprintf(os.Stderr, "prepsample: decode image: %v\n", err)
		os.Exit(1)
	}
	b := src.Bounds()
	ow, oh := b.Dx(), b.Dy()

	resized := image.Image(src)
	ww, wh := eval.BenchTargetSize(ow, oh, *maxWidth)
	if ww != ow || wh != oh {
		r, rerr := eval.AreaResize(src, ww, wh)
		if rerr != nil {
			fmt.Fprintf(os.Stderr, "prepsample: resize: %v\n", rerr)
			os.Exit(1)
		}
		resized = r
	}
	final, fw, fh, err := eval.PreprocessBenchSource(src, *maxWidth)
	if err != nil {
		fmt.Fprintf(os.Stderr, "prepsample: preprocess: %v\n", err)
		os.Exit(1)
	}
	if err := os.MkdirAll(*outDir, 0o755); err != nil {
		fmt.Fprintf(os.Stderr, "prepsample: mkdir: %v\n", err)
		os.Exit(1)
	}
	stages := map[string]image.Image{
		"original": src,
		"resized":  resized,
		"final":    final,
	}
	for name, img := range stages {
		rgb, perr := imageproc.ToRGB(img)
		if perr != nil {
			fmt.Fprintf(os.Stderr, "prepsample: rgb %s: %v\n", name, perr)
			os.Exit(1)
		}
		if werr := os.WriteFile(filepath.Join(*outDir, name+".rgb"), rgb.Pix, 0o644); werr != nil {
			fmt.Fprintf(os.Stderr, "prepsample: write %s: %v\n", name, werr)
			os.Exit(1)
		}
	}
	info := stageInfo{
		OriginalWidth: ow, OriginalHeight: oh,
		ResizedWidth: ww, ResizedHeight: wh,
		FinalWidth: fw, FinalHeight: fh,
	}
	raw, err := json.MarshalIndent(info, "", " ")
	if err != nil {
		fmt.Fprintf(os.Stderr, "prepsample: marshal: %v\n", err)
		os.Exit(1)
	}
	if err := os.WriteFile(filepath.Join(*outDir, "stages.json"), append(raw, '\n'), 0o644); err != nil {
		fmt.Fprintf(os.Stderr, "prepsample: write stages: %v\n", err)
		os.Exit(1)
	}
}
