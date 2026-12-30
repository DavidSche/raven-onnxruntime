# Implementation Plan - Fix Code Review Issues

This plan details the technical steps to confirm and resolve the issues identified in the [code_review_report.md](file:///E:/study-place/Davidche/2026/raven/raven-onnxruntime/doc/code_review_report.md).

## Proposed Changes

We will systematically address each of the 8 issues identified in the code review report.

---

### 1. Extract Common Preprocessing Logic (Issue 1)

#### [NEW] [preprocess.go](file:///E:/study-place/Davidche/2026/raven/raven-onnxruntime/vision/preprocess.go)
We will introduce a central preprocessing file containing highly optimized CHW conversion routines supporting:
- Fast paths for `RawRGBImage`, `*image.RGBA`, and `*image.NRGBA`.
- Optional ImageNet mean/std normalization.
- Square/rectangular target shapes.

```go
package vision

import (
	"image"
	"image/draw"
)

type RawRGBImage interface {
	RawRGB() ([]byte, int)
}

// CHWFromRGBA converts RGBA pixel bytes to CHW float32 format with optional normalization.
func CHWFromRGBA(data []float32, pix []byte, stride, planeSize, targetW, width, height int, means, stds *[3]float32) {
	if means != nil && stds != nil {
		m0, m1, m2 := means[0], means[1], means[2]
		s0, s1, s2 := stds[0], stds[1], stds[2]
		for y := 0; y < height; y++ {
			rowBase := y * stride
			dstBase := y * targetW
			for x := 0; x < width; x++ {
				srcIdx := rowBase + x*4
				dstIdx := dstBase + x
				data[dstIdx] = (float32(pix[srcIdx])/255.0 - m0) / s0
				data[planeSize+dstIdx] = (float32(pix[srcIdx+1])/255.0 - m1) / s1
				data[2*planeSize+dstIdx] = (float32(pix[srcIdx+2])/255.0 - m2) / s2
			}
		}
	} else {
		for y := 0; y < height; y++ {
			rowBase := y * stride
			dstBase := y * targetW
			for x := 0; x < width; x++ {
				srcIdx := rowBase + x*4
				dstIdx := dstBase + x
				data[dstIdx] = float32(pix[srcIdx]) / 255.0
				data[planeSize+dstIdx] = float32(pix[srcIdx+1]) / 255.0
				data[2*planeSize+dstIdx] = float32(pix[srcIdx+2]) / 255.0
			}
		}
	}
}

// CHWFromRGB24 converts RGB24 pixel bytes to CHW float32 format with optional normalization.
func CHWFromRGB24(data []float32, pix []byte, stride, planeSize, targetW, width, height int, means, stds *[3]float32) {
	if means != nil && stds != nil {
		m0, m1, m2 := means[0], means[1], means[2]
		s0, s1, s2 := stds[0], stds[1], stds[2]
		for y := 0; y < height; y++ {
			rowBase := y * stride
			dstBase := y * targetW
			for x := 0; x < width; x++ {
				srcIdx := rowBase + x*3
				dstIdx := dstBase + x
				data[dstIdx] = (float32(pix[srcIdx])/255.0 - m0) / s0
				data[planeSize+dstIdx] = (float32(pix[srcIdx+1])/255.0 - m1) / s1
				data[2*planeSize+dstIdx] = (float32(pix[srcIdx+2])/255.0 - m2) / s2
			}
		}
	} else {
		for y := 0; y < height; y++ {
			rowBase := y * stride
			dstBase := y * targetW
			for x := 0; x < width; x++ {
				srcIdx := rowBase + x*3
				dstIdx := dstBase + x
				data[dstIdx] = float32(pix[srcIdx]) / 255.0
				data[planeSize+dstIdx] = float32(pix[srcIdx+1]) / 255.0
				data[2*planeSize+dstIdx] = float32(pix[srcIdx+2]) / 255.0
			}
		}
	}
}

// CHWFromImage converts any image.Image to CHW format with optional normalization.
func CHWFromImage(data []float32, img image.Image, planeSize, targetW, width, height int, means, stds *[3]float32) {
	switch src := img.(type) {
	case RawRGBImage:
		pix, stride := src.RawRGB()
		CHWFromRGB24(data, pix, stride, planeSize, targetW, width, height, means, stds)
	case *image.RGBA:
		CHWFromRGBA(data, src.Pix, src.Stride, planeSize, targetW, width, height, means, stds)
	case *image.NRGBA:
		CHWFromRGBA(data, src.Pix, src.Stride, planeSize, targetW, width, height, means, stds)
	default:
		rgba := image.NewRGBA(image.Rect(0, 0, width, height))
		draw.Draw(rgba, rgba.Bounds(), img, img.Bounds().Min, draw.Src)
		CHWFromRGBA(data, rgba.Pix, rgba.Stride, planeSize, targetW, width, height, means, stds)
	}
}
```

We will then refactor the following files to use this new preprocessing module:
- [MODIFY] `yolo26/util.go`
- [MODIFY] `yolov11/utils.go`
- [MODIFY] `rfdetr/utils.go`
- [MODIFY] `edgecrafter/utils.go`
- [MODIFY] `ltdetr/utils.go`
- [MODIFY] `groundingdino/utils.go`
- [MODIFY] `groundedsam2/utils.go`

---

### 2. Solve Resource Leaks (Issue 2)
We will introduce a clean, safe defer block immediately following `session.Run()` in all model engines to ensure all returned `*ort.Value` resources are freed on early returns or function completion.

```go
	outputValues, err := e.session.Run(inputValues)
	if err != nil {
		return nil, fmt.Errorf("inference failed: %w", err)
	}
	defer func() {
		for _, v := range outputValues {
			if v != nil {
				v.Destroy()
			}
		}
	}()
```

We will modify the following engine implementation files:
- [MODIFY] `yolov11/engine_det.go`
- [MODIFY] `yolov11/engine_seg.go`
- [MODIFY] `yolov11/engine_pose.go`
- [MODIFY] `yolov11/engine_obb.go`
- [MODIFY] `yolov11/engine_cls.go`
- [MODIFY] `yolo26/engine_det.go`
- [MODIFY] `yolo26/engine_seg.go`
- [MODIFY] `yolo26/engine_pose.go`
- [MODIFY] `yolo26/engine_obb.go`
- [MODIFY] `yolo26/engine_cls.go`
- [MODIFY] `rfdetr/engine_det.go`
- [MODIFY] `rfdetr/engine_seg.go`
- [MODIFY] `rfdetr/engine_kp.go`
- [MODIFY] `ltdetr/engine_det.go`
- [MODIFY] `edgecrafter/engine_det.go`
- [MODIFY] `edgecrafter/engine_seg.go`
- [MODIFY] `edgecrafter/engine_pose.go`
- [MODIFY] `depth_anything3/engine.go`

---

### 3. Replace Hardcoded Printfs in SAM3 (Issue 3)
We will modify [sam3/engine.go](file:///E:/study-place/Davidche/2026/raven/raven-onnxruntime/vision/sam3/engine.go) to import `"github.com/DavidSche/raven-onnxruntime/ort/ortlog"` and replace all `fmt.Printf` calls with `ortlog.Debugw`.

---

### 4. Clarify GroundingDINO Tokenizer Limitation (Issue 4)
We will add a prominent documentation warning/note in `readme.md` and `readme_zh.md` explaining the character-based simple tokenizer restriction, and explaining the python cache-based tokenization path for production usage.

---

### 5. Deduplicate GroundingDINO and Grounded-SAM2 Tokenizer (Issue 5)
We will extract the duplicate tokenization helpers to a common package under `vision/tokenizer`.

#### [NEW] [tokenizer.go](file:///E:/study-place/Davidche/2026/raven/raven-onnxruntime/vision/tokenizer/tokenizer.go)
```go
package tokenizer

import (
	"encoding/binary"
	"fmt"
	"os"
	"strings"

	ort "github.com/DavidSche/raven-onnxruntime/ort"
)

// TokenizeCaptions tokenizes captions.
func TokenizeCaptions(session *ort.Session, captions []string, maxTextLen int) (
	inputIds, attentionMask, tokenTypeIds, textSelfAttnMasks, positionIds *ort.Value, err error,
) {
	inputIds, attentionMask, tokenTypeIds, textSelfAttnMasks, positionIds, err = LoadCachedTokenization(session, captions, maxTextLen)
	if err == nil {
		return
	}
	return SimpleTokenize(session, captions, maxTextLen)
}

// SimpleTokenize performs simple placeholder tokenization.
func SimpleTokenize(session *ort.Session, captions []string, maxTextLen int) (*ort.Value, *ort.Value, *ort.Value, *ort.Value, *ort.Value, error) {
    ...
}

// LoadCachedTokenization loads tokenization from local cache files.
func LoadCachedTokenization(session *ort.Session, captions []string, maxTextLen int) (*ort.Value, *ort.Value, *ort.Value, *ort.Value, *ort.Value, error) {
    ...
}
...
```

Then we will modify the calling sites in `groundingdino` and `groundedsam2` packages.

---

### 6. Centralize Model Path Constants (Issue 7)
We will add central model filename mapping constants in [path.go](file:///E:/study-place/Davidche/2026/raven/raven-onnxruntime/internal/modelpath/path.go).

```go
const (
	YOLOv11DetFile  = "yolo11m.onnx"
	YOLOv11SegFile  = "yolo11m-seg.onnx"
	YOLOv11ClsFile  = "yolo11m-cls.onnx"
	YOLOv11PoseFile = "yolo11m-pose.onnx"
	YOLOv11OBBFile  = "yolo11m-obb.onnx"

	YOLO26DetFile  = "yolo26m.onnx"
	YOLO26SegFile  = "yolo26m-seg.onnx"
	YOLO26ClsFile  = "yolo26-cls.onnx"
	YOLO26PoseFile = "yolo26m-pose.onnx"
	YOLO26OBBFile  = "yolo26m-obb.onnx"

	RFDETRDetFile      = "rf-detr-base-coco.onnx"
	RFDETRSegFile      = "rf-detr-seg-nano.onnx"
	RFDETRKeypointFile = "rf-detr-keypoint-preview.onnx"

	LTDETRDetFile = "dinov3_vits16-ltdetr-coco.onnx"

	EdgeCrafterDetFile  = "ecdet_s.onnx"
	EdgeCrafterSegFile  = "ecseg_s.onnx"
	EdgeCrafterPoseFile = "ecpose_s.onnx"
)
```

We will then refactor all `DefaultConfig()` and `DefaultDetConfig()` implementations to reference these constants.

---

### 7. Correct EdgeCrafter Pose Keypoint Confidence (Issue 8)
In [edgecrafter/engine_pose.go](file:///E:/study-place/Davidche/2026/raven/raven-onnxruntime/vision/edgecrafter/engine_pose.go), instead of assigning `Score: 1.0`, we will use the bounding box score `Score: cand.score` as keypoint confidence.

---

### 8. Add Unit Tests and Fix Tests (Issue 6)
- Fix the existing failure in `vision/draw_test.go` by updating `logo.png` path to reference `../examples/test.png`.
- [NEW] Create [preprocess_test.go](file:///E:/study-place/Davidche/2026/raven/raven-onnxruntime/vision/preprocess_test.go) to test `CHWFromImage`.
- [NEW] Create [util_test.go](file:///E:/study-place/Davidche/2026/raven/raven-onnxruntime/vision/yolo26/util_test.go) to test NMS, IOU computation, and coordinate scaling.

---

## Verification Plan

### Automated Tests
We will verify changes by running unit tests under the `vision/` directory specifically to avoid long-running ONNX benchmarking:
```bash
go test -v ./vision/...
```
And then run `go test` on other individual packages to verify compilation.
