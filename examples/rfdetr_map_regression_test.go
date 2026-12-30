package examples

import (
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"testing"

	"github.com/DavidSche/raven-onnxruntime/vision"
	"github.com/DavidSche/raven-onnxruntime/vision/rfdetr"
)

// ============================================================
// RF-DETR mAP regression test (fixed GT, asserted thresholds)
// ============================================================
//
// Guards the rfdetr engine against regressions that are invisible to unit
// tests but tank accuracy end-to-end:
//   - input-size detection falling back to 640 for dynamic-shape exports
//     (Split-node failure / wrong resolution),
//   - preprocessing drift vs rf-detr's torchvision pipeline (borderline
//     confidence flips),
//   - ONNX export consistency.
//
// The ground truth is the FIXED d6_train_v1v2 val split (359 images, single
// class "person", YOLO-format labels) — the same set used in the
// rfdetr_gpu_accept acceptance report. Predictions are matched with the
// COCO-style IoU sweep [0.50:0.05:0.95] via ComputeMAP (PASCAL 11-point AP).
//
// Assets live outside the repo (trained model + val split); the test skips
// when they are missing. Override locations with:
//
//	RAVEN_RFDETR_MODEL     (default: ../raven-trainer/projects/rfdetr_gpu_accept/models/v1.0.onnx)
//	RAVEN_RFDETR_IMAGES    (default: ../raven-trainer/data/workspace/d6_train_v1v2/val/images)
//	RAVEN_RFDETR_LABELS    (default: ../raven-trainer/data/workspace/d6_train_v1v2/val/labels)
//	RAVEN_ORT_LIB_PATH     (shared: onnxruntime library)

// rfdetrAccPaths resolves model/images/labels defaults from env or workspace.
type rfdetrAccPaths struct {
	modelPath string
	imageDir  string
	labelDir  string
	libPath   string
}

func defaultRFDETRAccPaths() rfdetrAccPaths {
	// WorkspaceRoot() is the shared workspace root (sibling dirs include
	// raven-onnxruntime and raven-trainer) — raven-trainer is a direct child.
	trainer := filepath.Join(WorkspaceRoot(), "raven-trainer")
	return rfdetrAccPaths{
		modelPath: envOr("RAVEN_RFDETR_MODEL",
			filepath.Join(trainer, "projects", "rfdetr_gpu_accept", "models", "v1.0.onnx")),
		imageDir: envOr("RAVEN_RFDETR_IMAGES",
			filepath.Join(trainer, "data", "workspace", "d6_train_v1v2", "val", "images")),
		labelDir: envOr("RAVEN_RFDETR_LABELS",
			filepath.Join(trainer, "data", "workspace", "d6_train_v1v2", "val", "labels")),
		libPath: ExampleORTLibraryPath(),
	}
}

func envOr(key, def string) string {
	if v := os.Getenv(key); v != "" {
		return v
	}
	return def
}

func (p rfdetrAccPaths) skipIfMissing(t *testing.T) {
	t.Helper()
	for _, c := range []struct{ name, path string }{
		{"model", p.modelPath},
		{"images dir", p.imageDir},
		{"labels dir", p.labelDir},
		{"onnxruntime lib", p.libPath},
	} {
		if _, err := os.Stat(c.path); os.IsNotExist(err) {
			t.Skipf("rfdetr mAP regression: %s not found at %s. Set RAVEN_RFDETR_MODEL / RAVEN_RFDETR_IMAGES / RAVEN_RFDETR_LABELS / RAVEN_ORT_LIB_PATH to point at the trained model and val split.",
				c.name, c.path)
		}
	}
}

// yoloLabel represents one line of a YOLO-format label file
// (class cx cy w h, all normalized to [0,1]).
type yoloLabel struct {
	classID int
	cx, cy  float64
	w, h    float64
}

func parseYOLOLabels(path string) ([]yoloLabel, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var labels []yoloLabel
	for _, line := range strings.Split(string(data), "\n") {
		line = strings.TrimSpace(line)
		if line == "" {
			continue
		}
		parts := strings.Fields(line)
		if len(parts) < 5 {
			continue
		}
		vals := make([]float64, 5)
		ok := true
		for i := 0; i < 5; i++ {
			vals[i], err = strconv.ParseFloat(parts[i], 64)
			if err != nil {
				ok = false
				break
			}
		}
		if !ok {
			continue
		}
		labels = append(labels, yoloLabel{classID: int(vals[0]), cx: vals[1], cy: vals[2], w: vals[3], h: vals[4]})
	}
	return labels, nil
}

// yoloToXYXY converts a normalized YOLO box to pixel [x1,y1,x2,y2].
func yoloToXYXY(l yoloLabel, w, h int) BBox {
	x1 := (l.cx - l.w/2) * float64(w)
	y1 := (l.cy - l.h/2) * float64(h)
	x2 := (l.cx + l.w/2) * float64(w)
	y2 := (l.cy + l.h/2) * float64(h)
	return BBox{x1, y1, x2, y2}
}

// TestRFDETRMapRegression runs the rfdetr engine over the fixed val split and
// asserts mAP stays above the acceptance thresholds (measured baseline on
// v1.0.onnx / d6_train_v1v2 val: mAP50-95≈0.72, mAP50≈0.94 with 11-point AP).
func TestRFDETRMapRegression(t *testing.T) {
	p := defaultRFDETRAccPaths()
	p.skipIfMissing(t)

	cfg := rfdetr.Config{
		OnnxRuntimeLibPath: p.libPath,
		ModelPath:          p.modelPath,
		ConfThreshold:      0.001, // keep near-all detections; mAP sorts by score
		IOUThreshold:       0.65,
		NumClasses:         1,
		MaxDetections:      300,
		PreprocessConfig:   vision.DefaultImageNetPreprocessConfig(),
		// InputSize left 0: the engine detects it from the ONNX (metadata
		// resolution fallback for dynamic-shape exports) — a regression here
		// (e.g. falling back to 640) collapses mAP and fails this test.
	}
	engine, err := rfdetr.NewDetEngine(cfg)
	if err != nil {
		t.Fatalf("failed to create RF-DETR engine: %v", err)
	}
	defer engine.Destroy()

	entries, err := os.ReadDir(p.imageDir)
	if err != nil {
		t.Fatalf("read images dir: %v", err)
	}
	var names []string
	for _, e := range entries {
		ext := strings.ToLower(filepath.Ext(e.Name()))
		if ext == ".jpg" || ext == ".jpeg" || ext == ".png" || ext == ".bmp" || ext == ".webp" {
			names = append(names, e.Name())
		}
	}
	sort.Strings(names)
	if len(names) == 0 {
		t.Fatalf("no images found in %s", p.imageDir)
	}

	imageEvals := make([]ImageEval, 0, len(names))
	for i, name := range names {
		imgPath := filepath.Join(p.imageDir, name)
		img, err := loadImage(imgPath)
		if err != nil {
			t.Fatalf("load %s: %v", name, err)
		}
		b := img.Bounds()
		imgW, imgH := b.Dx(), b.Dy()

		// Ground truth from the fixed YOLO-format labels.
		labelPath := filepath.Join(p.labelDir, strings.TrimSuffix(name, filepath.Ext(name))+".txt")
		var gts []GroundTruth
		if labels, err := parseYOLOLabels(labelPath); err == nil {
			for _, l := range labels {
				gts = append(gts, GroundTruth{ClassID: l.classID, BBox: yoloToXYXY(l, imgW, imgH)})
			}
		}

		preds, err := engine.Predict(img)
		if err != nil {
			t.Fatalf("predict %s: %v", name, err)
		}
		dets := make([]Detection, len(preds))
		for j, r := range preds {
			dets[j] = Detection{ClassID: r.ClassID, Score: float64(r.Score), BBox: RectToBBox(r.Box)}
		}

		imageEvals = append(imageEvals, ImageEval{Predictions: dets, GroundTruths: gts})
		if (i+1)%100 == 0 {
			fmt.Printf("  processed %d/%d images\n", i+1, len(names))
		}
	}

	result := ComputeMAP(imageEvals, 1)
	PrintMAPReport("RF-DETR mAP regression (v1.0.onnx @ d6_train_v1v2 val)", result)

	// Assertion thresholds — generous margins below the measured baseline
	// (≈0.72 / 0.94) so small numeric noise (JPEG decoder, uint8 rounding)
	// never flakes, while the input-size/interpolation regressions (mAP drop
	// to ~0.3 or worse) still fail hard.
	const minMAP = 0.60
	const minMAP50 = 0.88
	if result.MAP < minMAP {
		t.Errorf("mAP50-95 = %.4f < %.2f — engine regression (input size? preprocessing? model?)", result.MAP, minMAP)
	}
	if result.MAP50 < minMAP50 {
		t.Errorf("mAP50 = %.4f < %.2f — engine regression (input size? preprocessing? model?)", result.MAP50, minMAP50)
	}
}
