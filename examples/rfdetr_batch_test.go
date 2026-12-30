package examples

import (
	"fmt"
	"image"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"testing"

	"github.com/DavidSche/raven-onnxruntime/vision"
	"github.com/DavidSche/raven-onnxruntime/vision/rfdetr"
)

// ============================================================
// RF-DETR batch inference path regression test
// ============================================================
//
// Guards the PredictBatch contract against regressions that single-image
// tests cannot see:
//   - the batch-capability probe in NewDetEngine (a batch-2 probe Run that
//     detects exports which declare dynamic_axes but bake batch=1 into the
//     graph — e.g. v1.0.onnx starts with Split(axis=0, sizes=[1]) + Squeeze;
//     without the probe, PredictBatch crashes on such models instead of
//     falling back to sequential inference),
//   - preprocessBatch building the batch tensor (per-sample layout, paramsList
//     alignment with sample order),
//   - batch-output slicing (boxesData/logitsData stride math per sample),
//   - the `batchSize != len(imgs)` sanity check,
//   - postprocess being applied per sample with each sample's own
//     origW/origH (mixed-size batches).
//
// The invariant asserted is: PredictBatch([img1..imgN]) must produce, for
// every slot, the same detections as Predict(img_i) on the same image —
// same count, class, and box (within ±1px float noise), score within 1e-4.
// This holds whether the engine batches in a single Run or falls back to
// sequential inference; the test fails either way if a slot is wrong.
// The acceptance model v1.0.onnx is genuinely batch-dynamic (the raven-rfdetr
// exporter now traces via export mode / forward_export, no batch Split lock),
// so with it this test exercises the true single-Run batched path (batch=6
// over 300 queries/image). The engine's probe stays as a safety net: a
// third-party batch-locked model (declared dynamic_axes but baked batch=1)
// falls back to sequential inference and still satisfies this test.
//
// Assets live outside the repo (trained model + val split); the test skips
// when they are missing. Paths are shared with TestRFDETRMapRegression
// (RAVEN_RFDETR_MODEL / RAVEN_RFDETR_IMAGES / RAVEN_ORT_LIB_PATH).

// TestRFDETRDetBatchConsistency compares the batched path against per-image
// predictions on the same fixed val images, plus same-image slots and empty
// batches.
func TestRFDETRDetBatchConsistency(t *testing.T) {
	p := defaultRFDETRAccPaths()
	p.skipIfMissing(t)

	// DynamicBatch=true requests the batched path explicitly. For a
	// batch-locked model the engine's probe detects the lock and falls back to
	// sequential inference — which this test then verifies is still correct.
	// (If the probe regressed, PredictBatch would crash here and the test
	// would fail.)
	cfg := rfdetr.Config{
		OnnxRuntimeLibPath: p.libPath,
		ModelPath:          p.modelPath,
		ConfThreshold:      0.001, // hundreds of detections/image → thorough stride coverage
		IOUThreshold:       0.65,
		NumClasses:         1,
		MaxDetections:      300,
		DynamicBatch:       true,
		PreprocessConfig:   vision.DefaultImageNetPreprocessConfig(),
		// InputSize left 0: engine detects it from the ONNX (metadata
		// resolution fallback) — same as the mAP regression test.
	}
	engine, err := rfdetr.NewDetEngine(cfg)
	if err != nil {
		t.Fatalf("failed to create RF-DETR engine: %v", err)
	}
	defer engine.Destroy()

	imgs := loadRFDETRValImages(t, p.imageDir, 6)

	// Reference: per-image Predict.
	singles := make([][]rfdetr.DetResult, len(imgs))
	for i, img := range imgs {
		res, err := engine.Predict(img)
		if err != nil {
			t.Fatalf("predict image %d: %v", i, err)
		}
		singles[i] = res
	}

	// Batched path.
	batches, err := engine.PredictBatch(imgs)
	if err != nil {
		t.Fatalf("PredictBatch failed: %v", err)
	}
	if len(batches) != len(imgs) {
		t.Fatalf("batch result count = %d, want %d", len(batches), len(imgs))
	}

	totalMatched := 0
	totalDets := 0
	for i := range imgs {
		b := imgs[i].Bounds()
		for j, d := range batches[i] {
			totalDets++
			// Each slot's boxes must lie within that image's own dimensions
			// (catches paramsList misalignment across mixed-size batches).
			if d.Box.Min.X < 0 || d.Box.Min.Y < 0 || d.Box.Max.X > b.Dx() || d.Box.Max.Y > b.Dy() {
				t.Errorf("slot %d det#%d: box %v out of image bounds %v", i, j, d.Box, b)
			}
		}
		matched := compareRFDETRDetLists(t, fmt.Sprintf("slot %d", i), batches[i], singles[i])
		totalMatched += matched
		if matched != len(singles[i]) {
			t.Errorf("slot %d: matched %d/%d detections vs single-image Predict", i, matched, len(singles[i]))
		}
	}
	fmt.Printf("RF-DETR batch consistency: %d images, %d detections, %d matched batch==single\n", len(imgs), totalDets, totalMatched)

	// Same image in two slots must produce identical detections.
	same, err := engine.PredictBatch([]image.Image{imgs[0], imgs[0]})
	if err != nil {
		t.Fatalf("same-image PredictBatch failed: %v", err)
	}
	if len(same) != 2 {
		t.Fatalf("same-image batch result count = %d, want 2", len(same))
	}
	if n := compareRFDETRDetLists(t, "same-image slot 0 vs 1", same[0], same[1]); n != len(same[0]) {
		t.Errorf("same-image slots: matched %d/%d detections", n, len(same[0]))
	}

	// Empty batches → nil, nil (no session interaction).
	for _, empty := range [][]image.Image{nil, {}} {
		res, err := engine.PredictBatch(empty)
		if err != nil {
			t.Errorf("PredictBatch(empty=%v) returned error: %v", empty == nil, err)
		}
		if res != nil {
			t.Errorf("PredictBatch(empty=%v): expected nil, got %v", empty == nil, res)
		}
	}
}

// compareRFDETRDetLists asserts the two detection lists agree: same length,
// same class, box within ±1px, score within 1e-4 (float/batch-kernel noise).
// Returns the number of detections that matched.
func compareRFDETRDetLists(t *testing.T, label string, got, want []rfdetr.DetResult) int {
	t.Helper()
	if len(got) != len(want) {
		t.Errorf("%s: detection count mismatch: got %d, want %d", label, len(got), len(want))
		return 0
	}
	matched := 0
	for i := range got {
		g, w := got[i], want[i]
		ok := true
		if g.ClassID != w.ClassID {
			t.Errorf("%s det#%d: class mismatch: got %d, want %d", label, i, g.ClassID, w.ClassID)
			ok = false
		}
		if boxDiff(g.Box, w.Box) > 1 {
			t.Errorf("%s det#%d: box mismatch: got %v, want %v", label, i, g.Box, w.Box)
			ok = false
		}
		if d := absFloat(float64(g.Score - w.Score)); d > 1e-4 {
			t.Errorf("%s det#%d: score mismatch: got %.6f, want %.6f", label, i, g.Score, w.Score)
			ok = false
		}
		if ok {
			matched++
		}
	}
	return matched
}

// loadRFDETRValImages loads the first n sorted images from dir.
func loadRFDETRValImages(t *testing.T, dir string, n int) []image.Image {
	t.Helper()
	names, err := readDirImages(dir)
	if err != nil {
		t.Fatalf("read images dir %s: %v", dir, err)
	}
	if len(names) == 0 {
		t.Fatalf("no images found in %s", dir)
	}
	if n > len(names) {
		n = len(names)
	}
	imgs := make([]image.Image, 0, n)
	for _, name := range names[:n] {
		img, err := loadImage(filepath.Join(dir, name))
		if err != nil {
			t.Fatalf("load %s: %v", name, err)
		}
		imgs = append(imgs, img)
	}
	return imgs
}

// readDirImages returns the image filenames in dir, sorted.
func readDirImages(dir string) ([]string, error) {
	entries, err := os.ReadDir(dir)
	if err != nil {
		return nil, err
	}
	var names []string
	for _, e := range entries {
		ext := strings.ToLower(filepath.Ext(e.Name()))
		if ext == ".jpg" || ext == ".jpeg" || ext == ".png" || ext == ".bmp" || ext == ".webp" {
			names = append(names, e.Name())
		}
	}
	sort.Strings(names)
	return names, nil
}

// boxDiff sums the per-coordinate pixel differences of two rectangles.
func boxDiff(a, b image.Rectangle) int {
	return absInt(a.Min.X-b.Min.X) + absInt(a.Min.Y-b.Min.Y) +
		absInt(a.Max.X-b.Max.X) + absInt(a.Max.Y-b.Max.Y)
}

func absInt(x int) int {
	if x < 0 {
		return -x
	}
	return x
}

func absFloat(x float64) float64 {
	if x < 0 {
		return -x
	}
	return x
}
