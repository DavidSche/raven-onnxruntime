package wevisone

import (
	"context"
	"image"
	_ "image/jpeg"
	_ "image/png"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/DavidSche/raven-onnxruntime/vision/vlm"
)

const nativeDetectionPrompt = "Locate all the instances that match the following description: all objects."

func realWeVisOneConfig(t *testing.T) Config {
	t.Helper()
	modelDir := os.Getenv("RAVEN_VLM_MODEL_DIR")
	lib := os.Getenv("RAVEN_ORT_LIB_PATH")
	if modelDir == "" || lib == "" {
		t.Skip("RAVEN_VLM_MODEL_DIR or RAVEN_ORT_LIB_PATH not set")
	}
	cfg := DefaultConfig()
	if !filepath.IsAbs(modelDir) {
		candidate := filepath.Join(repoRoot(t), modelDir)
		if _, err := os.Stat(candidate); err == nil {
			modelDir = candidate
		} else if abs, err := filepath.Abs(modelDir); err == nil {
			modelDir = abs
		}
	}
	cfg.ModelDir = modelDir
	if !filepath.IsAbs(lib) {
		if abs, err := filepath.Abs(lib); err == nil {
			lib = abs
		}
	}
	cfg.OnnxRuntimeLibPath = lib
	if p := os.Getenv("RAVEN_VLM_POLICY"); p != "" {
		cfg.Policy = vlm.ExecutionPolicy(p)
	}
	if os.Getenv("RAVEN_VLM_SKIP_HASH") == "1" {
		cfg.SkipFileHashVerify = true
	}
	if v := os.Getenv("RAVEN_VLM_VARIANT"); v != "" {
		cfg.Variant = v
	}
	return cfg
}

func decodeFixture(t *testing.T, name string) image.Image {
	t.Helper()
	p := filepath.Join(repoRoot(t), "tools", "vlm_m1", "fixtures", "images", name)
	f, err := os.Open(p)
	if err != nil {
		t.Skipf("fixture unavailable: %v", err)
	}
	defer func() { _ = f.Close() }()
	img, _, err := image.Decode(f)
	if err != nil {
		t.Fatalf("decode %s: %v", p, err)
	}
	return img
}

func TestRealWeVisOneTaskLayer(t *testing.T) {
	cfg := realWeVisOneConfig(t)
	eng, err := NewWeVisOneEngine(cfg)
	if err != nil {
		t.Fatalf("NewWeVisOneEngine: %v", err)
	}
	defer func() {
		if err := eng.Destroy(); err != nil {
			t.Errorf("Destroy: %v", err)
		}
	}()
	if tasks := eng.VerifiedTasks(); len(tasks) == 0 {
		t.Fatal("manifest declares no verified tasks")
	}
	ctx := context.Background()
	// Detection task on the square fixture.
	det, err := eng.Detect(ctx, decodeFixture(t, "square_1to1_1obj.png"), TaskRequest{Query: "all objects", Generation: vlm.Request{MaxNewTokens: 64}})
	if err != nil {
		t.Fatalf("Detect: %v", err)
	}
	if det == nil || det.Raw == nil || det.Count == 0 || len(det.Items) != det.Count {
		t.Fatalf("Detect result=%+v", det)
	}
	if det.Items[0].Box[2] <= det.Items[0].Box[0] {
		t.Fatalf("Detect box invalid: %+v", det.Items[0])
	}
	// Segmentation task on the same fixture (official verified fixture).
	seg, err := eng.RunTask(ctx, decodeFixture(t, "square_1to1_1obj.png"), TaskSegmentation, TaskRequest{Query: "all objects", Generation: vlm.Request{MaxNewTokens: 64}})
	if err != nil {
		t.Fatalf("Segmentation: %v", err)
	}
	if seg == nil || seg.Count == 0 {
		t.Fatalf("Segmentation result=%+v", seg)
	}
	if !eng.MaskDecoderAvailable() {
		t.Fatal("manifest capabilities.mask_decoder is false; segmentation masks unavailable")
	}
	if info := eng.ExecutionInfo(); info.MaskProvider != "cpu" {
		t.Fatalf("ExecutionInfo.MaskProvider=%q want \"cpu\"", info.MaskProvider)
	}
	if len(seg.Masks) != len(seg.Items) || len(seg.Masks) == 0 {
		t.Fatalf("Segmentation masks=%d items=%d, want %d masks", len(seg.Masks), len(seg.Items), len(seg.Items))
	}
	for i, mask := range seg.Masks {
		if mask.Width != 384 || mask.Height != 384 || len(mask.Probabilities) != 384*384 {
			t.Fatalf("mask[%d] shape=%dx%d len=%d want 384x384", i, mask.Width, mask.Height, len(mask.Probabilities))
		}
		var above int
		for j, p := range mask.Probabilities {
			if math.IsNaN(float64(p)) || math.IsInf(float64(p), 0) || p < 0 || p > 1 {
				t.Fatalf("mask[%d] probability[%d]=%g invalid", i, j, p)
			}
			if p > 0.5 {
				above++
			}
		}
		if above == 0 {
			t.Fatalf("mask[%d] has no probability > 0.5", i)
		}
		for j := 0; j < 4; j++ {
			if math.Abs(mask.Box[j]-seg.Items[i].Box[j]) > 1e-9 {
				t.Fatalf("mask[%d] box=%v disagrees with item box=%v", i, mask.Box, seg.Items[i].Box)
			}
		}
		t.Logf("mask[%d] box=%v area>0.5=%d", i, mask.Box, above)
	}
	// OCR task on the Chinese OCR fixture.
	ocr, err := eng.OCR(ctx, decodeFixture(t, "ocr_chinese_512x256.png"), TaskRequest{Generation: vlm.Request{MaxNewTokens: 64}})
	if err != nil {
		t.Fatalf("OCR: %v", err)
	}
	if ocr == nil || ocr.Raw == nil {
		t.Fatalf("OCR result=%+v", ocr)
	}
	t.Logf("OCR raw=%q items=%+v", ocr.Raw.Text, ocr.Items)
	// Capability-style prompt through RunPrompt using the native WeVisOne
	// detection instruction (the model answers its native <ref>/<box> protocol;
	// the JSON PROMPT_V1 contract is evaluated separately by evalrunner).
	res, err := eng.RunPrompt(ctx, decodeFixture(t, "square_1to1_1obj.png"), nativeDetectionPrompt, vlm.Request{MaxNewTokens: 300})
	if err != nil {
		t.Fatalf("RunPrompt: %v", err)
	}
	if res == nil || len(res.TokenIDs) == 0 {
		t.Fatalf("RunPrompt empty result=%+v", res)
	}
	items := ParseTaskItems(res.Text)
	t.Logf("native prompt response=%q items=%+v", res.Text, items)
	if len(items) == 0 {
		t.Fatalf("native prompt produced no task items on square fixture: %q", res.Text)
	}
	// Unverified task (count_box) must be rejected explicitly.
	if _, err := eng.Count(ctx, decodeFixture(t, "square_1to1_1obj.png"), TaskRequest{Generation: vlm.Request{MaxNewTokens: 32}}); err == nil {
		t.Fatal("expected Count to be rejected when capabilities.tasks lacks count_box")
	} else if !strings.Contains(err.Error(), "not declared verified") {
		t.Fatalf("Count error=%v", err)
	}
}
