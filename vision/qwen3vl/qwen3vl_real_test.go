package qwen3vl_test

import (
	"context"
	"image"
	_ "image/png"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/DavidSche/raven-onnxruntime/vision/qwen3vl"
	"github.com/DavidSche/raven-onnxruntime/vision/vlm"
)

func repoRootForReal(t *testing.T) string {
	t.Helper()
	dir, err := os.Getwd()
	if err != nil {
		t.Fatal(err)
	}
	for {
		if _, err := os.Stat(filepath.Join(dir, "go.mod")); err == nil {
			return dir
		}
		parent := filepath.Dir(dir)
		if parent == dir {
			t.Fatal("go.mod not found")
		}
		dir = parent
	}
}

func envAbs(t *testing.T, name string) string {
	t.Helper()
	v := os.Getenv(name)
	if v == "" {
		t.Skipf("%s not set", name)
	}
	if !filepath.IsAbs(v) {
		if abs, err := filepath.Abs(v); err == nil {
			if _, err := os.Stat(abs); err == nil {
				return abs
			}
		}
		candidate := filepath.Join(repoRootForReal(t), v)
		if _, err := os.Stat(candidate); err == nil {
			return candidate
		}
		if abs, err := filepath.Abs(v); err == nil {
			return abs
		}
	}
	return v
}

func realQwenConfig(t *testing.T) qwen3vl.Config {
	t.Helper()
	cfg := qwen3vl.DefaultConfig()
	cfg.ModelDir = envAbs(t, "RAVEN_VLM_MODEL_DIR")
	cfg.OnnxRuntimeLibPath = envAbs(t, "RAVEN_ORT_LIB_PATH")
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

func TestRealModelQwen3VLThinWrapper(t *testing.T) {
	cfg := realQwenConfig(t)
	eng, err := qwen3vl.New(cfg)
	if err != nil {
		t.Fatalf("qwen3vl.New: %v", err)
	}
	defer func() {
		if err := eng.Destroy(); err != nil {
			t.Errorf("Destroy: %v", err)
		}
	}()
	info := eng.ExecutionInfo()
	t.Logf("execution info: %+v", info)
	mc := eng.ModelConfig()
	if mc == nil || mc.ModelType != "qwen3_vl" || mc.ImageTokenID != 151655 {
		t.Fatalf("unexpected ModelConfig: %+v", mc)
	}
	mi := eng.ModelInfo()
	if mi.ModelFamily == "" || mi.ImageTokenID != 151655 || mi.VocabSize == 0 {
		t.Fatalf("unexpected ModelInfo: %+v", mi)
	}
	// Text-only generic generation through the thin wrapper.
	res, err := eng.GenerateText(context.Background(), "Reply with the single word OK.", vlm.Request{MaxNewTokens: 8})
	if err != nil {
		t.Fatalf("GenerateText: %v", err)
	}
	if res == nil || len(res.TokenIDs) == 0 || res.Usage.GeneratedTokens == 0 {
		t.Fatalf("empty text generation: %+v", res)
	}
	t.Logf("text-only generation: text=%q tokens=%d finish=%s", res.Text, len(res.TokenIDs), res.FinishReason)

	// Image chat through the wrapper (vision path + chat template).
	imgPath := filepath.Join(repoRootForReal(t), "tools", "vlm_m1", "fixtures", "images", "square_1to1_1obj.png")
	f, err := os.Open(imgPath)
	if err != nil {
		t.Skipf("fixture image missing: %v", err)
	}
	defer func() { _ = f.Close() }()
	img, _, err := image.Decode(f)
	if err != nil {
		t.Fatalf("decode fixture: %v", err)
	}
	imgRes, err := eng.Chat(context.Background(), img, qwen3vl.ChatRequest{
		UserPrompt: "How many objects are in the image? Answer with a number.",
		Generation: vlm.Request{MaxNewTokens: 8},
	})
	if err != nil {
		t.Fatalf("Chat image: %v", err)
	}
	if imgRes == nil || imgRes.Usage.ImageTokens <= 0 || len(imgRes.TokenIDs) == 0 {
		t.Fatalf("empty image chat: %+v", imgRes)
	}
	if strings.TrimSpace(imgRes.Text) == "" {
		t.Logf("image chat returned empty text (allowed for some models): %+v", imgRes.Usage)
	}
}
