package vlm_test

import (
	"context"
	"encoding/json"
	"errors"
	"image"
	_ "image/png"
	"math"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/DavidSche/raven-onnxruntime/vision/vlm"
	"github.com/DavidSche/raven-onnxruntime/vision/wevisone"
)

type m1Expected struct {
	GeneratedTokenIDs   []int        `json:"generated_token_ids"`
	GeneratedTokenCount int          `json:"generated_token_count"`
	GeneratedText       string       `json:"generated_text"`
	ParseSegBoxes       [][4]float64 `json:"parse_seg_boxes"`
	ParseSegBoxCount    int          `json:"parse_seg_box_count"`
	TaskBoxes           [][4]float64 `json:"task_boxes"`
	TaskBoxCount        int          `json:"task_box_count"`
	ReachedEOS          bool         `json:"reached_eos"`
	TruncatedAtMax      bool         `json:"truncated_at_max_new_tokens"`
	ObjTokenPositions   []int        `json:"obj_token_positions"`
	ObjTokenCount       int          `json:"obj_token_count"`
	CoordinateTokenIDs  []int        `json:"coordinate_token_ids"`
	CoordinateCount     int          `json:"coordinate_token_count"`
	ResponseSyntaxOK    bool         `json:"response_syntax_ok"`
	HfGenerateSeconds   float64      `json:"hf_generate_seconds"`
}

type m1Case struct {
	ID     string `json:"id"`
	Kind   string `json:"kind"`
	Task   string `json:"task"`
	Query  string `json:"query"`
	Prompt string `json:"prompt"`
	Chat   string `json:"chat_text"`
	Image  struct {
		File string `json:"file"`
	} `json:"image"`
	ObjTokenIndex            int        `json:"obj_token_index"`
	ObjInputTokenID          int        `json:"obj_input_token_id"`
	ExpectedObjHiddenSHA256  string     `json:"expected_obj_hidden_sha256"`
	VisionImageFeatureSHA256 string     `json:"vision_image_features_sha256"`
	GoldenFile               string     `json:"golden_file"`
	GoldenSHA256             string     `json:"golden_sha256"`
	Expected                 m1Expected `json:"expected"`
}

type m1Golden struct {
	TokenizerIDs struct {
		CoordTokenMinID int `json:"coord_token_min_id"`
		CoordTokenMaxID int `json:"coord_token_max_id"`
		ObjTokenID      int `json:"obj_token_id"`
		ImageTokenID    int `json:"image_token_id"`
	} `json:"tokenizer_ids"`
	Cases []m1Case `json:"cases"`
}

func repoRoot(t *testing.T) string {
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

func envOrSkip(t *testing.T, name string) string {
	t.Helper()
	v := os.Getenv(name)
	if v == "" {
		t.Skipf("%s not set", name)
	}
	if !filepath.IsAbs(v) {
		if _, err := os.Stat(v); err == nil {
			abs, err := filepath.Abs(v)
			if err == nil {
				return abs
			}
		}
		candidate := filepath.Join(repoRoot(t), v)
		if _, err := os.Stat(candidate); err == nil {
			return candidate
		}
		if abs, err := filepath.Abs(v); err == nil {
			return abs
		}
	}
	return v
}

func loadM1Golden(t *testing.T) m1Golden {
	t.Helper()
	p := filepath.Join(repoRoot(t), "tools", "vlm_m1", "fixtures", "m1_golden.json")
	b, err := os.ReadFile(p)
	if errors.Is(err, os.ErrNotExist) {
		t.Skipf("fixture missing: %s", p)
	}
	if err != nil {
		t.Fatalf("read m1 golden: %v", err)
	}
	var g m1Golden
	if err := json.Unmarshal(b, &g); err != nil {
		t.Fatalf("parse m1 golden: %v", err)
	}
	return g
}

func goldenCaseByID(t *testing.T, g m1Golden, id string) m1Case {
	t.Helper()
	for _, c := range g.Cases {
		if c.ID == id {
			return c
		}
	}
	t.Fatalf("golden case %q not found", id)
	return m1Case{}
}

func loadFixtureImage(t *testing.T, rel string) image.Image {
	t.Helper()
	p := filepath.Join(repoRoot(t), "tools", "vlm_m1", "fixtures", rel)
	f, err := os.Open(p)
	if err != nil {
		t.Fatalf("open image %s: %v", p, err)
	}
	defer func() { _ = f.Close() }()
	img, _, err := image.Decode(f)
	if err != nil {
		t.Fatalf("decode image %s: %v", p, err)
	}
	return img
}

func realModelConfig(t *testing.T) vlm.Config {
	t.Helper()
	cfg := vlm.DefaultConfig()
	cfg.ModelDir = envOrSkip(t, "RAVEN_VLM_MODEL_DIR")
	lib := os.Getenv("RAVEN_ORT_LIB_PATH")
	if lib == "" {
		t.Skip("RAVEN_ORT_LIB_PATH not set")
	}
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
	if os.Getenv("RAVEN_VLM_ALLOW_UNVERIFIED") == "1" {
		cfg.AllowUnverified = true
	}
	if raw := os.Getenv("RAVEN_VLM_MASK_THREADS"); raw != "" {
		n, err := strconv.Atoi(raw)
		if err != nil || n < 0 {
			t.Fatalf("RAVEN_VLM_MASK_THREADS=%q must be a non-negative integer", raw)
		}
		cfg.MaskDecodeThreads = n
	}
	if p := os.Getenv("RAVEN_VLM_MASK_PROVIDER"); p != "" {
		cfg.MaskDecodeProvider = p
	}
	return cfg
}

func sameInts(a, b []int) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

func sameBoxes(a, b [][4]float64) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

func boxesWithin(a, b [][4]float64, tol float64) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		for j := 0; j < 4; j++ {
			if math.Abs(a[i][j]-b[i][j]) > tol {
				return false
			}
		}
	}
	return true
}

// fp16TokensClose accepts only coordinate tokens that differ by at most maxDelta;
// every structural/text token must match exactly. GPU FP16 accumulations can
// shift a quantized coordinate bin by one token while preserving IoU > 0.99.
func fp16TokensClose(got, want []int, coordMin, coordMax, maxDelta int) bool {
	if len(got) != len(want) {
		return false
	}
	for i := range got {
		if got[i] == want[i] {
			continue
		}
		if got[i] < coordMin || got[i] > coordMax || want[i] < coordMin || want[i] > coordMax {
			return false
		}
		d := got[i] - want[i]
		if d < 0 {
			d = -d
		}
		if d > maxDelta {
			return false
		}
	}
	return true
}

func responseSyntaxOK(text string) bool {
	return strings.Contains(text, "<ref>") && strings.Contains(text, "</ref>") &&
		strings.Contains(text, "<box>") && strings.Contains(text, "</box>") &&
		strings.HasSuffix(text, "<|im_end|>")
}

func checkExecutionInfo(t *testing.T, info vlm.ExecutionInfo, cfg vlm.Config) {
	t.Helper()
	version, versionErr := strconv.Atoi(info.GraphContractVersion)
	if info.ORTReportedVersion == "" || info.ModelArtifactID == "" || versionErr != nil || !vlm.IsSupportedGraphContractVersion(version) {
		t.Fatalf("incomplete ExecutionInfo: %+v", info)
	}
	if info.MaskProvider != "" && info.MaskProvider != "cpu" {
		t.Fatalf("mask decoder must be CPU-only, ExecutionInfo.MaskProvider=%q", info.MaskProvider)
	}
	policy := cfg.Policy
	if policy == "" {
		policy = vlm.ExecutionAuto
	}
	if info.Policy != policy {
		t.Fatalf("ExecutionInfo.Policy=%q want %q", info.Policy, policy)
	}
	switch policy {
	case vlm.ExecutionRequireGPU:
		if info.Provider != "cuda" || !info.CUDAInitialized || !info.StrictEP || info.FallbackReason != "" {
			t.Fatalf("require_gpu must run strictly on CUDA, info=%+v", info)
		}
		if info.VisionProvider != "cuda" || info.DecoderProvider != "cuda" {
			t.Fatalf("require_gpu provider breakdown=%+v", info)
		}
		wantEmbed := "cuda"
		if !cfg.EmbedOnGPU {
			wantEmbed = "cpu"
		}
		if info.EmbedProvider != wantEmbed {
			t.Fatalf("EmbedProvider=%q want %q", info.EmbedProvider, wantEmbed)
		}
	case vlm.ExecutionCPUOnly:
		if info.Provider != "cpu" || info.CUDAInitialized || info.StrictEP || info.FallbackReason != "" {
			t.Fatalf("cpu_only info=%+v", info)
		}
	case vlm.ExecutionAuto:
		switch info.Provider {
		case "cuda":
			if !info.CUDAInitialized || !info.StrictEP || info.FallbackReason != "" {
				t.Fatalf("auto/cuda info=%+v", info)
			}
		case "cpu":
			if info.CUDAInitialized || info.StrictEP || info.FallbackReason == "" {
				t.Fatalf("auto CPU fallback must record FallbackReason, info=%+v", info)
			}
		default:
			t.Fatalf("auto unknown provider=%+v", info)
		}
	}
}

func TestRealModelGoldenGenerate(t *testing.T) {
	cfg := realModelConfig(t)
	engine, err := vlm.New(cfg)
	if err != nil {
		t.Fatalf("vlm.New: %v", err)
	}
	destroyed := false
	defer func() {
		if !destroyed {
			if err := engine.Destroy(); err != nil {
				t.Errorf("Destroy: %v", err)
			}
		}
	}()
	info := engine.ExecutionInfo()
	t.Logf("execution info: %+v", info)
	checkExecutionInfo(t, info, cfg)
	g := loadM1Golden(t)

	// Pre-cancelled context must stop before vision/prefill and report
	// FinishCancelled without fabricating tokens.
	t.Run("cancelled_before_prefill", func(t *testing.T) {
		c := g.Cases[0]
		ctx, cancel := context.WithCancel(context.Background())
		cancel()
		res, err := engine.Generate(ctx, loadFixtureImage(t, c.Image.File), vlm.Request{Prompt: c.Chat, MaxNewTokens: 8})
		if err != nil {
			t.Fatalf("Generate cancelled: %v", err)
		}
		if res.FinishReason != vlm.FinishCancelled || len(res.TokenIDs) != 0 || res.Usage.GeneratedTokens != 0 {
			t.Fatalf("cancelled result=%+v", res)
		}
		if res.Usage.PromptTokens <= 0 || res.Usage.ImageTokens <= 0 || res.Usage.PrefillDuration != 0 || res.Usage.DecodeDuration != 0 {
			t.Fatalf("cancelled usage=%+v", res.Usage)
		}
	})

	// Cancellation during generation must finish with FinishCancelled and
	// return only tokens actually produced up to the cancellation boundary.
	t.Run("cancelled_during_generate", func(t *testing.T) {
		c := g.Cases[0]
		ctx, cancel := context.WithTimeout(context.Background(), 15*time.Millisecond)
		defer cancel()
		res, err := engine.Generate(ctx, loadFixtureImage(t, c.Image.File), vlm.Request{Prompt: c.Chat, MaxNewTokens: 96})
		if err != nil {
			t.Fatalf("Generate timed out: %v", err)
		}
		if res.FinishReason != vlm.FinishCancelled {
			t.Fatalf("FinishReason=%q want %q", res.FinishReason, vlm.FinishCancelled)
		}
		if res.Usage.GeneratedTokens != len(res.TokenIDs) || len(res.TokenIDs) >= 96 {
			t.Fatalf("cancelled tokens=%d usage=%+v", len(res.TokenIDs), res.Usage)
		}
		if res.Usage.PromptTokens <= 0 || res.Usage.ImageTokens <= 0 {
			t.Fatalf("cancelled usage=%+v", res.Usage)
		}
		if len(res.TokenIDs) > 0 && res.Usage.DecodeDuration <= 0 {
			t.Fatalf("decode tokens produced but DecodeDuration=%v", res.Usage.DecodeDuration)
		}
		t.Logf("cancelled tokens=%d prefill=%v decode=%v", len(res.TokenIDs), res.Usage.PrefillDuration, res.Usage.DecodeDuration)

		// The cancelled request must release its KV/session state cleanly: a
		// subsequent request on the same engine must complete normally.
		res2, err := engine.Generate(context.Background(), loadFixtureImage(t, c.Image.File), vlm.Request{Prompt: c.Chat, MaxNewTokens: 32})
		if err != nil {
			t.Fatalf("Generate after cancellation: %v", err)
		}
		if res2.FinishReason != vlm.FinishStop || len(res2.TokenIDs) == 0 {
			t.Fatalf("post-cancel request finish=%q tokens=%d", res2.FinishReason, len(res2.TokenIDs))
		}
	})

	// The real tokenizer must surface the <|video_pad|> token id, and the
	// engine must reject it against manifest capabilities.video=false before
	// any vision/prefill work runs.
	t.Run("video_prompt_rejected", func(t *testing.T) {
		res, err := engine.Generate(context.Background(), nil, vlm.Request{Prompt: "<|video_pad|> describe", MaxNewTokens: 1})
		if err == nil || !strings.Contains(err.Error(), "capabilities.video=false") || !strings.Contains(err.Error(), "video token id 151656") {
			t.Fatalf("video prompt error=%v", err)
		}
		if res != nil {
			t.Fatalf("video prompt returned result=%+v want nil", res)
		}
	})

	only := os.Getenv("RAVEN_VLM_ONLY_CASE")
	for _, c := range g.Cases {
		c := c
		if only != "" && c.ID != only {
			continue
		}
		if c.ID == "obj_capture_square" {
			t.Run(c.ID, func(t *testing.T) {
				idx := strings.Index(c.Chat, "<OBJ>")
				if idx < 0 {
					t.Fatal("fixture chat missing <OBJ>")
				}
				prefix := c.Chat[:idx+len("<OBJ>")]
				res, err := engine.Generate(context.Background(), loadFixtureImage(t, c.Image.File), vlm.Request{
					Prompt:              prefix,
					MaxNewTokens:        1,
					CollectObjectHidden: true,
				})
				if err != nil {
					t.Fatalf("Generate <OBJ> capture: %v", err)
				}
				if len(res.ObjectHiddens) != 1 {
					t.Fatalf("ObjectHiddens len=%d want 1 (finish=%s)", len(res.ObjectHiddens), res.FinishReason)
				}
				oh := res.ObjectHiddens[0]
				if oh.TokenIndex != c.ObjTokenIndex {
					t.Fatalf("ObjectHidden.TokenIndex=%d want %d", oh.TokenIndex, c.ObjTokenIndex)
				}
				if len(oh.Hidden) != 2048 {
					t.Fatalf("ObjectHidden.Hidden len=%d want 2048", len(oh.Hidden))
				}
				for i, v := range oh.Hidden {
					if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
						t.Fatalf("ObjectHidden.Hidden[%d] non-finite: %v", i, v)
					}
				}
				gotHash := sha256Hex(float32RawLE(oh.Hidden))
				t.Logf("obj_capture hidden sha256(go,tobytes-le)=%s", gotHash)

				npzPath := goldenNPZPath(t, c.GoldenFile)
				if npzPath == "" {
					t.Skipf("golden npz %q not present; hash=%s", c.GoldenFile, gotHash)
				}
				npzBytes, err := os.ReadFile(npzPath)
				if err != nil {
					t.Fatalf("read golden npz: %v", err)
				}
				if got := sha256Hex(npzBytes); got != c.GoldenSHA256 {
					t.Fatalf("golden npz file sha256=%s want %s", got, c.GoldenSHA256)
				}
				npz := loadGoldenNPZ(t, npzPath)
				hiddenRef, ok := npz["obj_pre_norm_hidden"]
				if !ok {
					t.Fatal("golden npz missing obj_pre_norm_hidden")
				}
				// expected_obj_hidden_sha256 is sha256(ndarray.tobytes()) of
				// little-endian float32, NOT sha256 of the .npy/.npz file.
				if got := sha256Hex(hiddenRef.Raw); got != c.ExpectedObjHiddenSHA256 {
					t.Fatalf("golden obj_pre_norm_hidden tobytes sha256=%s want %s", got, c.ExpectedObjHiddenSHA256)
				}
				vfRef, ok := npz["vision_image_features"]
				if !ok {
					t.Fatal("golden npz missing vision_image_features")
				}
				if got := sha256Hex(vfRef.Raw); got != c.VisionImageFeatureSHA256 {
					t.Fatalf("golden vision_image_features tobytes sha256=%s want %s", got, c.VisionImageFeatureSHA256)
				}
				if info.ActivationDType == "float16" {
					// M4 FP16 L3 hidden budget (tools/vlm_m1/_common.py FP16_THRESHOLDS).
					compareGoldenTensor(t, "obj_pre_norm_hidden", oh.Hidden, hiddenRef.Data,
						0.8, 0.01, 0.005, 0.2, 0.002, 0.9999)
				} else {
					compareGoldenTensor(t, "obj_pre_norm_hidden", oh.Hidden, hiddenRef.Data,
						5e-4, 1e-4, 1e-4, 5e-5, 2e-5, 0.99999)
				}
			})
			continue
		}
		if len(c.Expected.GeneratedTokenIDs) == 0 {
			continue
		}
		t.Run(c.ID, func(t *testing.T) {
			img := loadFixtureImage(t, c.Image.File)
			req := vlm.Request{Prompt: c.Chat, MaxNewTokens: 96}
			res, err := engine.Generate(context.Background(), img, req)
			if err != nil {
				t.Fatalf("Generate: %v", err)
			}
			exp := c.Expected
			if len(res.TokenIDs) != exp.GeneratedTokenCount {
				t.Fatalf("generated token count=%d want %d", len(res.TokenIDs), exp.GeneratedTokenCount)
			}
			fp16 := info.ActivationDType == "float16"
			if fp16 {
				if !fp16TokensClose(res.TokenIDs, exp.GeneratedTokenIDs,
					g.TokenizerIDs.CoordTokenMinID, g.TokenizerIDs.CoordTokenMaxID, 2) {
					t.Fatalf("fp16 token ids mismatch beyond coordinate tolerance:\n got len=%d %v\nwant len=%d %v",
						len(res.TokenIDs), res.TokenIDs, len(exp.GeneratedTokenIDs), exp.GeneratedTokenIDs)
				}
				if res.Text != exp.GeneratedText {
					t.Logf("fp16 text differs in coordinate digits: got %q want %q", res.Text, exp.GeneratedText)
				}
			} else {
				if !sameInts(res.TokenIDs, exp.GeneratedTokenIDs) {
					t.Fatalf("token ids mismatch:\n got len=%d %v\nwant len=%d %v",
						len(res.TokenIDs), res.TokenIDs, len(exp.GeneratedTokenIDs), exp.GeneratedTokenIDs)
				}
				if res.Text != exp.GeneratedText {
					t.Fatalf("text mismatch:\n got %q\nwant %q", res.Text, exp.GeneratedText)
				}
			}
			wantFinish := vlm.FinishStop
			if exp.TruncatedAtMax {
				wantFinish = vlm.FinishMaxTokens
			}
			if !exp.ReachedEOS && !exp.TruncatedAtMax {
				t.Fatalf("fixture %s has neither reached_eos nor truncated_at_max_new_tokens", c.ID)
			}
			if res.FinishReason != wantFinish {
				t.Fatalf("FinishReason=%q want %q", res.FinishReason, wantFinish)
			}
			if res.Usage.PromptTokens <= 0 || res.Usage.ImageTokens <= 0 || res.Usage.GeneratedTokens != exp.GeneratedTokenCount {
				t.Fatalf("unexpected usage: %+v", res.Usage)
			}
			if res.Usage.GeneratedTokens != len(res.TokenIDs) {
				t.Fatalf("Usage.GeneratedTokens=%d len(TokenIDs)=%d", res.Usage.GeneratedTokens, len(res.TokenIDs))
			}
			if res.Usage.PrefillDuration <= 0 || (res.Usage.GeneratedTokens > 1 && res.Usage.DecodeDuration <= 0) {
				t.Fatalf("missing phase timings in usage: %+v", res.Usage)
			}

			gotObjPos := wevisone.FindTokenPositions(res.TokenIDs, g.TokenizerIDs.ObjTokenID)
			if len(gotObjPos) != exp.ObjTokenCount || !sameInts(gotObjPos, exp.ObjTokenPositions) {
				t.Fatalf("obj positions=%v count=%d want %v count=%d", gotObjPos, len(gotObjPos), exp.ObjTokenPositions, exp.ObjTokenCount)
			}
			gotCoords := make([]int, 0, exp.CoordinateCount)
			for _, id := range res.TokenIDs {
				if id >= g.TokenizerIDs.CoordTokenMinID && id <= g.TokenizerIDs.CoordTokenMaxID {
					gotCoords = append(gotCoords, id)
				}
			}
			if len(gotCoords) != exp.CoordinateCount || (!fp16 && !sameInts(gotCoords, exp.CoordinateTokenIDs)) {
				t.Fatalf("coordinate tokens=%v count=%d want %v count=%d", gotCoords, len(gotCoords), exp.CoordinateTokenIDs, exp.CoordinateCount)
			}
			gotSeg := wevisone.ParseSegBoxes(res.Text)
			if len(gotSeg) != exp.ParseSegBoxCount || (!fp16 && !sameBoxes(gotSeg, exp.ParseSegBoxes)) {
				t.Fatalf("ParseSegBoxes=%v count=%d want %v count=%d", gotSeg, len(gotSeg), exp.ParseSegBoxes, exp.ParseSegBoxCount)
			}
			gotTask := wevisone.ParseBoxes(res.Text)
			if len(gotTask) != exp.TaskBoxCount || (!fp16 && !sameBoxes(gotTask, exp.TaskBoxes)) {
				t.Fatalf("ParseBoxes=%v count=%d want %v count=%d", gotTask, len(gotTask), exp.TaskBoxes, exp.TaskBoxCount)
			}
			if fp16 && !boxesWithin(gotTask, exp.TaskBoxes, 0.005) {
				t.Fatalf("fp16 ParseBoxes diverged beyond 0.005: got %v want %v", gotTask, exp.TaskBoxes)
			}
			if responseSyntaxOK(res.Text) != exp.ResponseSyntaxOK {
				t.Fatalf("response syntax ok=%v want %v for %q", responseSyntaxOK(res.Text), exp.ResponseSyntaxOK, res.Text)
			}
			t.Logf("ok tokens=%d prompt=%d image=%d prefill=%v decode=%v finish=%s",
				len(res.TokenIDs), res.Usage.PromptTokens, res.Usage.ImageTokens,
				res.Usage.PrefillDuration, res.Usage.DecodeDuration, res.FinishReason)
		})
	}

	// Real-engine lifecycle: Destroy is idempotent and post-destroy Generate
	// returns ErrEngineDestroyed; ExecutionInfo remains readable.
	if only == "" || only == "cancelled_before_prefill" {
		if err := engine.Destroy(); err != nil {
			t.Fatalf("Destroy: %v", err)
		}
		destroyed = true
		if err := engine.Destroy(); err != nil {
			t.Fatalf("second Destroy: %v", err)
		}
		if _, err := engine.Generate(context.Background(), nil, vlm.Request{Prompt: "x"}); !errors.Is(err, vlm.ErrEngineDestroyed) {
			t.Fatalf("Generate after Destroy error=%v want ErrEngineDestroyed", err)
		}
		if got := engine.ExecutionInfo(); got.Provider != info.Provider {
			t.Fatalf("ExecutionInfo after Destroy changed: %+v", got)
		}
	}
}

func TestRealModelExecutionPolicies(t *testing.T) {
	base := realModelConfig(t)
	missingCUDA := filepath.Join(t.TempDir(), "missing_cuda_provider.dll")

	t.Run("require_gpu_missing_cuda_fails_without_fallback", func(t *testing.T) {
		cfg := base
		cfg.Policy = vlm.ExecutionRequireGPU
		cfg.CUDAProviderLibPath = missingCUDA
		engine, err := vlm.New(cfg)
		if err == nil {
			_ = engine.Destroy()
			t.Fatal("require_gpu unexpectedly succeeded with missing CUDA provider library")
		}
		if !strings.Contains(err.Error(), "require_gpu") || !strings.Contains(err.Error(), "CUDA provider library") {
			t.Fatalf("require_gpu error=%v does not explain CUDA failure", err)
		}
	})

	t.Run("auto_missing_cuda_falls_back_with_reason", func(t *testing.T) {
		cfg := base
		cfg.Policy = vlm.ExecutionAuto
		cfg.CUDAProviderLibPath = missingCUDA
		engine, err := vlm.New(cfg)
		if err != nil {
			t.Fatalf("auto fallback New: %v", err)
		}
		info := engine.ExecutionInfo()
		if info.Policy != vlm.ExecutionAuto || info.Provider != "cpu" || info.CUDAInitialized || info.StrictEP {
			t.Fatalf("auto fallback info=%+v", info)
		}
		if !strings.Contains(info.FallbackReason, "CUDA provider library") || !strings.Contains(info.FallbackReason, "missing_cuda_provider.dll") {
			t.Fatalf("FallbackReason=%q", info.FallbackReason)
		}
		if info.VisionProvider != "cpu" || info.EmbedProvider != "cpu" || info.DecoderProvider != "cpu" {
			t.Fatalf("auto fallback providers=%+v", info)
		}
		if err := engine.Destroy(); err != nil {
			t.Fatalf("Destroy: %v", err)
		}
		if err := engine.Destroy(); err != nil {
			t.Fatalf("second Destroy: %v", err)
		}
		if _, err := engine.Generate(context.Background(), nil, vlm.Request{Prompt: "x"}); !errors.Is(err, vlm.ErrEngineDestroyed) {
			t.Fatalf("Generate after Destroy error=%v", err)
		}
	})

	t.Run("cpu_only_never_loads_cuda_provider", func(t *testing.T) {
		cfg := base
		cfg.Policy = vlm.ExecutionCPUOnly
		cfg.Variant = "fp16"
		// A missing CUDA provider path proves CPUOnly never attempts to load
		// or register a GPU execution provider library.
		cfg.CUDAProviderLibPath = missingCUDA
		engine, err := vlm.New(cfg)
		if err != nil {
			t.Fatalf("cpu_only New: %v", err)
		}
		defer func() { _ = engine.Destroy() }()
		info := engine.ExecutionInfo()
		if info.Policy != vlm.ExecutionCPUOnly || info.Provider != "cpu" || info.CUDAInitialized || info.StrictEP || info.FallbackReason != "" {
			t.Fatalf("cpu_only info=%+v", info)
		}
		if info.VisionProvider != "cpu" || info.EmbedProvider != "cpu" || info.DecoderProvider != "cpu" {
			t.Fatalf("cpu_only providers=%+v", info)
		}
		if info.Variant != "fp16" || info.ActivationDType != "float16" {
			t.Fatalf("cpu_only fp16 variant info=%+v", info)
		}
		// Gated end-to-end CPU-only FP16 inference: CPU-only is a declared
		// verified execution provider for the fp16 variant in the manifest.
		g := loadM1Golden(t)
		c := goldenCaseByID(t, g, "blank_empty_320x192")
		start := time.Now()
		res, err := engine.Generate(context.Background(), loadFixtureImage(t, c.Image.File), vlm.Request{Prompt: c.Chat, MaxNewTokens: 96})
		if err != nil {
			t.Fatalf("cpu_only fp16 Generate: %v", err)
		}
		if res.FinishReason != vlm.FinishStop || len(res.TokenIDs) != c.Expected.GeneratedTokenCount {
			t.Fatalf("cpu_only fp16 finish=%q tokens=%d want %d", res.FinishReason, len(res.TokenIDs), c.Expected.GeneratedTokenCount)
		}
		if !fp16TokensClose(res.TokenIDs, c.Expected.GeneratedTokenIDs,
			g.TokenizerIDs.CoordTokenMinID, g.TokenizerIDs.CoordTokenMaxID, 2) {
			t.Fatalf("cpu_only fp16 tokens mismatch:\n got %v\nwant %v", res.TokenIDs, c.Expected.GeneratedTokenIDs)
		}
		if res.Usage.PromptTokens <= 0 || res.Usage.ImageTokens <= 0 || res.Usage.PrefillDuration <= 0 {
			t.Fatalf("cpu_only fp16 usage=%+v", res.Usage)
		}
		t.Logf("cpu_only fp16 ok tokens=%d prefill=%v decode=%v wall=%v", len(res.TokenIDs), res.Usage.PrefillDuration, res.Usage.DecodeDuration, time.Since(start))
	})

	t.Run("require_gpu_cuda_engine_strict", func(t *testing.T) {
		cfg := base
		cfg.Policy = vlm.ExecutionRequireGPU
		engine, err := vlm.New(cfg)
		if err != nil {
			t.Fatalf("require_gpu New: %v", err)
		}
		defer func() { _ = engine.Destroy() }()
		checkExecutionInfo(t, engine.ExecutionInfo(), cfg)
		t.Logf("require_gpu execution info: %+v", engine.ExecutionInfo())
	})
}

func TestRealModelVariantSwitchFP32FP16(t *testing.T) {
	base := realModelConfig(t)
	g := loadM1Golden(t)
	c := goldenCaseByID(t, g, "blank_empty_320x192")
	img := loadFixtureImage(t, c.Image.File)

	variants := []struct {
		variant string
		dtype   string
		fp16    bool
	}{
		{"fp32", "float32", false},
		{"fp16", "float16", true},
	}
	for _, tc := range variants {
		t.Run(tc.variant, func(t *testing.T) {
			cfg := base
			cfg.Variant = tc.variant
			engine, err := vlm.New(cfg)
			if err != nil {
				t.Fatalf("vlm.New(%s): %v", tc.variant, err)
			}
			destroyed := false
			defer func() {
				if !destroyed {
					_ = engine.Destroy()
				}
			}()
			info := engine.ExecutionInfo()
			if info.Variant != tc.variant || info.ActivationDType != tc.dtype {
				t.Fatalf("variant info=%+v want variant=%s dtype=%s", info, tc.variant, tc.dtype)
			}
			mi := engine.ModelInfo()
			if mi.Variant != tc.variant || mi.ActivationDType != tc.dtype {
				t.Fatalf("ModelInfo variant=%s dtype=%s want %s/%s", mi.Variant, mi.ActivationDType, tc.variant, tc.dtype)
			}
			res, err := engine.Generate(context.Background(), img, vlm.Request{Prompt: c.Chat, MaxNewTokens: 96})
			if err != nil {
				t.Fatalf("Generate(%s): %v", tc.variant, err)
			}
			if len(res.TokenIDs) != c.Expected.GeneratedTokenCount || res.FinishReason != vlm.FinishStop {
				t.Fatalf("%s tokens=%d finish=%q want %d/stop", tc.variant, len(res.TokenIDs), res.FinishReason, c.Expected.GeneratedTokenCount)
			}
			if tc.fp16 {
				if !fp16TokensClose(res.TokenIDs, c.Expected.GeneratedTokenIDs,
					g.TokenizerIDs.CoordTokenMinID, g.TokenizerIDs.CoordTokenMaxID, 2) {
					t.Fatalf("%s token mismatch:\n got %v\nwant %v", tc.variant, res.TokenIDs, c.Expected.GeneratedTokenIDs)
				}
			} else if !sameInts(res.TokenIDs, c.Expected.GeneratedTokenIDs) {
				t.Fatalf("%s token mismatch:\n got %v\nwant %v", tc.variant, res.TokenIDs, c.Expected.GeneratedTokenIDs)
			}
			if err := engine.Destroy(); err != nil {
				t.Fatalf("%s Destroy: %v", tc.variant, err)
			}
			destroyed = true
			t.Logf("%s ok provider=%s tokens=%d prefill=%v decode=%v",
				tc.variant, info.Provider, len(res.TokenIDs), res.Usage.PrefillDuration, res.Usage.DecodeDuration)
		})
	}
}

func TestRealModelErrorContract(t *testing.T) {
	cfg := realModelConfig(t)
	engine, err := vlm.New(cfg)
	if err != nil {
		t.Fatalf("vlm.New: %v", err)
	}
	defer func() { _ = engine.Destroy() }()
	g := loadM1Golden(t)
	c := goldenCaseByID(t, g, "blank_empty_320x192")
	img := loadFixtureImage(t, c.Image.File)

	// nil context is a caller error, not a cancellation.
	var nilCtx context.Context
	if _, err := engine.Generate(nilCtx, img, vlm.Request{Prompt: c.Chat}); err == nil || !strings.Contains(err.Error(), "nil context") {
		t.Fatalf("nil context error=%v", err)
	}
	// Context-limit rejection must be a typed error carrying the exact budget
	// and must happen before inference work, without poisoning the engine.
	_, err = engine.Generate(context.Background(), img, vlm.Request{Prompt: c.Chat, MaxNewTokens: 8192})
	if err == nil {
		t.Fatal("expected context limit error")
	}
	var cle *vlm.ContextLimitError
	if !errors.As(err, &cle) {
		t.Fatalf("context limit error type=%T err=%v", err, err)
	}
	if cle.MaxTextLen <= 0 || cle.Total() <= cle.MaxTextLen || cle.MaxNewTokens != 8192 {
		t.Fatalf("context limit fields=%+v total=%d", *cle, cle.Total())
	}
	if !strings.Contains(err.Error(), "max_text_len") {
		t.Fatalf("context limit error text=%q", err.Error())
	}
	// A request within the total-context cap but above the manifest/safety
	// max_new_tokens cap must be rejected with the typed max_new_tokens error.
	_, err = engine.Generate(context.Background(), nil, vlm.Request{
		Prompt: "<|im_end|>", MaxNewTokens: 4097,
	})
	if err == nil {
		t.Fatal("expected max_new_tokens limit error")
	}
	var nle *vlm.MaxNewTokensLimitError
	if !errors.As(err, &nle) {
		t.Fatalf("max_new_tokens error type=%T err=%v", err, err)
	}
	if nle.Requested != 4097 || nle.Limit != 4096 || !strings.Contains(err.Error(), "max_new_tokens=4096") {
		t.Fatalf("max_new_tokens error fields=%+v text=%q", *nle, err.Error())
	}
	// An image above the runtime 1216x1216 safety envelope is rejected before
	// preprocessing/vision inference, without touching the GPU or poisoning
	// the engine.
	oversized := image.NewRGBA(image.Rect(0, 0, 1280, 1280))
	_, err = engine.Generate(context.Background(), oversized, vlm.Request{Prompt: c.Chat, MaxNewTokens: 32})
	if err == nil {
		t.Fatal("expected image pixel limit error")
	}
	var ile *vlm.ImagePixelLimitError
	if !errors.As(err, &ile) {
		t.Fatalf("image limit error type=%T err=%v", err, err)
	}
	if ile.ResizedPixels != 1280*1280 || ile.MaxImagePixels != 1216*1216 {
		t.Fatalf("image limit error fields=%+v", *ile)
	}
	// Invalid sampler parameters are rejected before vision/prefill.
	if _, err := engine.Generate(context.Background(), img, vlm.Request{Prompt: c.Chat, Temperature: -1}); err == nil || !strings.Contains(err.Error(), "temperature") {
		t.Fatalf("invalid temperature error=%v", err)
	}
	// The engine must remain healthy after all pre-inference error returns.
	res, err := engine.Generate(context.Background(), img, vlm.Request{Prompt: c.Chat, MaxNewTokens: 32})
	if err != nil {
		t.Fatalf("Generate after errors: %v", err)
	}
	if res.FinishReason != vlm.FinishStop || len(res.TokenIDs) != c.Expected.GeneratedTokenCount {
		t.Fatalf("post-error finish=%q tokens=%d want stop/%d", res.FinishReason, len(res.TokenIDs), c.Expected.GeneratedTokenCount)
	}
}
