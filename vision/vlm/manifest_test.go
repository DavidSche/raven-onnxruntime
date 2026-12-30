package vlm

import (
	"strings"
	"testing"

	"github.com/DavidSche/raven-onnxruntime/vision/vlm/imageproc"
)

func TestParseAndCompareSemver(t *testing.T) {
	cases := []struct {
		v       string
		major   int
		minor   int
		patch   int
		wantErr bool
	}{
		{"1.32.0", 1, 32, 0, false},
		{"0.0.1", 0, 0, 1, false},
		{"", 0, 0, 0, true},
		{"1.2", 1, 2, 0, false},
		{"1.2.3-rc1", 1, 2, 3, false},
		{"1.2.x", 0, 0, 0, true},
		{"1.2.3.4", 0, 0, 0, true},
		{"-1.2.3", 0, 0, 0, true},
		{"1.2.-3", 0, 0, 0, true},
	}
	for _, tc := range cases {
		got, err := parseSemver(tc.v)
		if tc.wantErr {
			if err == nil {
				t.Fatalf("parseSemver(%q) unexpectedly succeeded: %+v", tc.v, got)
			}
			continue
		}
		if err != nil {
			t.Fatalf("parseSemver(%q): %v", tc.v, err)
		}
		if got[0] != tc.major || got[1] != tc.minor || got[2] != tc.patch {
			t.Fatalf("parseSemver(%q)=%+v want %d.%d.%d", tc.v, got, tc.major, tc.minor, tc.patch)
		}
	}
	lt := func(a, b string) int {
		sa, err := parseSemver(a)
		if err != nil {
			t.Fatal(err)
		}
		sb, err := parseSemver(b)
		if err != nil {
			t.Fatal(err)
		}
		return compareSemver(sa, sb)
	}
	if lt("1.32.0", "1.32.0") != 0 || lt("1.31.9", "1.32.0") >= 0 || lt("1.32.1", "1.32.0") <= 0 || lt("2.0.0", "1.99.99") <= 0 {
		t.Fatal("semver comparison ordering incorrect")
	}
}

func TestValidateRelativePath(t *testing.T) {
	valid := []string{"fp32/decoder.onnx", "tokenizer.json", "a/b/c.txt"}
	for _, p := range valid {
		if err := validateRelativePath(p); err != nil {
			t.Fatalf("validateRelativePath(%q): %v", p, err)
		}
	}
	invalid := map[string]string{
		"":               "is empty",
		"/abs/path":      "must be relative",
		"../escape":      "escapes",
		"a/../../escape": "escapes",
	}
	for p, want := range invalid {
		err := validateRelativePath(p)
		if err == nil || !strings.Contains(err.Error(), want) {
			t.Fatalf("validateRelativePath(%q) error=%v want substring %q", p, err, want)
		}
	}
}

func TestValidateGenerationManifest(t *testing.T) {
	base := func() manifestFile {
		var m manifestFile
		m.Params.MaxTextLen = 8192
		m.Params.MaxNewTokens = 4096
		m.VLM.Text.VocabSize = 32
		m.VLM.Generation = generationManifest{
			MaxNewTokens:      4096,
			Temperature:       0.0,
			TopP:              0.95,
			TopK:              50,
			RepetitionPenalty: 1.05,
			StopTokenIDs:      []int{9},
		}
		return m
	}
	m := base()
	if err := validateGenerationManifest(&m); err != nil {
		t.Fatalf("valid generation manifest: %v", err)
	}
	// Empty max_new_tokens inherits params.max_new_tokens; empty stop list
	// falls back to eos_token_ids (transformers semantics used by M1).
	m = base()
	m.VLM.Generation.MaxNewTokens = 0
	m.VLM.Generation.StopTokenIDs = nil
	m.VLM.Generation.EOSTokenIDs = []int{9, 10}
	if err := validateGenerationManifest(&m); err != nil {
		t.Fatalf("fallback generation manifest: %v", err)
	}
	if m.VLM.Generation.MaxNewTokens != 4096 {
		t.Fatalf("resolved max_new_tokens=%d want 4096", m.VLM.Generation.MaxNewTokens)
	}
	if got := m.VLM.Generation.StopTokenIDs; len(got) != 2 || got[0] != 9 || got[1] != 10 {
		t.Fatalf("resolved stop ids=%v", got)
	}
	// Mutating the fallback slice must not alias EOSTokenIDs.
	m.VLM.Generation.StopTokenIDs[0] = 7
	if m.VLM.Generation.EOSTokenIDs[0] != 9 {
		t.Fatal("stop_token_ids aliases eos_token_ids")
	}

	cases := []struct {
		name string
		mod  func(*manifestFile)
		want string
	}{
		{"zero_max_new", func(m *manifestFile) { m.Params.MaxNewTokens = 0; m.VLM.Generation.MaxNewTokens = 0 }, "max_new_tokens must be positive"},
		{"negative_temp", func(m *manifestFile) { m.VLM.Generation.Temperature = -1 }, "temperature=-1 must be >= 0"},
		{"negative_top_p", func(m *manifestFile) { m.VLM.Generation.TopP = -0.1 }, "top_p=-0.1 must be in [0,1]"},
		{"top_p_above_one", func(m *manifestFile) { m.VLM.Generation.TopP = 1.1 }, "top_p=1.1 must be in [0,1]"},
		{"negative_top_k", func(m *manifestFile) { m.VLM.Generation.TopK = -1 }, "top_k=-1 must be >= 0"},
		{"zero_penalty", func(m *manifestFile) { m.VLM.Generation.RepetitionPenalty = 0 }, "repetition_penalty=0 must be > 0"},
		{"empty_stop", func(m *manifestFile) { m.VLM.Generation.StopTokenIDs = nil }, "stop_token_ids is empty"},
		{"negative_stop_id", func(m *manifestFile) { m.VLM.Generation.StopTokenIDs = []int{-1} }, "out-of-range id -1"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			m := base()
			tc.mod(&m)
			err := validateGenerationManifest(&m)
			if err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("error=%v want substring %q", err, tc.want)
			}
		})
	}
}

func TestValidateTextManifestContract(t *testing.T) {
	base := func() manifestFile {
		var m manifestFile
		m.Params.MaxTextLen = 100
		m.Params.MaxNewTokens = 10
		m.VLM.Text = textManifest{
			HiddenSize:         8,
			NumLayers:          2,
			NumAttentionHeads:  2,
			NumKeyValueHeads:   1,
			HeadDim:            4,
			VocabSize:          32,
			PadTokenID:         0,
			ImageTokenID:       1,
			VisionStartTokenID: 2,
			VisionEndTokenID:   3,
			ObjTokenID:         4,
			MRopeSection:       []int{1, 1, 0},
			MRopeInterleaved:   true,
		}
		return m
	}
	m := base()
	if err := validateTextManifest(&m); err != nil {
		t.Fatalf("valid text manifest: %v", err)
	}
	cases := []struct {
		name string
		mod  func(*manifestFile)
		want string
	}{
		{"zero_hidden", func(m *manifestFile) { m.VLM.Text.HiddenSize = 0 }, "invalid vlm.text contract"},
		{"head_not_divisible", func(m *manifestFile) { m.VLM.Text.NumAttentionHeads = 4; m.VLM.Text.NumKeyValueHeads = 3 }, "not divisible"},
		{"kv_heads_exceed_q_heads", func(m *manifestFile) { m.VLM.Text.NumKeyValueHeads = 4 }, "exceeds num_attention_heads"},
		{"negative_obj", func(m *manifestFile) { m.VLM.Text.ObjTokenID = -2 }, "must be >= -1"},
		{"negative_video", func(m *manifestFile) { m.VLM.Text.VideoTokenID = -2 }, "video_token_id=-2 must be >= -1"},
		{"video_outside_vocab", func(m *manifestFile) { m.VLM.Text.VideoTokenID = 32 }, "video_token_id=32 is outside vocab_size"},
		{"negative_pad", func(m *manifestFile) { m.VLM.Text.PadTokenID = -1 }, "token ids must be non-negative"},
		{"image_outside_vocab", func(m *manifestFile) { m.VLM.Text.ImageTokenID = 32 }, "outside vocab_size"},
		{"mrope_len", func(m *manifestFile) { m.VLM.Text.MRopeSection = []int{1, 1} }, "must have 3 entries"},
		{"mrope_negative", func(m *manifestFile) { m.VLM.Text.MRopeSection = []int{3, -1, 0} }, "contains negative"},
		{"odd_head_dim", func(m *manifestFile) {
			m.VLM.Text.HeadDim = 3
			m.VLM.Text.HiddenSize = 6
			m.VLM.Text.NumAttentionHeads = 2
		}, "must be even"},
		{"mrope_sum", func(m *manifestFile) { m.VLM.Text.MRopeSection = []int{1, 1, 1} }, "must equal head_dim/2"},
		{"mrope_not_interleaved", func(m *manifestFile) { m.VLM.Text.MRopeInterleaved = false }, "mrope_interleaved must be true"},
		{"max_text_len", func(m *manifestFile) { m.Params.MaxTextLen = 0 }, "max_text_len=0"},
		{"cap_max_text_len", func(m *manifestFile) { m.VLM.Capabilities.MaxTextLen = 99 }, "disagrees with params.max_text_len"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			m := base()
			tc.mod(&m)
			err := validateTextManifest(&m)
			if err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("error=%v want substring %q", err, tc.want)
			}
		})
	}
}

func TestValidateTextManifestQwen3VL4BGeometryAndOptionalObj(t *testing.T) {
	// Qwen3-VL-4B: hidden_size=2560, num_attention_heads=32, head_dim=128
	// (q_dim=4096 != hidden_size=2560), num_key_value_heads=8, vocab=151936,
	// pad_token_id=151654, mrope_section=[24,20,20]. The manifest validator must
	// accept this geometry; only Infer/Generate uses head_dim*heads shapes.
	var m manifestFile
	m.Params.MaxTextLen = 8192
	m.Params.MaxNewTokens = 4096
	m.VLM.Text = textManifest{
		HiddenSize:         2560,
		NumLayers:          36,
		NumAttentionHeads:  32,
		NumKeyValueHeads:   8,
		HeadDim:            128,
		VocabSize:          151936,
		PadTokenID:         151654,
		ImageTokenID:       151655,
		VisionStartTokenID: 151652,
		VisionEndTokenID:   151653,
		ObjTokenID:         -1,
		MRopeSection:       []int{24, 20, 20},
		MRopeInterleaved:   true,
	}
	m.VLM.Capabilities.MaxTextLen = 8192
	if err := validateTextManifest(&m); err != nil {
		t.Fatalf("Qwen3-VL-4B geometry rejected: %v", err)
	}
	// WeVisOne-style optional <OBJ> token must still validate when present.
	m.VLM.Text.ObjTokenID = 151657
	if err := validateTextManifest(&m); err != nil {
		t.Fatalf("explicit <OBJ> token rejected: %v", err)
	}
	m.VLM.Text.ObjTokenID = -2
	if err := validateTextManifest(&m); err == nil || !strings.Contains(err.Error(), "must be >= -1") {
		t.Fatalf("obj_token_id=-2 error=%v", err)
	}
}

func TestResolveVariantSelection(t *testing.T) {
	base := func() *manifestFile {
		var m manifestFile
		m.Params.Precision = "fp32"
		m.VLM.Quantization.ActiveVariant = "fp32"
		m.VLM.Quantization.Variants = map[string]quantVariant{
			"fp32": {Profile: "fp32", WeightDtype: "float32", ActivationDtype: "float32", Verified: true},
			"fp16": {Profile: "fp16", WeightDtype: "float16", ActivationDtype: "float16", Verified: true, VerifiedEPs: []string{"cpu", "cuda"}},
			"int8": {Profile: "int8", WeightDtype: "int8", ActivationDtype: "float32", Verified: false, Quantized: true},
		}
		m.VLM.Capabilities.VerifiedPrecisions = []string{"fp32", "fp16", "int8"}
		return &m
	}

	// Empty override selects active_variant and its declared activation dtype.
	m := base()
	name, qv, active, err := resolveVariantSelection(m, false, "")
	if err != nil || name != "fp32" || active != "fp32" || qv.ActivationDtype != "float32" {
		t.Fatalf("default selection: name=%q active=%q qv=%+v err=%v", name, active, qv, err)
	}

	// Explicit override selects FP16 and reports activation float16.
	m = base()
	name, qv, _, err = resolveVariantSelection(m, false, "fp16")
	if err != nil || name != "fp16" || qv.ActivationDtype != "float16" {
		t.Fatalf("fp16 selection: name=%q qv=%+v err=%v", name, qv, err)
	}

	// Unknown variant fails closed.
	if _, _, _, err := resolveVariantSelection(base(), false, "int4"); err == nil || !strings.Contains(err.Error(), `unknown quantization variant "int4"`) {
		t.Fatalf("unknown variant error=%v", err)
	}

	// Unverified quantization variant requires AllowUnverified.
	if _, _, _, err := resolveVariantSelection(base(), false, "int8"); err == nil || !strings.Contains(err.Error(), `quantization variant "int8" is not verified`) {
		t.Fatalf("unverified variant error=%v", err)
	}
	if name, _, _, err := resolveVariantSelection(base(), true, "int8"); err != nil || name != "int8" {
		t.Fatalf("unverified with AllowUnverified: name=%q err=%v", name, err)
	}

	// Variant absent from capabilities.verified_precisions fails closed.
	m = base()
	m.VLM.Capabilities.VerifiedPrecisions = []string{"fp32"}
	if _, _, _, err := resolveVariantSelection(m, false, "fp16"); err == nil || !strings.Contains(err.Error(), `precision "fp16" is not listed in vlm.capabilities.verified_precisions`) {
		t.Fatalf("unlisted precision error=%v", err)
	}

	// Unverified active variant fails even when selecting another variant.
	m = base()
	m.VLM.Quantization.ActiveVariant = "int8"
	if _, _, _, err := resolveVariantSelection(m, false, "fp16"); err == nil || !strings.Contains(err.Error(), `active quantization variant "int8" is not verified`) {
		t.Fatalf("unverified active variant error=%v", err)
	}

	// Activation dtype allow-list only permits float32/float16.
	m = base()
	v := m.VLM.Quantization.Variants["fp16"]
	v.ActivationDtype = "bfloat16"
	m.VLM.Quantization.Variants["fp16"] = v
	if _, _, _, err := resolveVariantSelection(m, false, "fp16"); err == nil || !strings.Contains(err.Error(), `unsupported activation_dtype "bfloat16"`) {
		t.Fatalf("activation dtype error=%v", err)
	}

	// Empty variant map / empty verified_precisions are rejected.
	m = base()
	m.VLM.Quantization.Variants = nil
	if _, _, _, err := resolveVariantSelection(m, false, ""); err == nil || !strings.Contains(err.Error(), "variants is empty") {
		t.Fatalf("empty variants error=%v", err)
	}
	m = base()
	m.VLM.Capabilities.VerifiedPrecisions = nil
	if _, _, _, err := resolveVariantSelection(m, false, ""); err == nil || !strings.Contains(err.Error(), "verified_precisions is empty") {
		t.Fatalf("empty verified precisions error=%v", err)
	}
}

func TestCheckVariantExecutionProvider(t *testing.T) {
	m := &validatedManifest{Variant: "fp16", VerifiedEPs: []string{"cpu", "cuda"}}
	if err := checkVariantExecutionProvider(m, "cpu", false); err != nil {
		t.Fatalf("cpu verified: %v", err)
	}
	if err := checkVariantExecutionProvider(m, "cuda", false); err != nil {
		t.Fatalf("cuda verified: %v", err)
	}
	if err := checkVariantExecutionProvider(m, "rocm", false); err == nil || !strings.Contains(err.Error(), `variant "fp16" is not verified on execution provider "rocm"`) {
		t.Fatalf("unverified EP error=%v", err)
	}
	if err := checkVariantExecutionProvider(m, "rocm", true); err != nil {
		t.Fatalf("AllowUnverified bypass: %v", err)
	}
	// Empty allow-list defers to runtime_compat.eps_verified (no variant gate).
	if err := checkVariantExecutionProvider(&validatedManifest{Variant: "fp32"}, "cpu", false); err != nil {
		t.Fatalf("empty VerifiedEPs: %v", err)
	}
	if err := checkVariantExecutionProvider(nil, "cpu", false); err != nil {
		t.Fatalf("nil manifest: %v", err)
	}
}

func TestValidateSafetyManifest(t *testing.T) {
	imgCfg := imageproc.DefaultConfig()
	base := safetyTestManifest(2073600, 8192, 4096, 16, 2)
	base.VLM.ImageProcessor.PatchSize = 16
	base.VLM.ImageProcessor.MergeSize = 2
	base.VLM.Safety = &safetyManifest{
		MaxImagePixels:  1216 * 1216,
		MaxVisualTokens: 1444,
		MaxTextLen:      8192,
		MaxNewTokens:    4096,
	}
	if err := validateSafetyManifest(&base, imgCfg); err != nil {
		t.Fatalf("valid safety manifest rejected: %v", err)
	}

	// Absent block is valid (legacy frozen artifact).
	legacy := safetyTestManifest(2073600, 8192, 4096, 16, 2)
	if err := validateSafetyManifest(&legacy, imgCfg); err != nil {
		t.Fatalf("absent safety block rejected: %v", err)
	}

	cases := []struct {
		name string
		mut  func(*safetyManifest)
		want string
	}{
		{"zero_pixels", func(s *safetyManifest) { s.MaxImagePixels = 0 }, "safety limits must all be positive"},
		{"zero_visual", func(s *safetyManifest) { s.MaxVisualTokens = 0 }, "safety limits must all be positive"},
		{"zero_text", func(s *safetyManifest) { s.MaxTextLen = 0 }, "safety limits must all be positive"},
		{"zero_new", func(s *safetyManifest) { s.MaxNewTokens = 0 }, "safety limits must all be positive"},
		{"pixels_over_structural", func(s *safetyManifest) { s.MaxImagePixels = 2073601 }, "exceeds params.max_pixels"},
		{"text_over_structural", func(s *safetyManifest) { s.MaxTextLen = 8193 }, "exceeds params.max_text_len"},
		{"new_over_structural", func(s *safetyManifest) { s.MaxNewTokens = 4097 }, "exceeds params.max_new_tokens"},
		{"visual_over_geometric", func(s *safetyManifest) { s.MaxVisualTokens = 1445 }, "exceeds geometric max 1444"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			m := safetyTestManifest(2073600, 8192, 4096, 16, 2)
			m.VLM.ImageProcessor.PatchSize = 16
			m.VLM.ImageProcessor.MergeSize = 2
			s := *base.VLM.Safety
			tc.mut(&s)
			m.VLM.Safety = &s
			err := validateSafetyManifest(&m, imgCfg)
			if err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("error=%v want substring %q", err, tc.want)
			}
		})
	}
}
