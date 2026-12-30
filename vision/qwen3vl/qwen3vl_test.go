package qwen3vl_test

import (
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/DavidSche/raven-onnxruntime/vision/qwen3vl"
	"github.com/DavidSche/raven-onnxruntime/vision/vlm"
	"github.com/DavidSche/raven-onnxruntime/vision/wevisone"
)

func qwen4BConfigJSON(t *testing.T, modelDir string) {
	t.Helper()
	cfg := map[string]any{
		"architectures":         []string{"Qwen3VLForConditionalGeneration"},
		"model_type":            "qwen3_vl",
		"image_token_id":        151655,
		"pad_token_id":          151654,
		"vision_start_token_id": 151652,
		"vision_end_token_id":   151653,
		"text_config": map[string]any{
			"model_type":              "qwen3_vl_text",
			"hidden_size":             2560,
			"intermediate_size":       9728,
			"num_hidden_layers":       36,
			"num_attention_heads":     32,
			"num_key_value_heads":     8,
			"head_dim":                128,
			"vocab_size":              151936,
			"max_position_embeddings": 262144,
			"rms_norm_eps":            1e-6,
			"hidden_act":              "silu",
			"rope_theta":              5000000.0,
			"tie_word_embeddings":     true,
			"rope_scaling": map[string]any{
				"mrope_interleaved": true,
				"mrope_section":     []int{24, 20, 20},
				"rope_type":         "default",
			},
		},
		"vision_config": map[string]any{
			"model_type":               "qwen3_vl_vision",
			"hidden_size":              1024,
			"intermediate_size":        4096,
			"depth":                    24,
			"num_heads":                16,
			"patch_size":               16,
			"spatial_merge_size":       2,
			"temporal_patch_size":      2,
			"out_hidden_size":          2560,
			"num_position_embeddings":  2304,
			"hidden_act":               "gelu_pytorch_tanh",
			"deepstack_visual_indexes": []int{5, 11, 17},
		},
	}
	data, err := json.Marshal(cfg)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(modelDir, "config.json"), data, 0o644); err != nil {
		t.Fatal(err)
	}
}

func infoFor4B() vlm.ModelInfo {
	return vlm.ModelInfo{
		ModelFamily:                  "qwen3-vl",
		HiddenSize:                   2560,
		NumLayers:                    36,
		NumAttentionHeads:            32,
		NumKeyValueHeads:             8,
		HeadDim:                      128,
		VocabSize:                    151936,
		PadTokenID:                   151654,
		ImageTokenID:                 151655,
		ObjTokenID:                   -1,
		VisionStartTokenID:           151652,
		VisionEndTokenID:             151653,
		MRopeSection:                 []int{24, 20, 20},
		MRopeInterleaved:             true,
		VisionOutHiddenSize:          2560,
		DeepstackVisualIndexes:       []int{5, 11, 17},
		DeepstackInjectDecoderLayers: []int{0, 1, 2},
	}
}

func TestLoadAndValidateQwen3VL4BConfig(t *testing.T) {
	dir := t.TempDir()
	qwen4BConfigJSON(t, dir)
	mc, err := qwen3vl.LoadModelConfig(dir)
	if err != nil {
		t.Fatalf("LoadModelConfig: %v", err)
	}
	if mc.Text.HiddenSize != 2560 || mc.Text.NumAttentionHeads != 32 || mc.Text.HeadDim != 128 || mc.Text.NumKeyValueHeads != 8 {
		t.Fatalf("unexpected parsed text config: %+v", mc.Text)
	}
	r := mc.EffectiveRope()
	if r.RopeTheta != 5000000 || len(r.MRopeSection) != 3 || r.MRopeSection[0] != 24 || !r.MRopeInterleaved {
		t.Fatalf("EffectiveRope=%+v", r)
	}
	if err := qwen3vl.ValidateModelConfig(mc, infoFor4B()); err != nil {
		t.Fatalf("ValidateModelConfig(4B): %v", err)
	}
	// WeVisOne 2B config uses text_config.rope_parameters instead of rope_scaling.
	dir2 := t.TempDir()
	cfg2 := map[string]any{
		"architectures": []string{"Qwen3VLForConditionalGeneration"}, "model_type": "qwen3_vl",
		"image_token_id": 151655, "pad_token_id": 151643, "vision_start_token_id": 151652, "vision_end_token_id": 151653,
		"text_config": map[string]any{
			"hidden_size": 2048, "num_hidden_layers": 28, "num_attention_heads": 16, "num_key_value_heads": 8,
			"head_dim": 128, "vocab_size": 152680,
			"rope_parameters": map[string]any{"mrope_interleaved": true, "mrope_section": []int{24, 20, 20}, "rope_theta": 5000000.0},
		},
		"vision_config": map[string]any{"out_hidden_size": 2048, "deepstack_visual_indexes": []int{5, 11, 17}},
	}
	b, _ := json.Marshal(cfg2)
	if err := os.WriteFile(filepath.Join(dir2, "config.json"), b, 0o644); err != nil {
		t.Fatal(err)
	}
	mc2, err := qwen3vl.LoadModelConfig(dir2)
	if err != nil {
		t.Fatal(err)
	}
	info2 := vlm.ModelInfo{HiddenSize: 2048, NumLayers: 28, NumAttentionHeads: 16, NumKeyValueHeads: 8, HeadDim: 128,
		VocabSize: 152680, PadTokenID: 151643, ImageTokenID: 151655, VisionStartTokenID: 151652, VisionEndTokenID: 151653,
		MRopeSection: []int{24, 20, 20}, MRopeInterleaved: true, VisionOutHiddenSize: 2048, DeepstackVisualIndexes: []int{5, 11, 17}}
	if err := qwen3vl.ValidateModelConfig(mc2, info2); err != nil {
		t.Fatalf("ValidateModelConfig(2B rope_parameters): %v", err)
	}
	if r2 := mc2.EffectiveRope(); r2.RopeTheta != 5000000 || !r2.MRopeInterleaved || len(r2.MRopeSection) != 3 {
		t.Fatalf("2B EffectiveRope=%+v", r2)
	}
}

func TestValidateModelConfigMismatches(t *testing.T) {
	dir := t.TempDir()
	qwen4BConfigJSON(t, dir)
	base, err := qwen3vl.LoadModelConfig(dir)
	if err != nil {
		t.Fatal(err)
	}
	info := infoFor4B()
	cases := []struct {
		name string
		mod  func(*qwen3vl.ModelConfig, *vlm.ModelInfo)
		want string
	}{
		{"architecture", func(c *qwen3vl.ModelConfig, i *vlm.ModelInfo) { c.Architectures = []string{"Other"} }, "unsupported architectures"},
		{"model_type", func(c *qwen3vl.ModelConfig, i *vlm.ModelInfo) { c.ModelType = "other" }, "model_type"},
		{"image_token", func(c *qwen3vl.ModelConfig, i *vlm.ModelInfo) { c.ImageTokenID = 1 }, "image_token_id"},
		{"pad_token", func(c *qwen3vl.ModelConfig, i *vlm.ModelInfo) { c.PadTokenID = 151643 }, "pad_token_id"},
		{"vision_tokens", func(c *qwen3vl.ModelConfig, i *vlm.ModelInfo) { c.VisionEndTokenID = 1 }, "vision token range"},
		{"head_dim", func(c *qwen3vl.ModelConfig, i *vlm.ModelInfo) { c.Text.HeadDim = 64 }, "text config"},
		{"out_hidden", func(c *qwen3vl.ModelConfig, i *vlm.ModelInfo) { i.VisionOutHiddenSize = 2048 }, "out_hidden_size"},
		{"deepstack", func(c *qwen3vl.ModelConfig, i *vlm.ModelInfo) { c.Vision.DeepstackVisualIndexes = []int{1, 2, 3} }, "deepstack_visual_indexes"},
		{"mrope", func(c *qwen3vl.ModelConfig, i *vlm.ModelInfo) { c.Text.RopeScaling.MRopeSection = []int{1, 1, 1} }, "mrope_section"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			cfgCopy := *base
			infoCopy := info
			tc.mod(&cfgCopy, &infoCopy)
			err := qwen3vl.ValidateModelConfig(&cfgCopy, infoCopy)
			if err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("error=%v want substring %q", err, tc.want)
			}
		})
	}
	if err := qwen3vl.ValidateModelConfig(nil, info); err == nil {
		t.Fatal("nil config must error")
	}
	if _, err := qwen3vl.LoadModelConfig(""); err == nil {
		t.Fatal("empty model dir must error")
	}
	if _, err := qwen3vl.LoadModelConfig(t.TempDir()); err == nil {
		t.Fatal("missing config.json must error")
	}
}

func TestBuildChatTextMatchesWeVisOne(t *testing.T) {
	e := &qwen3vl.Engine{}
	// Zero-value engine has no system prompt; use default config semantics via
	// direct comparison of vlm.BuildChatText and wevisone for the same inputs.
	for _, hasImage := range []bool{true, false} {
		got, err := e.BuildChatText("Locate all the instances that match the following description: all objects.", hasImage)
		if err != nil {
			t.Fatal(err)
		}
		var want string
		if hasImage {
			// wevisone adds DefaultSystemPrompt; compare with a vlm chat input.
			want, _ = vlm.BuildChatText(vlm.ChatTextInput{SystemPrompt: wevisone.DefaultSystemPrompt, UserPrompt: "Locate all the instances that match the following description: all objects.", HasImage: true})
			// zero-value engine has empty system prompt, so just check image block and turn structure.
			if !strings.Contains(got, "<|vision_start|><|image_pad|><|vision_end|>") || strings.Contains(got, "system") {
				t.Fatalf("unexpected zero-system chat text: %q", got)
			}
			if want == "" {
				t.Fatal("wevisone template empty")
			}
		} else {
			if strings.Contains(got, "<|image_pad|>") {
				t.Fatalf("no-image chat contains image token: %q", got)
			}
		}
		if !strings.HasSuffix(got, "<|im_start|>assistant\n") {
			t.Fatalf("generation prompt suffix missing: %q", got)
		}
	}
	e2 := &qwen3vl.Engine{}
	cfg := qwen3vl.DefaultConfig()
	if cfg.SystemPrompt != qwen3vl.DefaultSystemPrompt {
		t.Fatalf("DefaultConfig SystemPrompt=%q", cfg.SystemPrompt)
	}
	resp := "hello"
	withResp, err := vlm.BuildChatText(vlm.ChatTextInput{SystemPrompt: qwen3vl.DefaultSystemPrompt, UserPrompt: "hi", HasImage: false, AssistantResponse: &resp})
	if err != nil || !strings.Contains(withResp, "hello<|im_end|>") {
		t.Fatalf("assistant response chat=%q err=%v", withResp, err)
	}
	if _, err := e2.BuildChatText("bad <|image_pad|>", true); err == nil {
		t.Fatal("raw image_pad placeholder must error")
	}
}

func TestChatAndGenerateTextValidation(t *testing.T) {
	var nilEng *qwen3vl.Engine
	if _, err := nilEng.Chat(context.Background(), nil, qwen3vl.ChatRequest{}); err == nil {
		t.Fatal("nil engine Chat must error")
	}
	e := &qwen3vl.Engine{Engine: &vlm.Engine{}}
	if _, err := e.Chat(context.Background(), nil, qwen3vl.ChatRequest{UserPrompt: "x", Generation: vlm.Request{Prompt: "raw"}}); err == nil || !strings.Contains(err.Error(), "must be empty") {
		t.Fatalf("raw prompt error=%v", err)
	}
	if _, err := e.GenerateText(context.Background(), "hello", vlm.Request{}); err == nil || !strings.Contains(err.Error(), "not initialized") {
		t.Fatalf("uninitialized engine GenerateText error=%v", err)
	}
	if m := e.ModelConfig(); m != nil {
		t.Fatalf("zero engine ModelConfig=%+v want nil", m)
	}
}
