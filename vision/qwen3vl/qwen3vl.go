// Package qwen3vl is the thin generic Qwen3-VL wrapper over vision/vlm.
//
// It validates that the artifact's declared architecture/token contract matches
// the model directory's config.json and assembles single-turn Qwen3-VL chat
// prompts. It deliberately does not duplicate ORT session lifecycle, sampling,
// KV-cache or predictor logic: Generate/Destroy/ExecutionInfo are promoted from
// the embedded *vlm.Engine.
package qwen3vl

import (
	"context"
	"encoding/json"
	"fmt"
	"image"
	"os"
	"path/filepath"

	"github.com/DavidSche/raven-onnxruntime/vision/vlm"
)

// DefaultSystemPrompt is the official Qwen3-VL system prompt used by WeVisOne
// and the reference engine.
const DefaultSystemPrompt = "You are a helpful assistant."

// Qwen3VLArchitecture is the HuggingFace architecture name supported by this
// wrapper.
const Qwen3VLArchitecture = "Qwen3VLForConditionalGeneration"

// Config wraps vlm.Config with wrapper-only prompt/model-config validation
// options. DefaultConfig() returns the generic VLM defaults.
type Config struct {
	vlm.Config
	// SystemPrompt is the system turn used by Chat. DefaultConfig sets
	// DefaultSystemPrompt; set it to "" for a prompt without a system turn.
	SystemPrompt string
	// SkipModelConfigValidation disables config.json <-> manifest contract
	// checks (development/toy fixtures only).
	SkipModelConfigValidation bool
}

// DefaultConfig returns the generic VLM defaults plus the official Qwen3-VL
// system prompt.
func DefaultConfig() Config {
	return Config{Config: vlm.DefaultConfig(), SystemPrompt: DefaultSystemPrompt}
}

// RopeConfig captures the interleaved M-RoPE fields. Transformers versions have
// emitted them both in text_config.rope_parameters and in text_config.rope_scaling.
type RopeConfig struct {
	RopeTheta        float64 `json:"rope_theta"`
	MRopeSection     []int   `json:"mrope_section"`
	MRopeInterleaved bool    `json:"mrope_interleaved"`
}

// TextConfig is the subset of text_config needed to validate a Qwen3-VL
// artifact contract against the upstream config.json.
type TextConfig struct {
	ModelType             string          `json:"model_type"`
	HiddenSize            int             `json:"hidden_size"`
	IntermediateSize      int             `json:"intermediate_size"`
	NumHiddenLayers       int             `json:"num_hidden_layers"`
	NumAttentionHeads     int             `json:"num_attention_heads"`
	NumKeyValueHeads      int             `json:"num_key_value_heads"`
	HeadDim               int             `json:"head_dim"`
	VocabSize             int             `json:"vocab_size"`
	MaxPositionEmbeddings int             `json:"max_position_embeddings"`
	RMSNormEps            float64         `json:"rms_norm_eps"`
	HiddenAct             string          `json:"hidden_act"`
	RopeTheta             float64         `json:"rope_theta"`
	MRopeSection          []int           `json:"mrope_section"`
	MRopeInterleaved      bool            `json:"mrope_interleaved"`
	RopeParameters        *RopeConfig     `json:"rope_parameters"`
	RopeScaling           *RopeConfig     `json:"rope_scaling"`
	TieWordEmbeddings     bool            `json:"tie_word_embeddings"`
	BosTokenID            int             `json:"bos_token_id"`
	EosTokenID            json.RawMessage `json:"eos_token_id"`
}

// VisionConfig is the subset of vision_config needed to validate a Qwen3-VL
// artifact contract against config.json.
type VisionConfig struct {
	ModelType              string `json:"model_type"`
	HiddenSize             int    `json:"hidden_size"`
	IntermediateSize       int    `json:"intermediate_size"`
	Depth                  int    `json:"depth"`
	NumHeads               int    `json:"num_heads"`
	PatchSize              int    `json:"patch_size"`
	SpatialMergeSize       int    `json:"spatial_merge_size"`
	TemporalPatchSize      int    `json:"temporal_patch_size"`
	OutHiddenSize          int    `json:"out_hidden_size"`
	NumPositionEmbeddings  int    `json:"num_position_embeddings"`
	HiddenAct              string `json:"hidden_act"`
	DeepstackVisualIndexes []int  `json:"deepstack_visual_indexes"`
}

// ModelConfig is the normalized subset of an upstream Qwen3-VL config.json.
type ModelConfig struct {
	Architectures      []string     `json:"architectures"`
	ModelType          string       `json:"model_type"`
	ImageTokenID       int          `json:"image_token_id"`
	PadTokenID         int          `json:"pad_token_id"`
	VisionStartTokenID int          `json:"vision_start_token_id"`
	VisionEndTokenID   int          `json:"vision_end_token_id"`
	Text               TextConfig   `json:"text_config"`
	Vision             VisionConfig `json:"vision_config"`
	// Normalized Rope contains the effective M-RoPE configuration resolved from
	// rope_parameters, rope_scaling, or legacy top-level text fields.
	Rope RopeConfig `json:"-"`
}

// EffectiveRope returns the M-RoPE configuration normalized across the
// transformers config layouts found in Qwen3-VL checkpoints.
func (c *ModelConfig) EffectiveRope() RopeConfig {
	r := RopeConfig{RopeTheta: c.Text.RopeTheta, MRopeSection: c.Text.MRopeSection, MRopeInterleaved: c.Text.MRopeInterleaved}
	if c.Text.RopeParameters != nil {
		if c.Text.RopeParameters.RopeTheta != 0 {
			r.RopeTheta = c.Text.RopeParameters.RopeTheta
		}
		if len(c.Text.RopeParameters.MRopeSection) > 0 {
			r.MRopeSection = c.Text.RopeParameters.MRopeSection
		}
		if c.Text.RopeParameters.MRopeInterleaved {
			r.MRopeInterleaved = true
		}
	}
	if c.Text.RopeScaling != nil {
		if c.Text.RopeScaling.RopeTheta != 0 {
			r.RopeTheta = c.Text.RopeScaling.RopeTheta
		}
		if len(c.Text.RopeScaling.MRopeSection) > 0 {
			r.MRopeSection = c.Text.RopeScaling.MRopeSection
		}
		if c.Text.RopeScaling.MRopeInterleaved {
			r.MRopeInterleaved = true
		}
	}
	return r
}

// LoadModelConfig reads and normalizes config.json from modelDir.
func LoadModelConfig(modelDir string) (*ModelConfig, error) {
	if modelDir == "" {
		return nil, fmt.Errorf("qwen3vl: model directory is empty")
	}
	path := filepath.Join(modelDir, "config.json")
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("qwen3vl: read %s: %w", path, err)
	}
	var cfg ModelConfig
	if err := json.Unmarshal(data, &cfg); err != nil {
		return nil, fmt.Errorf("qwen3vl: parse %s: %w", path, err)
	}
	cfg.Rope = cfg.EffectiveRope()
	return &cfg, nil
}

// ValidateModelConfig checks the declared architecture/token/geometry contract
// between config.json and the manifest-derived runtime ModelInfo. It is pure
// (no ORT/model loading) so it can be unit-tested without artifacts.
func ValidateModelConfig(cfg *ModelConfig, info vlm.ModelInfo) error {
	if cfg == nil {
		return fmt.Errorf("qwen3vl: nil model config")
	}
	foundArch := false
	for _, a := range cfg.Architectures {
		if a == Qwen3VLArchitecture {
			foundArch = true
			break
		}
	}
	if !foundArch {
		return fmt.Errorf("qwen3vl: unsupported architectures %v (want %s)", cfg.Architectures, Qwen3VLArchitecture)
	}
	if cfg.ModelType != "qwen3_vl" {
		return fmt.Errorf("qwen3vl: model_type=%q (want qwen3_vl)", cfg.ModelType)
	}
	if cfg.ImageTokenID != info.ImageTokenID {
		return fmt.Errorf("qwen3vl: config image_token_id=%d disagrees with manifest image_token_id=%d", cfg.ImageTokenID, info.ImageTokenID)
	}
	if info.PadTokenID >= 0 && cfg.PadTokenID != info.PadTokenID {
		return fmt.Errorf("qwen3vl: config pad_token_id=%d disagrees with manifest pad_token_id=%d", cfg.PadTokenID, info.PadTokenID)
	}
	if cfg.VisionStartTokenID != info.VisionStartTokenID || cfg.VisionEndTokenID != info.VisionEndTokenID {
		return fmt.Errorf("qwen3vl: config vision token range [%d,%d] disagrees with manifest [%d,%d]",
			cfg.VisionStartTokenID, cfg.VisionEndTokenID, info.VisionStartTokenID, info.VisionEndTokenID)
	}
	t := cfg.Text
	if t.HiddenSize != info.HiddenSize || t.NumHiddenLayers != info.NumLayers ||
		t.NumAttentionHeads != info.NumAttentionHeads || t.NumKeyValueHeads != info.NumKeyValueHeads ||
		t.HeadDim != info.HeadDim || t.VocabSize != info.VocabSize {
		return fmt.Errorf("qwen3vl: text config (hidden=%d layers=%d heads=%d kv=%d head_dim=%d vocab=%d) disagrees with manifest (hidden=%d layers=%d heads=%d kv=%d head_dim=%d vocab=%d)",
			t.HiddenSize, t.NumHiddenLayers, t.NumAttentionHeads, t.NumKeyValueHeads, t.HeadDim, t.VocabSize,
			info.HiddenSize, info.NumLayers, info.NumAttentionHeads, info.NumKeyValueHeads, info.HeadDim, info.VocabSize)
	}
	v := cfg.Vision
	if v.OutHiddenSize != 0 && v.OutHiddenSize != info.VisionOutHiddenSize {
		return fmt.Errorf("qwen3vl: vision out_hidden_size=%d disagrees with manifest vision_out_hidden_size=%d", v.OutHiddenSize, info.VisionOutHiddenSize)
	}
	if v.OutHiddenSize != 0 && v.OutHiddenSize != t.HiddenSize {
		return fmt.Errorf("qwen3vl: vision out_hidden_size=%d disagrees with text hidden_size=%d", v.OutHiddenSize, t.HiddenSize)
	}
	if len(v.DeepstackVisualIndexes) != 0 && len(info.DeepstackVisualIndexes) != 0 &&
		!intSlicesEqual(v.DeepstackVisualIndexes, info.DeepstackVisualIndexes) {
		return fmt.Errorf("qwen3vl: vision deepstack_visual_indexes=%v disagrees with manifest %v", v.DeepstackVisualIndexes, info.DeepstackVisualIndexes)
	}
	r := cfg.EffectiveRope()
	if len(info.MRopeSection) != 0 && len(r.MRopeSection) != 0 && !intSlicesEqual(r.MRopeSection, info.MRopeSection) {
		return fmt.Errorf("qwen3vl: config mrope_section=%v disagrees with manifest %v", r.MRopeSection, info.MRopeSection)
	}
	if info.MRopeInterleaved && r.MRopeSection != nil && !r.MRopeInterleaved {
		return fmt.Errorf("qwen3vl: config mrope_interleaved=false disagrees with manifest true")
	}
	return nil
}

func intSlicesEqual(a, b []int) bool {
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

// Engine is the thin Qwen3-VL wrapper. All inference/lifecycle methods
// (Generate, ExecutionInfo, Destroy) are promoted from the embedded generic
// runtime engine.
type Engine struct {
	*vlm.Engine
	systemPrompt string
	modelConfig  *ModelConfig
}

var _ vlm.Generator = (*Engine)(nil)

// New creates the generic vlm.Engine and validates config.json against the
// loaded artifact manifest. Any validation failure destroys the generic engine
// before returning an error.
func New(cfg Config) (*Engine, error) {
	base, err := vlm.New(cfg.Config)
	if err != nil {
		return nil, err
	}
	info := base.ModelInfo()
	mc, err := LoadModelConfig(info.ModelDir)
	if err != nil {
		_ = base.Destroy()
		return nil, err
	}
	if !cfg.SkipModelConfigValidation {
		if err := ValidateModelConfig(mc, info); err != nil {
			_ = base.Destroy()
			return nil, err
		}
	}
	return &Engine{Engine: base, systemPrompt: cfg.SystemPrompt, modelConfig: mc}, nil
}

// ModelConfig returns the parsed upstream config.json snapshot.
func (e *Engine) ModelConfig() *ModelConfig {
	if e == nil {
		return nil
	}
	return e.modelConfig
}

// BuildChatText assembles the exact single-turn Qwen3-VL chat prompt with the
// engine's configured system prompt. hasImage controls the vision block.
func (e *Engine) BuildChatText(userPrompt string, hasImage bool) (string, error) {
	sys := ""
	if e != nil {
		sys = e.systemPrompt
	}
	return vlm.BuildChatText(vlm.ChatTextInput{
		SystemPrompt: sys,
		UserPrompt:   userPrompt,
		HasImage:     hasImage,
	})
}

// ChatRequest is a single-turn Qwen3-VL chat request. Generation.Prompt must be
// empty: Chat assembles the chat-template prompt internally. A nil image yields
// a text-only prompt (no image block).
type ChatRequest struct {
	UserPrompt string
	Generation vlm.Request
}

// Chat runs one single-turn generation with the Qwen3-VL chat template. img may
// be nil for generic text-only generation.
func (e *Engine) Chat(ctx context.Context, img image.Image, req ChatRequest) (*vlm.GenerationResult, error) {
	if e == nil || e.Engine == nil {
		return nil, fmt.Errorf("qwen3vl: nil engine")
	}
	if req.Generation.Prompt != "" {
		return nil, fmt.Errorf("qwen3vl: ChatRequest.Generation.Prompt must be empty; Chat assembles the chat prompt internally")
	}
	prompt, err := e.BuildChatText(req.UserPrompt, img != nil)
	if err != nil {
		return nil, err
	}
	genReq := req.Generation
	genReq.Prompt = prompt
	return e.Generate(ctx, img, genReq)
}

// GenerateText is a convenience wrapper for text-only chat generation.
func (e *Engine) GenerateText(ctx context.Context, userPrompt string, gen vlm.Request) (*vlm.GenerationResult, error) {
	return e.Chat(ctx, nil, ChatRequest{UserPrompt: userPrompt, Generation: gen})
}
