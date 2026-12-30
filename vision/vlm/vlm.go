// Package vlm defines the model-agnostic public contract for vision-language
// model inference in raven-onnxruntime.
//
// The package root deliberately contains only shared types and context-limit
// helpers. Tokenizer, image processing, M-RoPE and model-specific helpers live
// in subpackages; runtime/session orchestration is implemented in M3.
package vlm

import (
	"context"
	"fmt"
	"image"
	"time"
)

// ExecutionPolicy controls how an engine chooses its ONNX Runtime execution
// providers.
type ExecutionPolicy string

const (
	// ExecutionAuto prefers GPU and falls back to CPU on initialization
	// failure, recording the reason in ExecutionInfo.FallbackReason.
	ExecutionAuto ExecutionPolicy = "auto"
	// ExecutionRequireGPU fails instead of falling back when any GPU
	// prerequisite is unavailable.
	ExecutionRequireGPU ExecutionPolicy = "require_gpu"
	// ExecutionCPUOnly never loads a GPU execution provider.
	ExecutionCPUOnly ExecutionPolicy = "cpu_only"
)

// Reserved error values used by the engine lifecycle. They are declared here
// so model wrappers can use a single contract once the runtime is wired in M3.
var (
	// ErrEngineDestroyed is returned by Generate after Destroy.
	ErrEngineDestroyed = vlmError("vlm: engine destroyed")
	// ErrMaskDecoderUnavailable is returned when mask feature collection or
	// mask decoding is requested but the manifest does not declare a verified
	// mask decoder (capabilities.mask_decoder=false).
	ErrMaskDecoderUnavailable = vlmError("vlm: mask decoder unavailable")
	// ErrMaskDecodeOutOfMemory is returned when the mask decoder ORT run fails
	// with a device/host allocation failure. Callers should reduce
	// Config.MaskDecodeChunkSize (1 is the verified OOM-safe CUDA setting) and
	// retry; the original ORT error remains wrapped.
	ErrMaskDecodeOutOfMemory = vlmError("vlm: mask decoder out of memory")
	// ErrObjectHiddenUnavailable is returned when pre-norm <OBJ> hidden states
	// are requested but the manifest declares capabilities.object_hidden_pre_norm=false
	// or declares no <OBJ> token (vlm.text.obj_token_id < 0).
	ErrObjectHiddenUnavailable = vlmError("vlm: object hidden pre-norm unavailable")
)

type vlmError string

func (e vlmError) Error() string { return string(e) }

// Request describes one generation request. Prompt is already assembled text
// (for task helpers, build it with vision/wevisone).
type Request struct {
	Prompt            string
	MaxNewTokens      int
	Temperature       float32
	TopK              int
	TopP              float32
	RepetitionPenalty float32
	Seed              int64
	StopTokenIDs      []int
	// CollectObjectHidden captures the last decoder layer hidden state before
	// the final RMSNorm at each generated <OBJ> token. Requesting it when the
	// manifest declares capabilities.object_hidden_pre_norm=false or declares
	// no <OBJ> token fails with ErrObjectHiddenUnavailable.
	CollectObjectHidden bool
	// CollectMaskFeatures captures the vision pre-merge feature maps and the
	// <OBJ> pre-norm hidden states required by DecodeMasks. It implies
	// CollectObjectHidden. Requesting it when the manifest declares
	// capabilities.mask_decoder=false fails with ErrMaskDecoderUnavailable.
	CollectMaskFeatures bool
}

// FinishReason reports why generation stopped.
type FinishReason string

const (
	FinishStop      FinishReason = "stop"
	FinishMaxTokens FinishReason = "max_new_tokens"
	FinishCancelled FinishReason = "cancelled"
)

// Usage records token counts and phase timings for a generation request.
type Usage struct {
	PromptTokens    int
	GeneratedTokens int
	ImageTokens     int
	PrefillChunks   int
	PrefillDuration time.Duration
	DecodeDuration  time.Duration
}

// ObjectHidden captures the last decoder layer hidden state before the final
// RMSNorm at an <OBJ> token position.
type ObjectHidden struct {
	TokenIndex int
	Hidden     []float32
}

// VisionFeatureMap is a CHW float32 feature map from the vision encoder.
// Data is row-major [Channels][Height][Width], matching the ONNX
// premerge_features_K [1, Channels, Height, Width] output.
type VisionFeatureMap struct {
	Channels int
	Height   int
	Width    int
	Data     []float32
}

// MaskMap is one post-processed instance alpha-matte probability map at the
// original image resolution. Box is the normalized xyxy box used to condition
// the mask decoder; Probabilities is row-major [Height][Width] in [0,1].
type MaskMap struct {
	Box           [4]float64
	Width         int
	Height        int
	Probabilities []float32
}

// MaskDecodeInput carries the inputs of the WeVisOne mask decoder. Boxes and
// ObjectHiddens must have the same length Q and pair in response order;
// PremergeFeatures are the four maps from GenerationResult.PremergeFeatures.
type MaskDecodeInput struct {
	Image            image.Image
	Boxes            [][4]float64
	ObjectHiddens    []ObjectHidden
	PremergeFeatures []VisionFeatureMap
}

// GenerationResult is the model-agnostic output of Generate.
type GenerationResult struct {
	Text          string
	TokenIDs      []int
	FinishReason  FinishReason
	Usage         Usage
	ObjectHiddens []ObjectHidden
	// PremergeFeatures holds the four CHW pre-merge ViT feature maps in
	// manifest vision_feature_layers order when Request.CollectMaskFeatures
	// was set; it is nil otherwise.
	PremergeFeatures []VisionFeatureMap
}

// ExecutionInfo records the actual runtime backend chosen for an engine.
type ExecutionInfo struct {
	Policy             ExecutionPolicy
	Provider           string
	ORTReportedVersion string
	CUDAInitialized    bool
	// StrictEP is true when no silent CPU fallback occurred: vision was
	// created with session.disable_cpu_ep_fallback=1, the decoder passed
	// CUDA shape-metadata certification, and any CPU embed_tokens session was
	// an explicit Config.EmbedOnGPU=false placement choice.
	StrictEP        bool
	VisionProvider  string
	EmbedProvider   string
	DecoderProvider string
	// MaskProvider is "cpu" (default FP32 CPU session) or "cuda" (explicit
	// Config.MaskDecodeProvider opt-in, certified at first decode) when the
	// manifest declares a verified mask decoder session, else "".
	MaskProvider string
	// MaskDecodeChunkSize is the effective maximum number of <OBJ> queries per
	// mask_decoder ORT run (the configured value, or DefaultMaskDecodeChunkSize
	// when unset). It is 0 when the manifest has no mask decoder session.
	MaskDecodeChunkSize  int
	FallbackReason       string
	ModelArtifactID      string
	GraphContractVersion string
	Variant              string
	ActivationDType      string
}

// ModelInfo is the runtime metadata exposed by an Engine for generic model
// wrappers (for example vision/qwen3vl). It is derived from the validated
// manifest and never mutates runtime state.
type ModelInfo struct {
	ModelDir             string
	ModelFamily          string
	ModelRevision        string
	ArtifactID           string
	Variant              string
	ActivationDType      string
	GraphContractVersion int
	MaxTextLen           int
	MaxNewTokens         int
	MinPixels            int
	MaxPixels            int

	HiddenSize         int
	NumLayers          int
	NumAttentionHeads  int
	NumKeyValueHeads   int
	HeadDim            int
	VocabSize          int
	PadTokenID         int
	ImageTokenID       int
	ObjTokenID         int
	VisionStartTokenID int
	VisionEndTokenID   int
	MRopeSection       []int
	MRopeInterleaved   bool

	VisionOutHiddenSize          int
	DeepstackVisualIndexes       []int
	DeepstackInjectDecoderLayers []int
	VerifiedTasks                []string

	MaskDecoder             bool
	MaskCNNImageSize        int
	MaskVisionFeatureLayers []int
}

// Generator is the model-agnostic generation interface shared by WeVisOne and
// generic Qwen3-VL text generation.
type Generator interface {
	Generate(ctx context.Context, img image.Image, req Request) (*GenerationResult, error)
	ExecutionInfo() ExecutionInfo
	Destroy() error
}

// ContextLimitError is returned before inference when the expanded prompt and
// requested generation budget cannot fit in the model's text context window.
// It never truncates input silently.
type ContextLimitError struct {
	PromptTokens int
	ImageTokens  int
	MaxNewTokens int
	MaxTextLen   int
}

// Total returns promptTokens + imageTokens + maxNewTokens.
func (e *ContextLimitError) Total() int {
	return e.PromptTokens + e.ImageTokens + e.MaxNewTokens
}

func (e *ContextLimitError) Error() string {
	return fmt.Sprintf(
		"vlm: context length limit exceeded: prompt_tokens=%d + image_tokens=%d + max_new_tokens=%d = %d exceeds max_text_len=%d",
		e.PromptTokens, e.ImageTokens, e.MaxNewTokens, e.Total(), e.MaxTextLen,
	)
}

// CheckContextLimit validates prompt_tokens + image_tokens + max_new_tokens
// against maxTextLen (manifest max_text_len, 8192 for WeVisOne-VL-2B).
//
// Text prompt tokens are the non-image tokens of the expanded sequence;
// imageTokens is the number of visual placeholder tokens (grid patches after
// merge). The check must run before any prefill work.
func CheckContextLimit(promptTokens, imageTokens, maxNewTokens, maxTextLen int) error {
	if promptTokens < 0 || imageTokens < 0 || maxNewTokens < 0 || maxTextLen <= 0 {
		return fmt.Errorf("vlm: invalid context limit inputs: prompt_tokens=%d image_tokens=%d max_new_tokens=%d max_text_len=%d",
			promptTokens, imageTokens, maxNewTokens, maxTextLen)
	}
	total := int64(promptTokens) + int64(imageTokens) + int64(maxNewTokens)
	if total > int64(maxTextLen) {
		return &ContextLimitError{
			PromptTokens: promptTokens,
			ImageTokens:  imageTokens,
			MaxNewTokens: maxNewTokens,
			MaxTextLen:   maxTextLen,
		}
	}
	return nil
}
