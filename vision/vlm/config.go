package vlm

import (
	"fmt"
	"os"
	"path/filepath"
	"runtime"

	"github.com/DavidSche/raven-onnxruntime/ort"
)

// MaskDecodeProviderCPU keeps the manifest-verified FP32 mask_decoder session
// on the CPU execution provider (the default and graph-contract v3 baseline).
const MaskDecodeProviderCPU = "cpu"

// MaskDecodeProviderCUDA opts the FP32 mask_decoder session onto the CUDA
// execution provider. ORT still routes small scalar/int64 shape-metadata nodes
// to the CPU EP; the session is certified at first decode by profiling plus EP
// graph-assignment checks. This is explicitly opt-in and requires CUDA.
const MaskDecodeProviderCUDA = "cuda"

// Config configures the generic Qwen3-VL ONNX runtime.
//
// DefaultConfig returns library defaults; callers normally only need to set
// ModelDir and optionally OnnxRuntimeLibPath / CUDAProviderLibPath. Unlike the
// legacy detection OnnxConfig, this runtime never silently falls back to CPU
// when ExecutionRequireGPU is requested.
type Config struct {
	// ModelDir is the directory containing manifest.json and the model files.
	// When empty, New falls back to RAVEN_VLM_MODEL_DIR.
	ModelDir string

	// OnnxRuntimeLibPath is the path to the ONNX Runtime shared library.
	OnnxRuntimeLibPath string

	// CUDAProviderLibPath is the path to the CUDA execution-provider shared
	// library (onnxruntime_providers_cuda.dll/.so). When empty it is derived
	// from the directory of OnnxRuntimeLibPath.
	CUDAProviderLibPath string

	// Policy selects the execution-provider policy. The zero value means
	// ExecutionAuto.
	Policy ExecutionPolicy

	// ApiVersion requests a specific ONNX Runtime C API version. Zero means the
	// library default.
	ApiVersion ort.ApiVersion

	// NumThreads configures intra-op CPU threads. Values <= 0 use 1.
	NumThreads int

	// DisableMemPattern disables ORT memory pattern optimization. It defaults
	// to true in DefaultConfig: with dynamic-shape VLM decoder graphs, ORT's
	// CUDA memory pattern can reserve a power-of-two workspace large enough to
	// exhaust a 12 GB GPU during session initialization. Enable it explicitly
	// for CPU-only benchmarking, or when measuring the M4 MemPattern A/B gate.
	DisableMemPattern bool

	// EmbedOnGPU runs embed_tokens.onnx on the CUDA EP as well. The default
	// (false) keeps the pure table-lookup embedding graph on CPU: the FP32
	// embedding matrix is 1.16 GiB and does not need to be loaded onto the GPU
	// to achieve GPU decoding, while the vision and decoder sessions remain
	// required to run on CUDA under ExecutionRequireGPU.
	EmbedOnGPU bool

	// EnableCpuMemArena controls the CPU memory arena.
	EnableCpuMemArena bool

	// SkipFileHashVerify skips SHA-256 verification of manifest-listed files.
	// It is intended for development/fixture use only; file existence and size
	// checks still run.
	SkipFileHashVerify bool

	// Variant selects a quantization variant listed in manifest
	// vlm.quantization.variants (for example "fp32" or "fp16"). Empty selects
	// vlm.quantization.active_variant. Selecting a variant not marked verified
	// fails unless AllowUnverified is true.
	Variant string

	// AllowUnverified permits loading a precision/variant that the manifest has
	// not marked as verified. Production callers should leave this false.
	AllowUnverified bool

	// PrefillChunkTokens bounds the number of prompt tokens fed to one decoder
	// prefill run. Long prompts are split into consecutive chunks that share
	// the same capacity-sized KV cache; chunking reduces peak decoder
	// activation memory (especially the [S,V] lm_head projection and [S,T]
	// attention scores) without changing the graph contract or output tokens.
	// Values <= 0 select DefaultPrefillChunkTokens; negative values are
	// rejected.
	PrefillChunkTokens int

	// MaskDecodeChunkSize bounds the number of <OBJ> queries passed to one
	// mask_decoder ORT run. The graph materializes [Q,64,1024,1024]
	// intermediates, so decoding all queries at once can exhaust host memory
	// for hallucinated high-Q responses (for example 49 boxes). Queries above
	// this limit are decoded in consecutive chunks that share the same CNN and
	// premerge feature tensors; results are appended in original query order so
	// Q <= chunk keeps the historical single-run path. Because the decoder
	// transformer self-attends across the query dimension, queries separated by
	// a chunk boundary no longer attend to each other; this matches the official
	// engine's decoder_batch_size loop semantics (upstream default 16) and is a
	// deliberate bounded-memory tradeoff above the chunk limit. Values <= 0
	// select DefaultMaskDecodeChunkSize; negative values are rejected. The
	// default is kept provider-independent for output compatibility; when
	// MaskDecodeProvider is "cuda", the hybrid session's high-resolution refine
	// path spills/OOMs above small Q under concurrent vision/decoder memory
	// (Q=6+ measured ~17s or slower, Q=16 fails allocating a 3 GiB tensor), so
	// set MaskDecodeChunkSize=1 for CUDA mask decoding.
	MaskDecodeChunkSize int

	// MaskDecodeThreads overrides the intra-op CPU thread count for the FP32
	// CPU mask decoder session. Values <= 0 inherit NumThreads (which itself
	// defaults to 1); negative values are rejected. Other sessions keep using
	// NumThreads so this knob only affects mask decoding latency.
	MaskDecodeThreads int

	// MaskDecodeProvider selects the execution provider for the FP32
	// mask_decoder session: "" or "cpu" keeps the historical CPU EP session
	// (default), while "cuda" opts into CUDA EP execution for the same FP32
	// graph and weights. "cuda" requires CUDA to be available and is rejected
	// with ExecutionCPUOnly; the opt-in session is certified on first decode by
	// EP graph assignment plus profiling (all compute nodes on CUDA, only small
	// scalar/int64/bool shape-metadata nodes on CPU), and fails closed without
	// returning masks if certification fails. The CUDA EP introduces small
	// numerical differences within the manifest M6 thresholds (probability
	// max_abs up to 0.005, mask IoU >= 0.995); the default CPU path preserves
	// the historical 2e-3 golden-parity gate. For CUDA, additionally set
	// MaskDecodeChunkSize=1 (the verified OOM-safe setting); see
	// MaskDecodeChunkSize.
	MaskDecodeProvider string

	// Optional runtime safety envelope. Zero values select the recommended
	// 12 GiB defaults in safety.go (or the manifest value when stricter):
	// MaxImagePixels=1478656 (1216x1216), MaxVisualTokens=1444,
	// MaxTextLen=8192 (verified 8190 prompt + 2 decode with default chunked
	// prefill), MaxNewTokens=manifest max_new_tokens (4096). Requests above these limits
	// fail closed with typed errors before inference; inputs are never silently
	// truncated or downscaled. Values above the manifest structural limits are
	// rejected by New.
	MaxImagePixels  int
	MaxVisualTokens int
	MaxTextLen      int
	MaxNewTokens    int

	// recordEPGraph is a benchmark/test hook that records pre-optimization EP
	// graph assignment metadata for all three sessions. It does not change
	// execution providers or numerical behavior.
	recordEPGraph bool
}

// DefaultConfig returns the default runtime configuration.
func DefaultConfig() Config {
	return Config{
		OnnxRuntimeLibPath: ort.DefaultLibraryPath(),
		Policy:             ExecutionAuto,
		NumThreads:         1,
		DisableMemPattern:  true,
	}
}

// Validate checks configuration fields that do not require touching disk or
// ONNX Runtime.
func (c Config) Validate() error {
	switch c.Policy {
	case "", ExecutionAuto, ExecutionRequireGPU, ExecutionCPUOnly:
	default:
		return fmt.Errorf("vlm: unknown execution policy %q", c.Policy)
	}
	if c.NumThreads < 0 {
		return fmt.Errorf("vlm: NumThreads must be >= 0, got %d", c.NumThreads)
	}
	if c.PrefillChunkTokens < 0 {
		return fmt.Errorf("vlm: PrefillChunkTokens must be >= 0, got %d", c.PrefillChunkTokens)
	}
	if c.MaskDecodeChunkSize < 0 {
		return fmt.Errorf("vlm: MaskDecodeChunkSize must be >= 0, got %d", c.MaskDecodeChunkSize)
	}
	if c.MaskDecodeThreads < 0 {
		return fmt.Errorf("vlm: MaskDecodeThreads must be >= 0, got %d", c.MaskDecodeThreads)
	}
	switch c.MaskDecodeProvider {
	case "", MaskDecodeProviderCPU, MaskDecodeProviderCUDA:
	default:
		return fmt.Errorf("vlm: unknown MaskDecodeProvider %q", c.MaskDecodeProvider)
	}
	if c.MaskDecodeProvider == MaskDecodeProviderCUDA && c.Policy == ExecutionCPUOnly {
		return fmt.Errorf("vlm: MaskDecodeProvider=%q is incompatible with ExecutionCPUOnly policy", c.MaskDecodeProvider)
	}
	if c.MaxImagePixels < 0 || c.MaxVisualTokens < 0 || c.MaxTextLen < 0 || c.MaxNewTokens < 0 {
		return fmt.Errorf("vlm: safety limits must be >= 0 (got MaxImagePixels=%d MaxVisualTokens=%d MaxTextLen=%d MaxNewTokens=%d)",
			c.MaxImagePixels, c.MaxVisualTokens, c.MaxTextLen, c.MaxNewTokens)
	}
	return nil
}

// maskDecodeProvider returns the effective mask decoder provider ("cpu" when
// unset).
func (c Config) maskDecodeProvider() string {
	if c.MaskDecodeProvider == "" {
		return MaskDecodeProviderCPU
	}
	return c.MaskDecodeProvider
}

// resolveModelDir resolves an explicit ModelDir or the RAVEN_VLM_MODEL_DIR
// environment variable.
func (c Config) resolveModelDir() (string, error) {
	dir := c.ModelDir
	if dir == "" {
		dir = os.Getenv("RAVEN_VLM_MODEL_DIR")
	}
	if dir == "" {
		return "", fmt.Errorf("vlm: ModelDir is empty (set Config.ModelDir or RAVEN_VLM_MODEL_DIR)")
	}
	abs, err := filepath.Abs(dir)
	if err != nil {
		return "", fmt.Errorf("vlm: resolve ModelDir %q: %w", dir, err)
	}
	return abs, nil
}

// resolveCUDAProviderLib derives the CUDA EP provider library path when the
// user did not provide one explicitly.
func (c Config) resolveCUDAProviderLib() (string, error) {
	if c.CUDAProviderLibPath != "" {
		return c.CUDAProviderLibPath, nil
	}
	if c.OnnxRuntimeLibPath == "" {
		return "", fmt.Errorf("vlm: cannot derive CUDA provider library path: OnnxRuntimeLibPath is empty")
	}
	dir := filepath.Dir(c.OnnxRuntimeLibPath)
	name := ""
	switch runtime.GOOS {
	case "windows":
		name = "onnxruntime_providers_cuda.dll"
	case "linux":
		name = "libonnxruntime_providers_cuda.so"
	default:
		return "", fmt.Errorf("vlm: CUDA execution provider library discovery is unsupported on %s", runtime.GOOS)
	}
	return filepath.Join(dir, name), nil
}
