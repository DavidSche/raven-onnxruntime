package vlm

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"runtime"
	"sort"
	"strconv"
	"strings"

	"github.com/DavidSche/raven-onnxruntime/vision/vlm/imageproc"
)

// SupportedVLMVersion is the only supported value of vlm.schema_version.
const SupportedVLMVersion = 1

// SupportedGraphContractVersion is the legacy/default value of
// vlm.graph_contract_version used by the published v3 artifacts. Version 3
// adds the vision premerge_features_0..3 outputs and the fp32 mask_decoder
// graph (Phase 2).
const SupportedGraphContractVersion = 3

// DynamicKVGraphContractVersion (v4) replaces the capacity-sized ScatterND KV
// update with exact-length Concat(past, updates, axis=2). The decoder's past
// KV inputs have length past_seq_len, present KV outputs have length
// past_seq_len+seq_len, and attention_mask has length past_seq_len+seq_len.
const DynamicKVGraphContractVersion = 4

// IsSupportedGraphContractVersion reports whether the runtime implements the
// decoder graph contract version.
func IsSupportedGraphContractVersion(v int) bool {
	return v == SupportedGraphContractVersion || v == DynamicKVGraphContractVersion
}

// supportedGraphLayout is the graph layout implemented by this runtime.
const supportedGraphLayout = "separate-embedding"

// manifestFile mirrors the RMP 1.0 manifest plus the VLM extension.
type manifestFile struct {
	FormatVersion string            `json:"format_version"`
	ModelType     string            `json:"model_type"`
	ModelVersion  string            `json:"model_version"`
	SubModels     map[string]string `json:"sub_models"`
	Params        struct {
		Precision    string `json:"precision"`
		MaxTextLen   int    `json:"max_text_len"`
		MaxNewTokens int    `json:"max_new_tokens"`
		MinPixels    int    `json:"min_pixels"`
		MaxPixels    int    `json:"max_pixels"`
		ThresholdVer string `json:"threshold_version"`
	} `json:"params"`
	VLM vlmManifest `json:"vlm"`
}

type vlmManifest struct {
	SchemaVersion        int                          `json:"schema_version"`
	ModelFamily          string                       `json:"model_family"`
	ModelRevision        string                       `json:"model_revision"`
	WeightsSHA256        string                       `json:"weights_sha256"`
	GraphContractVersion int                          `json:"graph_contract_version"`
	ExporterVersion      string                       `json:"exporter_version"`
	GitHead              string                       `json:"git_head"`
	Quantization         quantManifest                `json:"quantization"`
	RuntimeCompat        runtimeCompat                `json:"runtime_compat"`
	Capabilities         capabilityInfo               `json:"capabilities"`
	Safety               *safetyManifest              `json:"safety,omitempty"`
	Text                 textManifest                 `json:"text"`
	Vision               visionManifest               `json:"vision"`
	MaskDecoder          maskDecoderManifest          `json:"mask_decoder"`
	ImageProcessor       imageProcManifest            `json:"image_processor"`
	Generation           generationManifest           `json:"generation"`
	Graphs               graphsManifest               `json:"graphs"`
	Tokenizer            tokenizerManifest            `json:"tokenizer"`
	Processor            processorManifest            `json:"processor"`
	Files                map[string]manifestFileEntry `json:"files"`
}

type quantManifest struct {
	ActiveVariant string                  `json:"active_variant"`
	Variants      map[string]quantVariant `json:"variants"`
}

type quantVariant struct {
	Profile          string `json:"profile"`
	WeightDtype      string `json:"weight_dtype"`
	ActivationDtype  string `json:"activation_dtype"`
	Quantized        bool   `json:"quantized"`
	Verified         bool   `json:"verified"`
	ValidationReport string `json:"validation_report"`
	// VerifiedEPs optionally restricts where this variant is supported (for
	// example FP16 is verified on CUDA only). Empty means runtime_compat's
	// eps_verified governs.
	VerifiedEPs []string `json:"verified_execution_providers,omitempty"`
}

type runtimeCompat struct {
	MinORTVersion            string   `json:"min_ort_version"`
	ORTApiVersion            int      `json:"ort_api_version"`
	Platforms                []string `json:"platforms"`
	EPSVerified              []string `json:"eps_verified"`
	EPSM0ProbeVerified       []string `json:"eps_m0_probe_verified"`
	EPSIntended              []string `json:"eps_intended"`
	StrictEPFallbackDisabled bool     `json:"strict_ep_fallback_disabled"`
	EPNotes                  string   `json:"ep_notes"`
}

type capabilityInfo struct {
	Tasks               []string            `json:"tasks"`
	TaskEvidence        map[string][]string `json:"task_evidence"`
	MaxTextLen          int                 `json:"max_text_len"`
	SingleImageOnly     bool                `json:"single_image_only"`
	Video               bool                `json:"video"`
	MultiTurn           bool                `json:"multi_turn"`
	MaskDecoder         bool                `json:"mask_decoder"`
	ObjectHiddenPreNorm bool                `json:"object_hidden_pre_norm"`
	VerifiedPrecisions  []string            `json:"verified_precisions"`
	GraphLayouts        []string            `json:"graph_layouts"`
}

// safetyManifest is an optional explicit runtime safety envelope declared by
// an artifact. When present it replaces the structural params/capabilities
// upper bounds used for zero-value safety defaults; every value must stay
// within the structural manifest bounds. Frozen legacy artifacts without this
// block keep the recommended 12 GiB defaults from safety.go.
type safetyManifest struct {
	MaxImagePixels  int `json:"max_image_pixels"`
	MaxVisualTokens int `json:"max_visual_tokens"`
	MaxTextLen      int `json:"max_text_len"`
	MaxNewTokens    int `json:"max_new_tokens"`
}

type textManifest struct {
	HiddenSize         int     `json:"hidden_size"`
	NumLayers          int     `json:"num_layers"`
	NumAttentionHeads  int     `json:"num_attention_heads"`
	NumKeyValueHeads   int     `json:"num_key_value_heads"`
	HeadDim            int     `json:"head_dim"`
	VocabSize          int     `json:"vocab_size"`
	TieWordEmbeddings  bool    `json:"tie_word_embeddings"`
	RMSNormEps         float64 `json:"rms_norm_eps"`
	RopeTheta          float64 `json:"rope_theta"`
	EOSTokenIDs        []int   `json:"eos_token_ids"`
	PadTokenID         int     `json:"pad_token_id"`
	ImageTokenID       int     `json:"image_token_id"`
	VideoTokenID       int     `json:"video_token_id"`
	VisionStartTokenID int     `json:"vision_start_token_id"`
	VisionEndTokenID   int     `json:"vision_end_token_id"`
	ObjTokenID         int     `json:"obj_token_id"`
	BoxOpenTokenID     int     `json:"box_open_token_id"`
	BoxCloseTokenID    int     `json:"box_close_token_id"`
	RefOpenTokenID     int     `json:"ref_open_token_id"`
	RefCloseTokenID    int     `json:"ref_close_token_id"`
	MRopeSection       []int   `json:"mrope_section"`
	MRopeInterleaved   bool    `json:"mrope_interleaved"`
}

type visionManifest struct {
	PatchSize                int    `json:"patch_size"`
	MergeSize                int    `json:"merge_size"`
	TemporalPatchSize        int    `json:"temporal_patch_size"`
	HiddenSize               int    `json:"hidden_size"`
	IntermediateSize         int    `json:"intermediate_size"`
	Depth                    int    `json:"depth"`
	NumHeads                 int    `json:"num_heads"`
	OutHiddenSize            int    `json:"out_hidden_size"`
	NumPositionEmbeddings    int    `json:"num_position_embeddings"`
	HiddenAct                string `json:"hidden_act"`
	DeepstackVisualIndexes   []int  `json:"deepstack_visual_indexes"`
	DeepstackInjectDecLayers []int  `json:"deepstack_inject_decoder_layers"`
	PremergeFeatureLayers    []int  `json:"premerge_feature_layers"`
}

type maskDecoderManifest struct {
	Graph               string `json:"graph"`
	Blob                string `json:"blob"`
	Precision           string `json:"precision"`
	WeightsSHA256       string `json:"weights_sha256"`
	SegTokenID          int    `json:"seg_token_id"`
	SpatialMergeSize    int    `json:"spatial_merge_size"`
	CNNImageSize        int    `json:"cnn_image_size"`
	VisionFeatureLayers []int  `json:"vision_feature_layers"`
	HiddenDim           int    `json:"hidden_dim"`
	MaskFeatureDim      int    `json:"mask_feature_dim"`
	NumFourierFreqs     int    `json:"num_fourier_freqs"`
	CPUMemArena         bool   `json:"cpu_mem_arena"`
	CPUMemPattern       bool   `json:"cpu_mem_pattern"`
	ThresholdVersion    string `json:"threshold_version"`
	ValidationReport    string `json:"validation_report"`
	ExportRecord        string `json:"export_record"`
}

type imageProcManifest struct {
	Type               string    `json:"type"`
	MinPixels          int       `json:"min_pixels"`
	MaxPixels          int       `json:"max_pixels"`
	RescaleFactor      float64   `json:"rescale_factor"`
	ImageMean          []float64 `json:"image_mean"`
	ImageStd           []float64 `json:"image_std"`
	Resample           string    `json:"resample"`
	ResamplePillowCode int       `json:"resample_pillow_code"`
	PatchSize          int       `json:"patch_size"`
	MergeSize          int       `json:"merge_size"`
	TemporalPatchSize  int       `json:"temporal_patch_size"`
	SmartResizeFactor  int       `json:"smart_resize_factor"`
	PatchLayout        string    `json:"patch_layout"`
}

type generationManifest struct {
	MaxNewTokens      int     `json:"max_new_tokens"`
	Temperature       float64 `json:"temperature"`
	TopP              float64 `json:"top_p"`
	TopK              int     `json:"top_k"`
	RepetitionPenalty float64 `json:"repetition_penalty"`
	StopTokenIDs      []int   `json:"stop_token_ids"`
	EOSTokenIDs       []int   `json:"eos_token_ids"`
	PadTokenID        int     `json:"pad_token_id"`
	DoSample          bool    `json:"do_sample"`
}

type graphsManifest struct {
	EmbeddingMode string                       `json:"embedding_mode"`
	Opset         int                          `json:"opset"`
	Variants      map[string]map[string]string `json:"variants"`
}

type tokenizerManifest struct {
	TokenizerFile string `json:"tokenizer_file"`
	SHA256        string `json:"sha256"`
}

type processorManifest struct {
	ProcessorConfig string `json:"processor_config"`
	SHA256          string `json:"sha256"`
}

type manifestFileEntry struct {
	SHA256 string `json:"sha256"`
	Bytes  int64  `json:"bytes"`
}

// validatedManifest is the immutable, validated runtime view of manifest.json.
type validatedManifest struct {
	Path            string
	ModelDir        string
	SHA256          string
	ArtifactID      string
	Raw             *manifestFile
	ImageConfig     imageproc.Config
	TokenizerPath   string
	VisionPath      string
	EmbedPath       string
	DecoderPath     string
	MaskGraphPath   string
	HasMaskDecoder  bool
	Variant         string
	ActivationDType string
	VerifiedEPs     []string
}

// resolveVariantSelection implements the manifest quantization-variant
// selection contract (active variant, override, verified capability/flag,
// active-variant verification and activation dtype allow-list). It is pure so
// it can be unit-tested without loading ORT or model files.
func resolveVariantSelection(m *manifestFile, allowUnverified bool, variantOverride string) (variant string, qv quantVariant, activeVariant string, err error) {
	if len(m.VLM.Capabilities.VerifiedPrecisions) == 0 {
		return "", quantVariant{}, "", fmt.Errorf("vlm: manifest vlm.capabilities.verified_precisions is empty")
	}
	activeVariant = m.VLM.Quantization.ActiveVariant
	if activeVariant == "" {
		activeVariant = m.Params.Precision
	}
	variant = variantOverride
	if variant == "" {
		variant = activeVariant
	}
	if len(m.VLM.Quantization.Variants) == 0 {
		return "", quantVariant{}, "", fmt.Errorf("vlm: manifest vlm.quantization.variants is empty")
	}
	qv, ok := m.VLM.Quantization.Variants[variant]
	if !ok {
		return "", quantVariant{}, "", fmt.Errorf("vlm: unknown quantization variant %q (manifest variants: %v)", variant, sortedKeys(m.VLM.Quantization.Variants))
	}
	if !containsString(m.VLM.Capabilities.VerifiedPrecisions, variant) && !allowUnverified {
		return "", quantVariant{}, "", fmt.Errorf("vlm: precision %q is not listed in vlm.capabilities.verified_precisions %v (set AllowUnverified to override)", variant, m.VLM.Capabilities.VerifiedPrecisions)
	}
	if !qv.Verified && !allowUnverified {
		return "", quantVariant{}, "", fmt.Errorf("vlm: quantization variant %q is not verified in manifest (set AllowUnverified to override)", variant)
	}
	if aqv, ok := m.VLM.Quantization.Variants[activeVariant]; ok {
		if !aqv.Verified && !allowUnverified {
			return "", quantVariant{}, "", fmt.Errorf("vlm: active quantization variant %q is not verified in manifest (set AllowUnverified to override)", activeVariant)
		}
	}
	switch qv.ActivationDtype {
	case "float32", "float16":
	default:
		return "", quantVariant{}, "", fmt.Errorf("vlm: quantization variant %q has unsupported activation_dtype %q (want float32 or float16)", variant, qv.ActivationDtype)
	}
	return variant, qv, activeVariant, nil
}

func loadAndValidateManifest(modelDir string, skipHash bool, allowUnverified bool, variantOverride string) (*validatedManifest, error) {
	manifestPath := filepath.Join(modelDir, "manifest.json")
	raw, err := os.ReadFile(manifestPath)
	if err != nil {
		return nil, fmt.Errorf("vlm: read manifest: %w", err)
	}
	sum := sha256.Sum256(raw)
	manifestSHA := hex.EncodeToString(sum[:])

	var m manifestFile
	if err := json.Unmarshal(raw, &m); err != nil {
		return nil, fmt.Errorf("vlm: parse manifest.json: %w", err)
	}
	if m.FormatVersion != "1.0" {
		return nil, fmt.Errorf("vlm: unsupported manifest format_version %q (want %q)", m.FormatVersion, "1.0")
	}
	if m.ModelType != "vlm" {
		return nil, fmt.Errorf("vlm: unsupported model_type %q (want \"vlm\")", m.ModelType)
	}
	if m.VLM.SchemaVersion != SupportedVLMVersion {
		return nil, fmt.Errorf("vlm: unsupported vlm.schema_version %d (want %d)", m.VLM.SchemaVersion, SupportedVLMVersion)
	}
	if !IsSupportedGraphContractVersion(m.VLM.GraphContractVersion) {
		return nil, fmt.Errorf("vlm: unsupported graph_contract_version %d (want %d or %d)", m.VLM.GraphContractVersion, SupportedGraphContractVersion, DynamicKVGraphContractVersion)
	}
	if m.VLM.ModelFamily == "" {
		return nil, fmt.Errorf("vlm: manifest vlm.model_family is empty")
	}
	if m.Params.Precision == "" {
		return nil, fmt.Errorf("vlm: manifest params.precision is empty")
	}

	// Runtime compatibility must include the current platform and a minimum ORT
	// version/API version that the loaded ORT library can satisfy.
	minVersion, err := parseSemver(m.VLM.RuntimeCompat.MinORTVersion)
	if err != nil {
		return nil, fmt.Errorf("vlm: invalid runtime_compat.min_ort_version %q: %w", m.VLM.RuntimeCompat.MinORTVersion, err)
	}
	_ = minVersion // version check happens after borrowing the ORT engine
	if m.VLM.RuntimeCompat.ORTApiVersion <= 0 {
		return nil, fmt.Errorf("vlm: runtime_compat.ort_api_version must be positive, got %d", m.VLM.RuntimeCompat.ORTApiVersion)
	}
	if len(m.VLM.RuntimeCompat.Platforms) == 0 {
		return nil, fmt.Errorf("vlm: runtime_compat.platforms is empty")
	}
	platform := currentPlatform()
	if !containsString(m.VLM.RuntimeCompat.Platforms, platform) {
		return nil, fmt.Errorf("vlm: manifest runtime_compat.platforms %v does not include current platform %q", m.VLM.RuntimeCompat.Platforms, platform)
	}
	if !m.VLM.RuntimeCompat.StrictEPFallbackDisabled {
		return nil, fmt.Errorf("vlm: manifest runtime_compat.strict_ep_fallback_disabled must be true for VLM artifacts")
	}

	// Capabilities and precision verification.
	if len(m.VLM.Capabilities.VerifiedPrecisions) == 0 {
		return nil, fmt.Errorf("vlm: manifest vlm.capabilities.verified_precisions is empty")
	}
	variant, qv, activeVariant, err := resolveVariantSelection(&m, allowUnverified, variantOverride)
	if err != nil {
		return nil, err
	}
	layoutOK := false
	for _, layout := range m.VLM.Capabilities.GraphLayouts {
		if layout == supportedGraphLayout {
			layoutOK = true
		}
	}
	if !layoutOK {
		return nil, fmt.Errorf("vlm: manifest vlm.capabilities.graph_layouts %v does not support %q", m.VLM.Capabilities.GraphLayouts, supportedGraphLayout)
	}
	if m.VLM.Graphs.EmbeddingMode != "" && m.VLM.Graphs.EmbeddingMode != "separate" {
		return nil, fmt.Errorf("vlm: unsupported vlm.graphs.embedding_mode %q (want \"separate\")", m.VLM.Graphs.EmbeddingMode)
	}

	// Text/vision/processor contract validation.
	if err := validateTextManifest(&m); err != nil {
		return nil, err
	}
	if err := validateVisionManifest(&m); err != nil {
		return nil, err
	}
	if err := validateMaskDecoderManifest(&m); err != nil {
		return nil, err
	}
	if err := validateCapabilitiesManifest(&m); err != nil {
		return nil, err
	}
	imgCfg, err := validateImageProcessorManifest(&m)
	if err != nil {
		return nil, err
	}
	if err := validateSafetyManifest(&m, imgCfg); err != nil {
		return nil, err
	}
	if err := validateGenerationManifest(&m); err != nil {
		return nil, err
	}

	// Sub-model paths. The selected variant's graphs.variants entry wins; when
	// it is absent (legacy manifest or selecting the active variant) fall back
	// to the top-level sub_models entries.
	visionPath := m.SubModels["vision"]
	embedPath := m.SubModels["embed_tokens"]
	decoderPath := m.SubModels["decoder"]
	if m.VLM.Graphs.Variants != nil {
		if vmap, ok := m.VLM.Graphs.Variants[variant]; ok {
			if v := vmap["vision"]; v != "" {
				visionPath = v
			}
			if v := vmap["embed"]; v != "" {
				embedPath = v
			}
			if v := vmap["decoder"]; v != "" {
				decoderPath = v
			}
		} else if variant != activeVariant {
			return nil, fmt.Errorf("vlm: graphs.variants has no entry for selected variant %q", variant)
		}
	}
	for name, rel := range map[string]string{"vision": visionPath, "embed_tokens": embedPath, "decoder": decoderPath} {
		if rel == "" {
			return nil, fmt.Errorf("vlm: manifest sub_models.%s is empty", name)
		}
		if err := validateRelativePath(rel); err != nil {
			return nil, fmt.Errorf("vlm: manifest sub_models.%s: %w", name, err)
		}
	}

	tokenizerRel := m.VLM.Tokenizer.TokenizerFile
	if tokenizerRel == "" {
		return nil, fmt.Errorf("vlm: manifest vlm.tokenizer.tokenizer_file is empty")
	}
	if err := validateRelativePath(tokenizerRel); err != nil {
		return nil, fmt.Errorf("vlm: manifest vlm.tokenizer.tokenizer_file: %w", err)
	}

	// File list: verify existence, size and (unless disabled) SHA-256. The
	// listed sub-model and tokenizer files must be covered by the manifest file
	// table so integrity is not silently skipped.
	if len(m.VLM.Files) == 0 {
		return nil, fmt.Errorf("vlm: manifest vlm.files is empty")
	}
	requiredListed := []string{visionPath, embedPath, decoderPath, tokenizerRel}
	maskPath := ""
	if m.VLM.Capabilities.MaskDecoder {
		maskPath = m.VLM.MaskDecoder.Graph
		requiredListed = append(requiredListed, maskPath)
	}
	for _, rel := range requiredListed {
		key := filepath.ToSlash(rel)
		if _, ok := m.VLM.Files[key]; !ok {
			// Allow keys with backslashes or cleaned forms as long as the
			// canonical slash path is present.
			return nil, fmt.Errorf("vlm: manifest vlm.files does not list required file %q", key)
		}
	}
	for rel, entry := range m.VLM.Files {
		if err := validateRelativePath(rel); err != nil {
			return nil, fmt.Errorf("vlm: manifest vlm.files[%q]: %w", rel, err)
		}
		if entry.SHA256 == "" {
			return nil, fmt.Errorf("vlm: manifest vlm.files[%q].sha256 is empty", rel)
		}
		if _, err := hex.DecodeString(entry.SHA256); err != nil || len(entry.SHA256) != 64 {
			return nil, fmt.Errorf("vlm: manifest vlm.files[%q].sha256 is not a 64-char hex digest", rel)
		}
		if entry.Bytes < 0 {
			return nil, fmt.Errorf("vlm: manifest vlm.files[%q].bytes is negative", rel)
		}
		abs := filepath.Join(modelDir, filepath.FromSlash(rel))
		info, err := os.Stat(abs)
		if err != nil {
			return nil, fmt.Errorf("vlm: manifest file %q: %w", rel, err)
		}
		if info.IsDir() {
			return nil, fmt.Errorf("vlm: manifest file %q is a directory", rel)
		}
		if info.Size() != entry.Bytes {
			return nil, fmt.Errorf("vlm: manifest file %q size mismatch: got %d bytes, manifest says %d", rel, info.Size(), entry.Bytes)
		}
		if !skipHash {
			got, err := hashFileHex(abs)
			if err != nil {
				return nil, fmt.Errorf("vlm: hash %q: %w", rel, err)
			}
			if !strings.EqualFold(got, entry.SHA256) {
				return nil, fmt.Errorf("vlm: manifest file %q sha256 mismatch: got %s, manifest says %s", rel, got, entry.SHA256)
			}
		}
	}
	// Ensure graphs.variants agrees with sub_models for the manifest's active
	// variant (when no explicit override selected a different variant).
	if m.VLM.Graphs.Variants != nil && variant == activeVariant {
		if vpath, ok := m.VLM.Graphs.Variants[activeVariant]; ok {
			if v := vpath["vision"]; v != "" && filepath.ToSlash(v) != filepath.ToSlash(m.SubModels["vision"]) {
				return nil, fmt.Errorf("vlm: graphs variant vision %q disagrees with sub_models.vision %q", v, m.SubModels["vision"])
			}
			if v := vpath["embed"]; v != "" && filepath.ToSlash(v) != filepath.ToSlash(m.SubModels["embed_tokens"]) {
				return nil, fmt.Errorf("vlm: graphs variant embed %q disagrees with sub_models.embed_tokens %q", v, m.SubModels["embed_tokens"])
			}
			if v := vpath["decoder"]; v != "" && filepath.ToSlash(v) != filepath.ToSlash(m.SubModels["decoder"]) {
				return nil, fmt.Errorf("vlm: graphs variant decoder %q disagrees with sub_models.decoder %q", v, m.SubModels["decoder"])
			}
		}
	}
	// The selected variant's three paths must match graphs.variants too.
	if m.VLM.Graphs.Variants != nil {
		if vpath, ok := m.VLM.Graphs.Variants[variant]; ok {
			if v := vpath["vision"]; v != "" && filepath.ToSlash(v) != filepath.ToSlash(visionPath) {
				return nil, fmt.Errorf("vlm: selected variant vision %q disagrees with graph path %q", variant, visionPath)
			}
			if v := vpath["embed"]; v != "" && filepath.ToSlash(v) != filepath.ToSlash(embedPath) {
				return nil, fmt.Errorf("vlm: selected variant embed %q disagrees with graph path %q", variant, embedPath)
			}
			if v := vpath["decoder"]; v != "" && filepath.ToSlash(v) != filepath.ToSlash(decoderPath) {
				return nil, fmt.Errorf("vlm: selected variant decoder %q disagrees with graph path %q", variant, decoderPath)
			}
		}
	}

	artifactID := fmt.Sprintf("%s@%s#manifest-sha256:%s", m.VLM.ModelFamily, m.VLM.ModelRevision, manifestSHA)
	return &validatedManifest{
		Path:          manifestPath,
		ModelDir:      modelDir,
		SHA256:        manifestSHA,
		ArtifactID:    artifactID,
		Raw:           &m,
		ImageConfig:   imgCfg,
		TokenizerPath: filepath.Join(modelDir, filepath.FromSlash(tokenizerRel)),
		VisionPath:    filepath.Join(modelDir, filepath.FromSlash(visionPath)),
		EmbedPath:     filepath.Join(modelDir, filepath.FromSlash(embedPath)),
		DecoderPath:   filepath.Join(modelDir, filepath.FromSlash(decoderPath)),
		MaskGraphPath: func() string {
			if maskPath == "" {
				return ""
			}
			return filepath.Join(modelDir, filepath.FromSlash(maskPath))
		}(),
		HasMaskDecoder:  m.VLM.Capabilities.MaskDecoder,
		Variant:         variant,
		ActivationDType: qv.ActivationDtype,
		VerifiedEPs:     append([]string(nil), qv.VerifiedEPs...),
	}, nil
}

func sortedKeys[V any](m map[string]V) []string {
	keys := make([]string, 0, len(m))
	for k := range m {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	return keys
}

func validateTextManifest(m *manifestFile) error {
	t := &m.VLM.Text
	if t.HiddenSize <= 0 || t.NumLayers <= 0 || t.NumAttentionHeads <= 0 || t.NumKeyValueHeads <= 0 ||
		t.HeadDim <= 0 || t.VocabSize <= 0 {
		return fmt.Errorf("vlm: invalid vlm.text contract: hidden_size=%d num_layers=%d num_attention_heads=%d num_key_value_heads=%d head_dim=%d vocab_size=%d",
			t.HiddenSize, t.NumLayers, t.NumAttentionHeads, t.NumKeyValueHeads, t.HeadDim, t.VocabSize)
	}
	if t.NumKeyValueHeads > t.NumAttentionHeads {
		return fmt.Errorf("vlm: num_key_value_heads=%d exceeds num_attention_heads=%d", t.NumKeyValueHeads, t.NumAttentionHeads)
	}
	if t.NumAttentionHeads%t.NumKeyValueHeads != 0 {
		return fmt.Errorf("vlm: num_attention_heads=%d not divisible by num_key_value_heads=%d", t.NumAttentionHeads, t.NumKeyValueHeads)
	}
	// Qwen3-VL attention can have a query width (num_attention_heads*head_dim)
	// larger than the residual hidden size (for example Qwen3-VL-4B: 32*128 =
	// 4096 vs hidden_size 2560, with o_proj projecting back to 2560). The
	// runtime only needs head_dim/num_key_value_heads for KV shapes and
	// hidden_size for residual tensors, so do not require q_dim == hidden_size.
	if t.ObjTokenID < -1 {
		return fmt.Errorf("vlm: obj_token_id=%d must be >= -1 (-1 means the model has no <OBJ> token)", t.ObjTokenID)
	}
	if t.VideoTokenID < -1 {
		return fmt.Errorf("vlm: video_token_id=%d must be >= -1 (-1 means the model has no video token)", t.VideoTokenID)
	}
	if t.PadTokenID < 0 || t.ImageTokenID < 0 {
		return fmt.Errorf("vlm: token ids must be non-negative (pad=%d image=%d obj=%d)", t.PadTokenID, t.ImageTokenID, t.ObjTokenID)
	}
	tokenIDs := map[string]int{
		"pad_token_id": t.PadTokenID, "image_token_id": t.ImageTokenID,
		"vision_start_token_id": t.VisionStartTokenID, "vision_end_token_id": t.VisionEndTokenID,
	}
	// obj_token_id=-1 explicitly declares that the model family has no <OBJ>
	// token (generic Qwen3-VL); WeVisOne sets the real added-token id.
	if t.ObjTokenID >= 0 {
		tokenIDs["obj_token_id"] = t.ObjTokenID
	}
	// video_token_id is optional: 0 and -1 both mean "not declared" for
	// manifests written before video modalities were described, while a
	// positive id must remain inside the vocabulary.
	if t.VideoTokenID > 0 {
		tokenIDs["video_token_id"] = t.VideoTokenID
	}
	for name, id := range tokenIDs {
		if id >= t.VocabSize {
			return fmt.Errorf("vlm: %s=%d is outside vocab_size=%d", name, id, t.VocabSize)
		}
	}
	if len(t.MRopeSection) != 3 {
		return fmt.Errorf("vlm: mrope_section must have 3 entries, got %v", t.MRopeSection)
	}
	sum := 0
	for _, v := range t.MRopeSection {
		if v < 0 {
			return fmt.Errorf("vlm: mrope_section contains negative value %v", t.MRopeSection)
		}
		sum += v
	}
	if t.HeadDim%2 != 0 {
		return fmt.Errorf("vlm: head_dim=%d must be even for interleaved M-RoPE", t.HeadDim)
	}
	if sum != t.HeadDim/2 {
		return fmt.Errorf("vlm: mrope_section sum=%d must equal head_dim/2=%d for interleaved M-RoPE", sum, t.HeadDim/2)
	}
	if !t.MRopeInterleaved {
		return fmt.Errorf("vlm: mrope_interleaved must be true for declared graph contract")
	}
	if m.Params.MaxTextLen <= 0 || m.Params.MaxNewTokens <= 0 {
		return fmt.Errorf("vlm: params.max_text_len=%d and max_new_tokens=%d must be positive", m.Params.MaxTextLen, m.Params.MaxNewTokens)
	}
	if m.VLM.Capabilities.MaxTextLen != 0 && m.VLM.Capabilities.MaxTextLen != m.Params.MaxTextLen {
		return fmt.Errorf("vlm: capabilities.max_text_len=%d disagrees with params.max_text_len=%d", m.VLM.Capabilities.MaxTextLen, m.Params.MaxTextLen)
	}
	return nil
}

func validateVisionManifest(m *manifestFile) error {
	v := &m.VLM.Vision
	if v.PatchSize <= 0 || v.MergeSize <= 0 || v.TemporalPatchSize <= 0 || v.OutHiddenSize <= 0 {
		return fmt.Errorf("vlm: invalid vision geometry patch_size=%d merge_size=%d temporal_patch_size=%d out_hidden_size=%d",
			v.PatchSize, v.MergeSize, v.TemporalPatchSize, v.OutHiddenSize)
	}
	if v.OutHiddenSize != m.VLM.Text.HiddenSize {
		return fmt.Errorf("vlm: vision.out_hidden_size=%d disagrees with text.hidden_size=%d", v.OutHiddenSize, m.VLM.Text.HiddenSize)
	}
	if len(v.DeepstackVisualIndexes) != 3 {
		return fmt.Errorf("vlm: vision.deepstack_visual_indexes must have 3 entries, got %v", v.DeepstackVisualIndexes)
	}
	if len(v.DeepstackInjectDecLayers) != 3 {
		return fmt.Errorf("vlm: vision.deepstack_inject_decoder_layers must have 3 entries, got %v", v.DeepstackInjectDecLayers)
	}
	for k := 0; k < 3; k++ {
		if v.DeepstackInjectDecLayers[k] < 0 || v.DeepstackInjectDecLayers[k] >= m.VLM.Text.NumLayers {
			return fmt.Errorf("vlm: deepstack_inject_decoder_layers[%d]=%d outside decoder layers [0,%d)", k, v.DeepstackInjectDecLayers[k], m.VLM.Text.NumLayers)
		}
	}
	return nil
}

// validateMaskDecoderManifest enforces the graph-contract v3 mask decoder
// manifest section whenever capabilities.mask_decoder is declared. The
// official decoder is FP32 CPU-only with its 1024x1024 alpha cascade requiring
// both the CPU memory arena and memory pattern disabled.
func validateMaskDecoderManifest(m *manifestFile) error {
	if !m.VLM.Capabilities.MaskDecoder {
		return nil
	}
	md := &m.VLM.MaskDecoder
	if md.Graph == "" {
		return fmt.Errorf("vlm: manifest vlm.mask_decoder.graph is empty while capabilities.mask_decoder=true")
	}
	if err := validateRelativePath(md.Graph); err != nil {
		return fmt.Errorf("vlm: manifest vlm.mask_decoder.graph: %w", err)
	}
	if md.Precision != "fp32" {
		return fmt.Errorf("vlm: unsupported mask_decoder precision %q (want \"fp32\")", md.Precision)
	}
	if md.WeightsSHA256 == "" {
		return fmt.Errorf("vlm: manifest vlm.mask_decoder.weights_sha256 is empty")
	}
	if _, err := hex.DecodeString(md.WeightsSHA256); err != nil || len(md.WeightsSHA256) != 64 {
		return fmt.Errorf("vlm: manifest vlm.mask_decoder.weights_sha256 is not a 64-char hex digest")
	}
	if md.SegTokenID < 0 || md.SegTokenID >= m.VLM.Text.VocabSize || md.SegTokenID != m.VLM.Text.ObjTokenID {
		return fmt.Errorf("vlm: mask_decoder.seg_token_id=%d must equal text.obj_token_id=%d and be within vocab_size=%d",
			md.SegTokenID, m.VLM.Text.ObjTokenID, m.VLM.Text.VocabSize)
	}
	if md.SpatialMergeSize != m.VLM.Vision.MergeSize {
		return fmt.Errorf("vlm: mask_decoder.spatial_merge_size=%d disagrees with vision.merge_size=%d",
			md.SpatialMergeSize, m.VLM.Vision.MergeSize)
	}
	if md.CNNImageSize <= 0 {
		return fmt.Errorf("vlm: mask_decoder.cnn_image_size=%d must be positive", md.CNNImageSize)
	}
	if len(md.VisionFeatureLayers) != 4 {
		return fmt.Errorf("vlm: mask_decoder.vision_feature_layers must have 4 entries, got %v", md.VisionFeatureLayers)
	}
	if len(m.VLM.Vision.PremergeFeatureLayers) != len(md.VisionFeatureLayers) {
		return fmt.Errorf("vlm: vision.premerge_feature_layers %v must match mask_decoder.vision_feature_layers %v",
			m.VLM.Vision.PremergeFeatureLayers, md.VisionFeatureLayers)
	}
	for i, layer := range md.VisionFeatureLayers {
		if layer < 0 || layer >= m.VLM.Vision.Depth {
			return fmt.Errorf("vlm: mask_decoder.vision_feature_layers[%d]=%d outside vision depth %d", i, layer, m.VLM.Vision.Depth)
		}
		if m.VLM.Vision.PremergeFeatureLayers[i] != layer {
			return fmt.Errorf("vlm: vision.premerge_feature_layers %v disagrees with mask_decoder.vision_feature_layers %v",
				m.VLM.Vision.PremergeFeatureLayers, md.VisionFeatureLayers)
		}
	}
	if md.HiddenDim <= 0 || md.MaskFeatureDim <= 0 || md.NumFourierFreqs <= 0 {
		return fmt.Errorf("vlm: invalid mask_decoder dimensions hidden_dim=%d mask_feature_dim=%d num_fourier_freqs=%d",
			md.HiddenDim, md.MaskFeatureDim, md.NumFourierFreqs)
	}
	if md.CPUMemArena || md.CPUMemPattern {
		return fmt.Errorf("vlm: mask_decoder cpu_mem_arena=%t cpu_mem_pattern=%t must both be false", md.CPUMemArena, md.CPUMemPattern)
	}
	if strings.TrimSpace(md.ThresholdVersion) == "" {
		return fmt.Errorf("vlm: manifest vlm.mask_decoder.threshold_version is empty")
	}
	for name, rel := range map[string]string{
		"validation_report": md.ValidationReport,
		"export_record":     md.ExportRecord,
	} {
		if rel == "" {
			continue
		}
		if err := validateRelativePath(rel); err != nil {
			return fmt.Errorf("vlm: manifest vlm.mask_decoder.%s: %w", name, err)
		}
	}
	if sub := m.SubModels["mask_decoder"]; sub != "" && filepath.ToSlash(sub) != filepath.ToSlash(md.Graph) {
		return fmt.Errorf("vlm: sub_models.mask_decoder %q disagrees with vlm.mask_decoder.graph %q", sub, md.Graph)
	}
	return nil
}

func validateImageProcessorManifest(m *manifestFile) (imageproc.Config, error) {
	ip := &m.VLM.ImageProcessor
	// min_pixels/max_pixels must agree with params (single source of runtime
	// sizing policy).
	if ip.MinPixels <= 0 || ip.MaxPixels <= 0 {
		return imageproc.Config{}, fmt.Errorf("vlm: image_processor min_pixels=%d max_pixels=%d must be positive", ip.MinPixels, ip.MaxPixels)
	}
	if ip.MinPixels != m.Params.MinPixels || ip.MaxPixels != m.Params.MaxPixels {
		return imageproc.Config{}, fmt.Errorf("vlm: image_processor min/max pixels (%d/%d) disagree with params min/max pixels (%d/%d)",
			ip.MinPixels, ip.MaxPixels, m.Params.MinPixels, m.Params.MaxPixels)
	}
	v := &m.VLM.Vision
	if ip.PatchSize != 0 && ip.PatchSize != v.PatchSize {
		return imageproc.Config{}, fmt.Errorf("vlm: image_processor.patch_size=%d disagrees with vision.patch_size=%d", ip.PatchSize, v.PatchSize)
	}
	if ip.MergeSize != 0 && ip.MergeSize != v.MergeSize {
		return imageproc.Config{}, fmt.Errorf("vlm: image_processor.merge_size=%d disagrees with vision.merge_size=%d", ip.MergeSize, v.MergeSize)
	}
	if ip.TemporalPatchSize != 0 && ip.TemporalPatchSize != v.TemporalPatchSize {
		return imageproc.Config{}, fmt.Errorf("vlm: image_processor.temporal_patch_size=%d disagrees with vision.temporal_patch_size=%d", ip.TemporalPatchSize, v.TemporalPatchSize)
	}
	patch, merge, temporal := ip.PatchSize, ip.MergeSize, ip.TemporalPatchSize
	if patch == 0 {
		patch = v.PatchSize
	}
	if merge == 0 {
		merge = v.MergeSize
	}
	if temporal == 0 {
		temporal = v.TemporalPatchSize
	}
	factor := ip.SmartResizeFactor
	if factor == 0 {
		factor = patch * merge
	}
	if ip.Resample != "" && ip.Resample != "bicubic" {
		return imageproc.Config{}, fmt.Errorf("vlm: unsupported image_processor.resample %q (want \"bicubic\")", ip.Resample)
	}
	if ip.PatchLayout != "" && ip.PatchLayout != "block_y_block_x_intra_y_intra_x" {
		return imageproc.Config{}, fmt.Errorf("vlm: unsupported image_processor.patch_layout %q", ip.PatchLayout)
	}
	if len(ip.ImageMean) != 3 || len(ip.ImageStd) != 3 {
		return imageproc.Config{}, fmt.Errorf("vlm: image_processor.image_mean/std must have 3 entries, got %d/%d", len(ip.ImageMean), len(ip.ImageStd))
	}
	cfg := imageproc.Config{
		MinPixels:         ip.MinPixels,
		MaxPixels:         ip.MaxPixels,
		PatchSize:         patch,
		MergeSize:         merge,
		TemporalPatchSize: temporal,
		SmartResizeFactor: factor,
		RescaleFactor:     ip.RescaleFactor,
		ImageMean:         [3]float64{ip.ImageMean[0], ip.ImageMean[1], ip.ImageMean[2]},
		ImageStd:          [3]float64{ip.ImageStd[0], ip.ImageStd[1], ip.ImageStd[2]},
	}
	if err := cfg.Validate(); err != nil {
		return imageproc.Config{}, fmt.Errorf("vlm: image_processor: %w", err)
	}
	return cfg, nil
}

// validateSafetyManifest checks the optional vlm.safety declaration against
// the structural manifest bounds. The geometric visual-token maximum comes
// from the validated image processor so a declaration can never claim more
// visual tokens than max_image_pixels can produce.
func validateSafetyManifest(m *manifestFile, imgCfg imageproc.Config) error {
	s := m.VLM.Safety
	if s == nil {
		return nil
	}
	if s.MaxImagePixels <= 0 || s.MaxVisualTokens <= 0 || s.MaxTextLen <= 0 || s.MaxNewTokens <= 0 {
		return fmt.Errorf("vlm: safety limits must all be positive: max_image_pixels=%d max_visual_tokens=%d max_text_len=%d max_new_tokens=%d",
			s.MaxImagePixels, s.MaxVisualTokens, s.MaxTextLen, s.MaxNewTokens)
	}
	if s.MaxImagePixels > m.Params.MaxPixels {
		return fmt.Errorf("vlm: safety.max_image_pixels=%d exceeds params.max_pixels=%d", s.MaxImagePixels, m.Params.MaxPixels)
	}
	if s.MaxTextLen > m.Params.MaxTextLen {
		return fmt.Errorf("vlm: safety.max_text_len=%d exceeds params.max_text_len=%d", s.MaxTextLen, m.Params.MaxTextLen)
	}
	if s.MaxNewTokens > m.Params.MaxNewTokens {
		return fmt.Errorf("vlm: safety.max_new_tokens=%d exceeds params.max_new_tokens=%d", s.MaxNewTokens, m.Params.MaxNewTokens)
	}
	unit := imgCfg.PatchSize * imgCfg.MergeSize
	maxVisual := s.MaxImagePixels / (unit * unit)
	if maxVisual < 1 {
		maxVisual = 1
	}
	if s.MaxVisualTokens > maxVisual {
		return fmt.Errorf("vlm: safety.max_visual_tokens=%d exceeds geometric max %d for max_image_pixels=%d (unit=%d)",
			s.MaxVisualTokens, maxVisual, s.MaxImagePixels, unit)
	}
	return nil
}

func validateGenerationManifest(m *manifestFile) error {
	g := &m.VLM.Generation
	if g.MaxNewTokens <= 0 {
		g.MaxNewTokens = m.Params.MaxNewTokens
	}
	if g.MaxNewTokens <= 0 {
		return fmt.Errorf("vlm: generation.max_new_tokens must be positive")
	}
	if g.Temperature < 0 {
		return fmt.Errorf("vlm: generation.temperature=%g must be >= 0", g.Temperature)
	}
	if g.TopP < 0 || g.TopP > 1 {
		return fmt.Errorf("vlm: generation.top_p=%g must be in [0,1]", g.TopP)
	}
	if g.TopK < 0 {
		return fmt.Errorf("vlm: generation.top_k=%d must be >= 0", g.TopK)
	}
	if g.RepetitionPenalty <= 0 {
		return fmt.Errorf("vlm: generation.repetition_penalty=%g must be > 0", g.RepetitionPenalty)
	}
	if len(g.StopTokenIDs) == 0 {
		if len(g.EOSTokenIDs) > 0 {
			g.StopTokenIDs = append([]int(nil), g.EOSTokenIDs...)
		} else {
			return fmt.Errorf("vlm: generation.stop_token_ids is empty")
		}
	}
	for _, id := range g.StopTokenIDs {
		if id < 0 || id >= m.VLM.Text.VocabSize {
			return fmt.Errorf("vlm: generation.stop_token_ids contains out-of-range id %d (vocab_size=%d)", id, m.VLM.Text.VocabSize)
		}
	}
	return nil
}

func validateRelativePath(rel string) error {
	if rel == "" {
		return fmt.Errorf("path is empty")
	}
	if filepath.IsAbs(rel) || filepath.VolumeName(rel) != "" || strings.HasPrefix(rel, "/") || strings.HasPrefix(rel, `\`) {
		return fmt.Errorf("path %q must be relative to the model directory", rel)
	}
	clean := filepath.Clean(filepath.FromSlash(rel))
	if clean == "." || clean == ".." || strings.HasPrefix(clean, ".."+string(filepath.Separator)) {
		return fmt.Errorf("path %q escapes the model directory", rel)
	}
	return nil
}

func containsString(items []string, want string) bool {
	for _, item := range items {
		if item == want {
			return true
		}
	}
	return false
}

func currentPlatform() string {
	arch := runtime.GOARCH
	switch arch {
	case "amd64":
		arch = "x64"
	case "386":
		arch = "x86"
	}
	return runtime.GOOS + "-" + arch
}

type semver [3]int

func parseSemver(s string) (semver, error) {
	var v semver
	parts := strings.Split(strings.TrimSpace(s), ".")
	if len(parts) < 2 || len(parts) > 3 {
		return v, fmt.Errorf("expected major.minor[.patch]")
	}
	for i, p := range parts {
		// Ignore any pre-release suffix on the patch component.
		if i == 2 {
			if idx := strings.IndexAny(p, "-+"); idx >= 0 {
				p = p[:idx]
			}
		}
		if p == "" {
			return v, fmt.Errorf("empty component")
		}
		n, err := strconv.Atoi(p)
		if err != nil || n < 0 {
			return v, fmt.Errorf("invalid component %q", p)
		}
		v[i] = n
	}
	return v, nil
}

func compareSemver(a, b semver) int {
	for i := 0; i < 3; i++ {
		if a[i] < b[i] {
			return -1
		}
		if a[i] > b[i] {
			return 1
		}
	}
	return 0
}

func hashFileHex(path string) (string, error) {
	f, err := os.Open(path)
	if err != nil {
		return "", err
	}
	defer func() { _ = f.Close() }()
	h := sha256.New()
	if _, err := io.Copy(h, f); err != nil {
		return "", err
	}
	return hex.EncodeToString(h.Sum(nil)), nil
}
