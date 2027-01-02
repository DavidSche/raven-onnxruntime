// Package parity evaluates the frozen VLM tokenizer and preprocessing parity
// contracts. It uses only pure-Go implementations from vision/vlm/tokenizer
// and vision/vlm/imageproc; no ONNX Runtime or model weights are required for
// synthetic/fixture checks, while the real tokenizer parity check consumes the
// published WeVisOne-VL-2B tokenizer.json artifact.
package parity

const (
	// ReportSchema is the schema version of the phase64 unified parity report.
	ReportSchema = "m64-vlm-contract-parity-v1"
	// ReportTool identifies the runner that writes the frozen report.
	ReportTool = "tools/vlm_m64/vlmcontract"
	// PreprocessEdgesSchema is the schema version of preprocess_edges.json.
	PreprocessEdgesSchema = "m64-preprocess-edges-v1"
)

// FileRef records path, byte size and SHA-256 of an input file.
type FileRef struct {
	Path   string `json:"path"`
	Bytes  int64  `json:"bytes"`
	SHA256 string `json:"sha256"`
}

// Sources pins every input consumed by the phase64 runner.
type Sources struct {
	RealTokenizer      FileRef `json:"real_tokenizer"`
	TokenizerGolden    FileRef `json:"tokenizer_golden"`
	TokenizerFuzz      FileRef `json:"tokenizer_fuzz"`
	ImageprocGolden    FileRef `json:"imageproc_golden"`
	PreprocessEdges    FileRef `json:"preprocess_edges"`
	M1Golden           FileRef `json:"m1_golden"`
	M1ManifestPrompt   FileRef `json:"m1_manifest_prompt"`
	SyntheticTokenizer FileRef `json:"synthetic_tokenizer"`
	SyntheticGolden    FileRef `json:"synthetic_golden"`
}

// TokenizerCheck summarizes real artifact tokenizer parity.
type TokenizerCheck struct {
	VocabSize         int   `json:"vocab_size"`
	BaseVocabMaxID    int   `json:"base_vocab_max_id"`
	AddedTokenCount   int   `json:"added_token_count"`
	SpecialAddedCount int   `json:"special_added_count"`
	AddedFailures     int   `json:"added_failures"`
	AddedTokenChecks  int   `json:"added_token_checks"`
	GoldenCases       int   `json:"golden_cases"`
	FuzzSeed          int64 `json:"fuzz_seed"`
	FuzzCases         int   `json:"fuzz_cases"`
	Mismatches        int   `json:"mismatches"`
}

// TokenizerSyntheticCheck summarizes the committed synthetic tokenizer fixture
// check that is recomputed by CI without any external model artifact.
type TokenizerSyntheticCheck struct {
	VocabSize         int `json:"vocab_size"`
	AddedTokenCount   int `json:"added_token_count"`
	SpecialAddedCount int `json:"special_added_count"`
	AddedTokenChecks  int `json:"added_token_checks"`
	GoldenCases       int `json:"golden_cases"`
	DecodeCases       int `json:"decode_cases"`
	Mismatches        int `json:"mismatches"`
}

// TokenizerSection combines frozen real-artifact evidence and the CI-runnable
// synthetic fixture check.
type TokenizerSection struct {
	Real      TokenizerCheck          `json:"real"`
	Synthetic TokenizerSyntheticCheck `json:"synthetic"`
}

// CheckSummary is a deterministic digest over one preprocessing contract group.
type CheckSummary struct {
	Cases        int    `json:"cases"`
	Passed       int    `json:"passed"`
	DigestSHA256 string `json:"digest_sha256"`
}

// SmartSummary covers both the Pillow-derived smart_resize golden cases and
// the phase64 boundary/error edge cases.
type SmartSummary struct {
	GoldenCases  int    `json:"golden_cases"`
	EdgeCases    int    `json:"edge_cases"`
	Passed       int    `json:"passed"`
	DigestSHA256 string `json:"digest_sha256"`
}

// CNNSummary covers the mask-decoder 1024x1024 CNN preprocessing contract.
type CNNSummary struct {
	Cases                  int    `json:"cases"`
	Passed                 int    `json:"passed"`
	DigestSHA256           string `json:"digest_sha256"`
	OfficialContractSHA256 string `json:"official_contract_sha256"`
}

// PreprocessSection covers all frozen image preprocessing parity groups.
type PreprocessSection struct {
	M1LegacyProcess   CheckSummary `json:"m1_legacy_process"`
	M1ManifestProcess CheckSummary `json:"m1_manifest_process"`
	BicubicResize     CheckSummary `json:"bicubic_resize"`
	SmartResize       SmartSummary `json:"smart_resize"`
	CNN               CNNSummary   `json:"cnn"`
}

// Report is the frozen phase64 unified parity evidence file.
type Report struct {
	SchemaVersion string            `json:"schema_version"`
	Tool          string            `json:"tool"`
	GeneratedAt   string            `json:"generated_at"`
	Sources       Sources           `json:"sources"`
	Tokenizer     TokenizerSection  `json:"tokenizer"`
	Preprocess    PreprocessSection `json:"preprocess"`
}
