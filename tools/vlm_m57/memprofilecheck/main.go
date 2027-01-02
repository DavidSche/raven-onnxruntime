// Command vlm4bmemprofilecheck is the pure-Go offline gate for the Phase 57
// Qwen3-VL-4B graph-contract-v4 GPU memory decomposition report. It verifies
// frozen report bytes, decodes strictly, recomputes structural and numeric
// invariants without ONNX Runtime, CUDA, Python, or a GPU, and validates the
// source-manifest and optional published-manifest provenance bindings.
package main

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"time"
)

const (
	schema       = "m57-qwen3vl-4b-v4-memory-profile-v1"
	reportType   = "vlm_m57_qwen3vl_4b_v4_memory_profile"
	runnerPrefix = "vlm4bmemprofile:"

	reportSHA256 = "59f6bb66c94f4f91d59754b4b2ecd1b6fa09d3202e48f17e2b617919ea4aba05"
	reportBytes  = 27475

	sourceManifestSchema   = "phase57-qwen3vl-4b-v4-memory-profile-source-manifest-v1"
	sourceManifestRoots    = "vision/vlm,tools/vlm_m57"
	sourceManifestSuffixes = ".go,.py"
	sourceManifestAgg      = "96f677d1788fae50aae21ae272acda1d634c636f2ed526ba4c23165debabc910"
	sourceManifestFiles    = 76
	sourceManifestLines    = 25819

	publishedManifestRelative = "models/vlm/qwen3-vl-4b-onnx/manifest.json"
	publishedManifestSHA      = "5d71b0191a5333f1ddebdee2f28aa631abf7ce353706dd0ac662e4ab58f3d782"
	publishedManifestBytes    = 14984
	publishedDecoderSHA       = "fbeaa4a7fa493fea9c58c89c814fa1c07345288b3541726da43864d1905f636e"
	publishedDecoderBytes     = 765660
	candidateModelDir         = "../_vlm_m47/4b-v4"
	candidateManifestSHA      = "e69b79bc434e4bc3ae89a5e397d41d8c6eaa279ff8247d05d24b2e800d29d353"
	candidateManifestBytes    = 14984
	candidateRecordPath       = "../_vlm_m47/4b-record.json"
	candidateRecordSHA        = "5b8a72ab20c3ea9acc5c947dac46c9b208c966d5806a047359b4d1bca02de016"
	candidateRecordBytes      = 5435
	candidateDecoderSHA       = "6206130dbd2829dcb137c4dcd087daf8d9aa9cb4998b3b80f6d8de1f00d35b0c"
	candidateDecoderBytes     = 766560
	decoderDataSHA            = "40b4528e8b106332adb14aa0602715e2eabea3991785852a78decee58ba89cf7"
	decoderDataBytes          = 8044544000
	visionDataBytes           = 829947904
	embedDataBytes            = 777912320
	weightsSHA                = "0b6fede7f8ae1facb47bac46b1e1e68189aa9a5dacce38a6ce12ddf0966d3209"
	modelRevision             = "Qwen/Qwen3-VL-4B-Instruct@ebb281ec70b05090aa6165b016eac8ec08e71b17"
	modelFamily               = "qwen3-vl"
	modelArtifactID           = modelFamily + "@" + modelRevision + "#manifest-sha256:" + candidateManifestSHA
	graphContractPublished    = "3"
	graphContractCandidate    = "4"
	ortVersion                = "1.32.0"
	fixturePath               = "tools/vlm_m39/qwen3vl4bprofile/fixtures/small_96x64.png"
	fixtureID                 = "small_96x64"
	fixtureSHA                = "c5d4fa12c6cbdd8d6b005c2d1cce889ff589decfe3979760a34de2c5106beb3e"
	fixtureBytes              = 18564
	fixtureWidth              = 96
	fixtureHeight             = 64
	gpuTotalMiBExpected       = 12282
	gpuSampleIntervalMS       = 100
	shortRepeat               = 200
	shortChunk                = 256
	shortPromptTokens         = 686
	shortTextPromptTokens     = 616
	shortPrefillChunks        = 3
	shortTokenSHA             = "6d22c74381bd2e1dd87a3529659c6f7be6bcec05aa5cf7f347fcb95965eb18d6"
	longRepeat                = 2000
	longPromptTokens          = 6086
	longTextPromptTokens      = 6016
	longTokenSHA              = "1abe344f3d8178e6bd96f42183440592dfb7f90084aa6c3f1dbd0da069ccd0e6"
	imageTokensExpected       = 70
	maxNewTokensExpected      = 2
	basePromptTokens          = 86
	repeatStepTokens          = 3
	kernelLayers              = 36
	kvHeads                   = 8
	headDim                   = 128
	bytesPerFP16              = 2
	commonOptionsSummary      = "intra_op_threads=1,inter_op_threads=1,execution_mode=sequential,graph_optimization_level=all,memory_pattern=false,cpu_memory_arena=false,use_device_allocator_for_initializers=1"
	adoptionStatus            = "memory_profile_evidence_only_not_adopted"
	productionCodeChanged     = false
	dominantComponent         = "decoder_fp16_weights"
	contextScalingDriver      = "kv_cache_plus_bfc_workspace_retention"
	chunkSizeSensitivity      = "low_under_chunk32_to_256_peak_spread"
	nextActionText            = "Keep Phase 48/50 candidate v4 diagnostic-only; do not tune PrefillChunkTokens as a 12 GiB memory fix; evaluate >=16 GiB GPU hardware or decoder weight quantization / staged vision lifecycle in a future phase."
)

var (
	longChunks = []int{32, 64, 128, 256}

	commonSessionOptions = []string{
		"intra_op_threads=1",
		"inter_op_threads=1",
		"execution_mode=sequential",
		"graph_optimization_level=all",
		"memory_pattern=false",
		"cpu_memory_arena=false",
		"use_device_allocator_for_initializers=1",
	}
	strictSessionOptions = []string{
		"append_cuda_ep(arena_extend_strategy=kSameAsRequested,cudnn_conv_algo_search=HEURISTIC,use_tf32=0)",
		"session.disable_cpu_ep_fallback=1",
		"session.disable_prepacking=1",
	}
	decoderSessionOptions = []string{
		"session.record_ep_graph_assignment_info=1",
		"session.disable_prepacking=1",
		"enable_profiling_then_end_and_remove=true",
	}

	expectedGateIDs = []string{
		"host_and_gpu_probe",
		"artifact_binding",
		"session_probe_strict_assignments",
		"session_probe_production_options",
		"embed_cpu_no_gpu_footprint",
		"combined_load_matches_components",
		"decoder_weights_dominate_load",
		"engine_load_strict_gpu_fp16_v4",
		"short_context_case_reproducible",
		"long_context_chunk_matrix_outputs_exact",
		"long_context_chunk_peaks_bounded",
		"context_scaling_kv_plus_workspace",
		"twelve_gib_peak_fits_device",
		"engine_destroy_releases_gpu",
		"production_code_unchanged",
	}
)

type hostRecord struct {
	OS            string `json:"os"`
	Arch          string `json:"arch"`
	GoVersion     string `json:"go_version"`
	NumCPU        int    `json:"num_cpu"`
	GPUName       string `json:"gpu_name"`
	GPUDriver     string `json:"gpu_driver"`
	GPUTotalMiB   int    `json:"gpu_total_mib"`
	NvidiaSMIPath string `json:"nvidia_smi_path"`
	ORTVersion    string `json:"ort_version"`
}

type publishedArtifactRecord struct {
	ModelDir             string `json:"model_dir"`
	ManifestPath         string `json:"manifest_path"`
	ManifestSHA256       string `json:"manifest_sha256"`
	ManifestBytes        int    `json:"manifest_bytes"`
	ActiveVariant        string `json:"active_variant"`
	GraphContractVersion string `json:"graph_contract_version"`
	WeightsSHA256        string `json:"weights_sha256"`
	DecoderSHA256        string `json:"decoder_sha256"`
	DecoderBytes         int    `json:"decoder_bytes"`
	DecoderDataSHA256    string `json:"decoder_data_sha256"`
	DecoderDataBytes     int    `json:"decoder_data_bytes"`
}

type candidateArtifactRecord struct {
	ModelDir                string `json:"model_dir"`
	ManifestPath            string `json:"manifest_path"`
	ManifestSHA256          string `json:"manifest_sha256"`
	ManifestBytes           int    `json:"manifest_bytes"`
	RecordPath              string `json:"record_path"`
	RecordSHA256            string `json:"record_sha256"`
	RecordBytes             int    `json:"record_bytes"`
	SourceManifestSHA256    string `json:"source_manifest_sha256"`
	SourceManifestBytes     int    `json:"source_manifest_bytes"`
	GraphContractVersionIn  int    `json:"graph_contract_version_in"`
	GraphContractVersionOut int    `json:"graph_contract_version_out"`
	ActiveVariant           string `json:"active_variant"`
	Variant                 string `json:"variant"`
	WeightsSHA256           string `json:"weights_sha256"`
	DecoderSHA256           string `json:"decoder_sha256"`
	DecoderBytes            int    `json:"decoder_bytes"`
	DecoderDataSHA256       string `json:"decoder_data_sha256"`
	DecoderDataBytes        int    `json:"decoder_data_bytes"`
	VisionDataBytes         int    `json:"vision_data_bytes"`
	EmbedDataBytes          int    `json:"embed_data_bytes"`
	PublishedDecoderSHA256  string `json:"published_decoder_sha256"`
	PublishedDecoderBytes   int    `json:"published_decoder_bytes"`
}

type fixtureRecord struct {
	ID     string `json:"id"`
	Path   string `json:"path"`
	SHA256 string `json:"sha256"`
	Bytes  int    `json:"bytes"`
	Width  int    `json:"width"`
	Height int    `json:"height"`
}

type engineConfigRecord struct {
	Variant            string `json:"variant"`
	Policy             string `json:"policy"`
	PrefillChunkTokens int    `json:"prefill_chunk_tokens"`
	MaxNewTokens       int    `json:"max_new_tokens"`
	MaxTextLen         int    `json:"max_text_len"`
	EmbedOnGPU         bool   `json:"embed_on_gpu"`
	SystemPrompt       string `json:"system_prompt"`
}

type probeConfigRecord struct {
	GPUSampleIntervalMS   int                `json:"gpu_sample_interval_ms"`
	CommonSessionOptions  []string           `json:"common_session_options"`
	StrictSessionOptions  []string           `json:"strict_session_options"`
	DecoderSessionOptions []string           `json:"decoder_session_options"`
	CommonOptionsSummary  string             `json:"common_options_summary"`
	HashVerifyEnabled     bool               `json:"hash_verify_enabled"`
	EngineConfig          engineConfigRecord `json:"engine_config"`
	BasePromptTokens      int                `json:"base_prompt_tokens"`
	RepeatStepTokens      int                `json:"repeat_step_tokens"`
	ImageTokensExpected   int                `json:"image_tokens_expected"`
	MaxNewTokens          int                `json:"max_new_tokens"`
	SystemPrompt          string             `json:"system_prompt"`
	MaxTextLen            int                `json:"max_text_len"`
	SessionProbeNote      string             `json:"session_probe_note"`
}

type executionRecord struct {
	Provider             string `json:"provider"`
	ORTVersion           string `json:"ort_version"`
	CUDAInitialized      bool   `json:"cuda_initialized"`
	StrictEP             bool   `json:"strict_ep"`
	VisionProvider       string `json:"vision_provider"`
	EmbedProvider        string `json:"embed_provider"`
	DecoderProvider      string `json:"decoder_provider"`
	FallbackReason       string `json:"fallback_reason"`
	ModelArtifactID      string `json:"model_artifact_id"`
	GraphContractVersion string `json:"graph_contract_version"`
	Variant              string `json:"variant"`
	ActivationDType      string `json:"activation_dtype"`
}

type probeGpuRecord struct {
	Sampler        string `json:"sampler"`
	IntervalMS     int    `json:"interval_ms"`
	Samples        int    `json:"samples"`
	IdleBeforeMiB  int    `json:"idle_before_mib"`
	ChildStartMiB  int    `json:"child_start_mib"`
	SampledPeakMiB int    `json:"sampled_peak_mib"`
	PeakMiB        int    `json:"peak_mib"`
	PostExitMiB    int    `json:"post_exit_mib"`
	SamplerError   string `json:"sampler_error"`
}

type epAssignmentCount struct {
	EPName string `json:"ep_name"`
	Nodes  int    `json:"nodes"`
}

type sessionLoad struct {
	Name             string              `json:"name"`
	Provider         string              `json:"provider"`
	OptionsProfile   string              `json:"options_profile"`
	LoadMS           float64             `json:"load_ms"`
	GPUAfterLoadMiB  int                 `json:"gpu_after_load_mib"`
	InputEPNames     []string            `json:"input_ep_names"`
	OutputEPNames    []string            `json:"output_ep_names"`
	StrictEPVerified bool                `json:"strict_ep_verified"`
	GraphAssignment  []epAssignmentCount `json:"graph_assignment"`
}

type sessionScenarioRecord struct {
	ID             string         `json:"id"`
	Description    string         `json:"description"`
	Success        bool           `json:"success"`
	Error          string         `json:"error"`
	ORTVersion     string         `json:"ort_version"`
	ChildStartMiB  int            `json:"child_start_mib"`
	Sessions       []sessionLoad  `json:"sessions"`
	AfterLoadMiB   int            `json:"after_load_mib"`
	DestroyMS      float64        `json:"destroy_ms"`
	PostDestroyMiB int            `json:"post_destroy_mib"`
	GPU            probeGpuRecord `json:"gpu"`
}

type engineLoadRecord struct {
	ID             string          `json:"id"`
	Success        bool            `json:"success"`
	Error          string          `json:"error"`
	ORTVersion     string          `json:"ort_version"`
	ChildStartMiB  int             `json:"child_start_mib"`
	InitMS         float64         `json:"init_ms"`
	AfterLoadMiB   int             `json:"after_load_mib"`
	DestroyMS      float64         `json:"destroy_ms"`
	PostDestroyMiB int             `json:"post_destroy_mib"`
	Execution      executionRecord `json:"execution"`
	GPU            probeGpuRecord  `json:"gpu"`
}

type memoryCaseRecord struct {
	ID                 string          `json:"id"`
	Kind               string          `json:"kind"`
	Success            bool            `json:"success"`
	Error              string          `json:"error"`
	ORTVersion         string          `json:"ort_version"`
	ChildStartMiB      int             `json:"child_start_mib"`
	Repeat             int             `json:"repeat"`
	PrefillChunkTokens int             `json:"prefill_chunk_tokens"`
	MaxNewTokens       int             `json:"max_new_tokens"`
	MaxTextLen         int             `json:"max_text_len"`
	SystemPromptEmpty  bool            `json:"system_prompt_empty"`
	HashVerifyEnabled  bool            `json:"hash_verify_enabled"`
	InitMS             float64         `json:"init_ms"`
	TotalMS            float64         `json:"total_ms"`
	PrefillMS          float64         `json:"prefill_ms"`
	DecodeMS           float64         `json:"decode_ms"`
	PromptTokens       int             `json:"prompt_tokens"`
	ImageTokens        int             `json:"image_tokens"`
	TextPromptTokens   int             `json:"text_prompt_tokens"`
	GeneratedTokens    int             `json:"generated_tokens"`
	PrefillChunks      int             `json:"prefill_chunks"`
	FinishReason       string          `json:"finish_reason"`
	Tokens             []int           `json:"tokens"`
	TokensSHA256       string          `json:"tokens_sha256"`
	AfterLoadMiB       int             `json:"after_load_mib"`
	PostRunMiB         int             `json:"post_run_mib"`
	PostDestroyMiB     int             `json:"post_destroy_mib"`
	DestroyMS          float64         `json:"destroy_ms"`
	Execution          executionRecord `json:"execution"`
	GPU                probeGpuRecord  `json:"gpu"`
}

type analysisRecord struct {
	GPUTotalMiB                       int      `json:"gpu_total_mib"`
	IdleBaselineMiB                   int      `json:"idle_baseline_mib"`
	DecoderWeightsFileMiB             float64  `json:"decoder_weights_file_mib"`
	DecoderLoadIncrementMiB           int      `json:"decoder_load_increment_mib"`
	DecoderLoadOverheadMiB            float64  `json:"decoder_load_overhead_mib"`
	VisionLoadIncrementMiB            int      `json:"vision_load_increment_mib"`
	EmbedCPULoadIncrementMiB          int      `json:"embed_cpu_load_increment_mib"`
	CombinedLoadIncrementMiB          int      `json:"combined_load_increment_mib"`
	EngineLoadIncrementMiB            int      `json:"engine_load_increment_mib"`
	EngineOverheadVsCombinedMiB       int      `json:"engine_overhead_vs_combined_mib"`
	ShortContextRuntimeIncrementMiB   int      `json:"short_context_runtime_increment_mib"`
	LongContextRuntimeIncrementMiB    int      `json:"long_context_runtime_increment_mib"`
	ContextGrowthTotalMiB             int      `json:"context_growth_total_mib"`
	ContextGrowthKVExactMiB           float64  `json:"context_growth_kv_exact_mib"`
	ContextGrowthNonKVMiB             float64  `json:"context_growth_non_kv_mib"`
	ChunkPeakMinMiB                   int      `json:"chunk_peak_min_mib"`
	ChunkPeakMaxMiB                   int      `json:"chunk_peak_max_mib"`
	ChunkPeakSpreadMiB                int      `json:"chunk_peak_spread_mib"`
	LongPeakMiB                       int      `json:"long_peak_mib"`
	ShortPeakMiB                      int      `json:"short_peak_mib"`
	LongHeadroomMiB                   int      `json:"long_headroom_mib"`
	ShortHeadroomMiB                  int      `json:"short_headroom_mib"`
	HypotheticalVisionReleaseHeadroom int      `json:"hypothetical_vision_release_headroom_mib"`
	DecoderShareOfEngineLoadPct       float64  `json:"decoder_share_of_engine_load_pct"`
	DominantComponent                 string   `json:"dominant_component"`
	ContextScalingDriver              string   `json:"context_scaling_driver"`
	ChunkSizeSensitivity              string   `json:"chunk_size_sensitivity"`
	Conclusion                        string   `json:"conclusion"`
	Recommendations                   []string `json:"recommendations"`
	Limitations                       []string `json:"limitations"`
}

type decisionRecord struct {
	Recommended               bool   `json:"recommended"`
	Adopted                   bool   `json:"adopted"`
	PublishedArtifactModified bool   `json:"published_artifact_modified"`
	ProductionDefaultChanged  bool   `json:"production_default_changed"`
	RootCauseEstablished      bool   `json:"root_cause_established"`
	NextAction                string `json:"next_action"`
}

type gateCheck struct {
	ID     string `json:"id"`
	Passed bool   `json:"passed"`
	Detail string `json:"detail"`
}

type report struct {
	Schema                string                  `json:"schema"`
	ReportType            string                  `json:"report_type"`
	GeneratedAt           string                  `json:"generated_at"`
	RunnerPrefix          string                  `json:"runner_prefix"`
	ProductionCodeChanged bool                    `json:"production_code_changed"`
	AdoptionStatus        string                  `json:"adoption_status"`
	Host                  hostRecord              `json:"host"`
	PublishedArtifact     publishedArtifactRecord `json:"published_artifact"`
	CandidateArtifact     candidateArtifactRecord `json:"candidate_artifact"`
	Fixture               fixtureRecord           `json:"fixture"`
	ProbeConfig           probeConfigRecord       `json:"probe_config"`
	IdleGPUMiB            int                     `json:"idle_gpu_mib"`
	SessionScenarios      []sessionScenarioRecord `json:"session_scenarios"`
	EngineLoad            engineLoadRecord        `json:"engine_load"`
	MemoryCases           []memoryCaseRecord      `json:"memory_cases"`
	Analysis              analysisRecord          `json:"analysis"`
	Decision              decisionRecord          `json:"decision"`
	Gates                 []gateCheck             `json:"gate_checks"`
	GateTotal             int                     `json:"gate_total"`
	GatePassed            int                     `json:"gate_passed"`
	GateFailed            int                     `json:"gate_failed"`
	GateAllPassed         bool                    `json:"gate_all_passed"`
}

func main() {
	os.Exit(run(os.Args[1:], os.Stdout, os.Stderr))
}

func run(args []string, stdout, stderr io.Writer) int {
	fs := flag.NewFlagSet("vlm4bmemprofilecheck", flag.ContinueOnError)
	fs.SetOutput(stderr)
	reportPath := fs.String("report", "", "path to frozen Phase 57 report JSON")
	expectedSHA := fs.String("expected-sha256", reportSHA256, "expected frozen report SHA-256")
	sourcePath := fs.String("source-manifest", "", "path to source manifest")
	repoRoot := fs.String("repo-root", "", "repository root for source manifest verification")
	manifestPath := fs.String("manifest", "", "optional published 4B model manifest for provenance binding")
	if err := fs.Parse(args); err != nil {
		return 1
	}
	fail := func(err error) int {
		fmt.Fprintf(stderr, "vlm4bmemprofilecheck: %v\n", err)
		return 1
	}
	if *reportPath == "" {
		return fail(errors.New("required flag -report"))
	}
	raw, err := os.ReadFile(*reportPath)
	if err != nil {
		return fail(fmt.Errorf("read report: %w", err))
	}
	if _, err := validateFrozenBytes(raw, *expectedSHA); err != nil {
		return fail(err)
	}
	rep, err := decodeStrictReport(raw)
	if err != nil {
		return fail(err)
	}
	if err := validateReport(rep); err != nil {
		return fail(err)
	}
	if *sourcePath != "" {
		if err := validateSourceManifestFile(*sourcePath, *repoRoot); err != nil {
			return fail(err)
		}
	}
	if *manifestPath != "" {
		if err := validatePublishedManifest(*manifestPath); err != nil {
			return fail(err)
		}
	}
	fmt.Fprintf(stdout, "vlm4bmemprofilecheck: OK report=%s sha256=%s source_manifest=%s\n", *reportPath, reportSHA256, *sourcePath)
	return 0
}

func validatePublishedManifest(path string) error {
	raw, err := os.ReadFile(path)
	if err != nil {
		return fmt.Errorf("read manifest: %w", err)
	}
	if len(raw) != publishedManifestBytes {
		return fmt.Errorf("manifest bytes=%d want %d", len(raw), publishedManifestBytes)
	}
	sum := sha256.Sum256(raw)
	if hex.EncodeToString(sum[:]) != publishedManifestSHA {
		return fmt.Errorf("manifest sha256=%s want %s", hex.EncodeToString(sum[:]), publishedManifestSHA)
	}
	return nil
}

func validateFrozenBytes(raw []byte, expectedSHA string) ([]byte, error) {
	if len(raw) != reportBytes {
		return nil, fmt.Errorf("frozen report bytes=%d want %d", len(raw), reportBytes)
	}
	if bytes.ContainsRune(raw, '\r') {
		return nil, errors.New("frozen report contains CR byte")
	}
	if len(raw) == 0 || raw[len(raw)-1] != '\n' {
		return nil, errors.New("frozen report must end with LF")
	}
	sum := sha256.Sum256(raw)
	got := hex.EncodeToString(sum[:])
	if got != reportSHA256 {
		return nil, fmt.Errorf("frozen report sha256=%s want %s", got, reportSHA256)
	}
	if expectedSHA != "" && got != expectedSHA {
		return nil, fmt.Errorf("report sha256=%s does not match expected-sha256=%s", got, expectedSHA)
	}
	return raw, nil
}

func decodeStrictReport(raw []byte) (*report, error) {
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.DisallowUnknownFields()
	var rep report
	if err := dec.Decode(&rep); err != nil {
		return nil, fmt.Errorf("decode report: %w", err)
	}
	var trailing any
	if err := dec.Decode(&trailing); err != io.EOF {
		return nil, errors.New("report has trailing JSON data")
	}
	return &rep, nil
}

func finiteNonNeg(v float64) bool {
	return !math.IsNaN(v) && !math.IsInf(v, 0) && v >= 0
}

func finitePositive(v float64) bool {
	return !math.IsNaN(v) && !math.IsInf(v, 0) && v > 0
}

func round6(v float64) float64 {
	return math.Round(v*1e6) / 1e6
}

func near6(a, b float64) bool {
	return math.Abs(a-b) <= 1e-6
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

func sameStrings(a, b []string) bool {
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

func sameStringSet(a, b []string) bool {
	if len(a) != len(b) {
		return false
	}
	ac := append([]string(nil), a...)
	bc := append([]string(nil), b...)
	sort.Strings(ac)
	sort.Strings(bc)
	return sameStrings(ac, bc)
}

func tailContains(s string, needles ...string) bool {
	for _, n := range needles {
		if !strings.Contains(s, n) {
			return false
		}
	}
	return true
}

func validateReport(r *report) error {
	if r.Schema != schema || r.ReportType != reportType {
		return fmt.Errorf("schema/type=%q/%q", r.Schema, r.ReportType)
	}
	if r.RunnerPrefix != runnerPrefix {
		return fmt.Errorf("runner_prefix=%q", r.RunnerPrefix)
	}
	if r.ProductionCodeChanged {
		return errors.New("production_code_changed must be false")
	}
	if r.AdoptionStatus != adoptionStatus {
		return fmt.Errorf("adoption_status=%q", r.AdoptionStatus)
	}
	if _, err := time.Parse(time.RFC3339, r.GeneratedAt); err != nil {
		return fmt.Errorf("generated_at: %w", err)
	}
	if err := validateHost(r.Host); err != nil {
		return err
	}
	if err := validatePublishedArtifact(r.PublishedArtifact); err != nil {
		return err
	}
	if err := validateCandidateArtifact(r.CandidateArtifact, r.PublishedArtifact); err != nil {
		return err
	}
	if err := validateFixture(r.Fixture); err != nil {
		return err
	}
	if err := validateProbeConfig(r.ProbeConfig); err != nil {
		return err
	}
	if err := validateSessionScenarios(r.SessionScenarios); err != nil {
		return err
	}
	if err := validateEngineLoad(r.EngineLoad); err != nil {
		return err
	}
	if err := validateMemoryCases(r.MemoryCases); err != nil {
		return err
	}
	derived, err := derive(r)
	if err != nil {
		return err
	}
	if err := validateAnalysis(r.Analysis, derived); err != nil {
		return err
	}
	if err := validateDecision(r.Decision, derived); err != nil {
		return err
	}
	if err := validateGates(r, derived); err != nil {
		return err
	}
	return nil
}

func validateHost(h hostRecord) error {
	if h.OS != "windows" || h.Arch != "amd64" {
		return fmt.Errorf("host os/arch=%s/%s", h.OS, h.Arch)
	}
	if !strings.HasPrefix(h.GoVersion, "go1.") || h.NumCPU <= 0 || h.GPUName == "" || h.GPUDriver == "" || h.NvidiaSMIPath == "" {
		return errors.New("host fields incomplete")
	}
	if h.GPUTotalMiB != gpuTotalMiBExpected {
		return fmt.Errorf("gpu_total_mib=%d", h.GPUTotalMiB)
	}
	if h.ORTVersion != ortVersion {
		return fmt.Errorf("host ort_version=%q", h.ORTVersion)
	}
	return nil
}

func validatePublishedArtifact(p publishedArtifactRecord) error {
	if p.ModelDir != "models/vlm/qwen3-vl-4b-onnx" || p.ManifestPath != publishedManifestRelative {
		return errors.New("published artifact paths mismatch")
	}
	if p.ManifestSHA256 != publishedManifestSHA || p.ManifestBytes != publishedManifestBytes {
		return errors.New("published manifest binding mismatch")
	}
	if p.ActiveVariant != "fp16" || p.GraphContractVersion != graphContractPublished {
		return errors.New("published variant/contract mismatch")
	}
	if p.WeightsSHA256 != weightsSHA {
		return errors.New("published weights sha mismatch")
	}
	if p.DecoderSHA256 != publishedDecoderSHA || p.DecoderBytes != publishedDecoderBytes {
		return errors.New("published decoder binding mismatch")
	}
	if p.DecoderDataSHA256 != decoderDataSHA || p.DecoderDataBytes != decoderDataBytes {
		return errors.New("published decoder data binding mismatch")
	}
	return nil
}

func validateCandidateArtifact(c candidateArtifactRecord, p publishedArtifactRecord) error {
	if c.ModelDir != candidateModelDir || c.ManifestPath != "../_vlm_m47/4b-v4/manifest.json" {
		return errors.New("candidate artifact paths mismatch")
	}
	if c.ManifestSHA256 != candidateManifestSHA || c.ManifestBytes != candidateManifestBytes {
		return errors.New("candidate manifest binding mismatch")
	}
	if c.RecordPath != candidateRecordPath || c.RecordSHA256 != candidateRecordSHA || c.RecordBytes != candidateRecordBytes {
		return errors.New("candidate record binding mismatch")
	}
	if c.SourceManifestSHA256 != publishedManifestSHA || c.SourceManifestBytes != publishedManifestBytes {
		return errors.New("candidate source manifest mismatch")
	}
	if c.GraphContractVersionIn != 3 || c.GraphContractVersionOut != 4 {
		return errors.New("candidate contract versions mismatch")
	}
	if c.ActiveVariant != "fp16" || c.Variant != "fp16" || c.WeightsSHA256 != weightsSHA {
		return errors.New("candidate variant/weights mismatch")
	}
	if c.DecoderSHA256 != candidateDecoderSHA || c.DecoderBytes != candidateDecoderBytes {
		return errors.New("candidate decoder binding mismatch")
	}
	if c.DecoderDataSHA256 != decoderDataSHA || c.DecoderDataBytes != decoderDataBytes {
		return errors.New("candidate decoder data binding mismatch")
	}
	if c.VisionDataBytes != visionDataBytes || c.EmbedDataBytes != embedDataBytes {
		return errors.New("candidate vision/embed data size mismatch")
	}
	if c.PublishedDecoderSHA256 != p.DecoderSHA256 || c.PublishedDecoderBytes != p.DecoderBytes {
		return errors.New("candidate published decoder cross-binding mismatch")
	}
	return nil
}

func validateFixture(f fixtureRecord) error {
	if f.ID != fixtureID || f.Path != fixturePath || f.SHA256 != fixtureSHA || f.Bytes != fixtureBytes || f.Width != fixtureWidth || f.Height != fixtureHeight {
		return errors.New("fixture binding mismatch")
	}
	return nil
}

func validateProbeConfig(p probeConfigRecord) error {
	if p.GPUSampleIntervalMS != gpuSampleIntervalMS {
		return fmt.Errorf("gpu_sample_interval_ms=%d", p.GPUSampleIntervalMS)
	}
	if !sameStrings(p.CommonSessionOptions, commonSessionOptions) || !sameStrings(p.StrictSessionOptions, strictSessionOptions) || !sameStrings(p.DecoderSessionOptions, decoderSessionOptions) {
		return errors.New("session option arrays mismatch")
	}
	if p.CommonOptionsSummary != commonOptionsSummary || !p.HashVerifyEnabled {
		return errors.New("probe options summary/hash verify mismatch")
	}
	ec := p.EngineConfig
	if ec.Variant != "fp16" || ec.Policy != "require_gpu" || ec.PrefillChunkTokens != 1024 || ec.MaxNewTokens != 64 || ec.MaxTextLen != 8192 || ec.EmbedOnGPU || ec.SystemPrompt != "" {
		return errors.New("probe engine config mismatch")
	}
	if p.BasePromptTokens != basePromptTokens || p.RepeatStepTokens != repeatStepTokens || p.ImageTokensExpected != imageTokensExpected || p.MaxNewTokens != maxNewTokensExpected || p.SystemPrompt != "" || p.MaxTextLen != 8192 {
		return errors.New("probe workload constants mismatch")
	}
	if !tailContains(p.SessionProbeNote, "Isolated probes reproduce", "excluding post-load probe runs", "mask sessions", "CPU embed probe") {
		return errors.New("session_probe_note missing required caveats")
	}
	return nil
}

func validateGpu(g probeGpuRecord, childStart, afterLoad, postDestroy int, checkpoints ...int) error {
	if g.Sampler != "nvidia-smi memory.used" || g.IntervalMS != gpuSampleIntervalMS || g.Samples <= 0 || g.IdleBeforeMiB <= 0 || g.ChildStartMiB <= 0 || g.PostExitMiB <= 0 {
		return fmt.Errorf("gpu probe fields invalid: %+v", g)
	}
	if g.SamplerError != "" {
		return fmt.Errorf("gpu sampler_error=%q", g.SamplerError)
	}
	if g.ChildStartMiB != childStart {
		return fmt.Errorf("gpu child_start_mib=%d want %d", g.ChildStartMiB, childStart)
	}
	wantPeak := g.SampledPeakMiB
	for _, v := range append([]int{childStart, afterLoad, postDestroy}, checkpoints...) {
		if v > wantPeak {
			wantPeak = v
		}
	}
	if g.PeakMiB != wantPeak {
		return fmt.Errorf("gpu peak_mib=%d want %d", g.PeakMiB, wantPeak)
	}
	if g.PeakMiB < afterLoad || g.PeakMiB < childStart || g.PeakMiB < postDestroy {
		return errors.New("gpu peak below checkpoint value")
	}
	return nil
}

func validateExecution(e executionRecord) error {
	if e.Provider != "cuda" || e.ORTVersion != ortVersion || !e.CUDAInitialized || !e.StrictEP {
		return fmt.Errorf("execution provider/ort/cuda/strict mismatch: %+v", e)
	}
	if e.VisionProvider != "cuda" || e.EmbedProvider != "cpu" || e.DecoderProvider != "cuda" || e.FallbackReason != "" {
		return fmt.Errorf("execution providers/fallback mismatch: %+v", e)
	}
	if e.ModelArtifactID != modelArtifactID || e.GraphContractVersion != graphContractCandidate || e.Variant != "fp16" || e.ActivationDType != "float16" {
		return fmt.Errorf("execution artifact/contract/dtype mismatch: %+v", e)
	}
	return nil
}

func validateSessionLoad(s sessionLoad, wantName, wantProvider, wantProfile string, wantStrict bool, wantAssignments bool) error {
	if s.Name != wantName || s.Provider != wantProvider || s.OptionsProfile != wantProfile {
		return fmt.Errorf("session %s provider/profile=%s/%s want %s/%s", s.Name, s.Provider, s.OptionsProfile, wantProvider, wantProfile)
	}
	if !finitePositive(s.LoadMS) || s.GPUAfterLoadMiB <= 0 {
		return fmt.Errorf("session %s load measurements invalid", s.Name)
	}
	if s.StrictEPVerified != wantStrict {
		return fmt.Errorf("session %s strict_ep_verified=%v", s.Name, s.StrictEPVerified)
	}
	wantEP := "CUDAExecutionProvider"
	if wantProvider == "cpu" {
		wantEP = "CPUExecutionProvider"
	}
	if !sameStringSet(s.InputEPNames, []string{wantEP}) || !sameStringSet(s.OutputEPNames, []string{wantEP}) {
		return fmt.Errorf("session %s input/output EP bindings mismatch", s.Name)
	}
	if wantAssignments {
		if len(s.GraphAssignment) == 0 {
			return fmt.Errorf("session %s missing graph assignment", s.Name)
		}
		seen := map[string]bool{}
		prev := ""
		for _, a := range s.GraphAssignment {
			if a.EPName == "" || a.Nodes <= 0 {
				return fmt.Errorf("session %s graph assignment entry invalid", s.Name)
			}
			if prev != "" && a.EPName <= prev {
				return fmt.Errorf("session %s graph assignment not sorted/unique", s.Name)
			}
			prev = a.EPName
			seen[a.EPName] = true
		}
		if !seen["CUDAExecutionProvider"] || !seen["CPUExecutionProvider"] {
			return fmt.Errorf("session %s graph assignment missing CUDA/CPU", s.Name)
		}
	} else if len(s.GraphAssignment) != 0 {
		return fmt.Errorf("session %s unexpected graph assignment", s.Name)
	}
	return nil
}

func validateSessionScenarios(list []sessionScenarioRecord) error {
	if len(list) != 4 {
		return fmt.Errorf("session_scenarios len=%d want 4", len(list))
	}
	wantIDs := []string{"session_vision", "session_embed_cpu", "session_decoder", "session_combined"}
	wantDesc := []string{"vision.onnx", "embed_tokens.onnx", "decoder.onnx", "vision.onnx then decoder.onnx"}
	for i, s := range list {
		if s.ID != wantIDs[i] {
			return fmt.Errorf("session scenario[%d] id=%q want %q", i, s.ID, wantIDs[i])
		}
		if !tailContains(s.Description, wantDesc[i]) {
			return fmt.Errorf("session scenario %s description missing %q", s.ID, wantDesc[i])
		}
		if !s.Success || s.Error != "" || s.ORTVersion != ortVersion {
			return fmt.Errorf("session scenario %s success/error/ort mismatch", s.ID)
		}
		if s.ChildStartMiB <= 0 || s.AfterLoadMiB < s.ChildStartMiB || s.PostDestroyMiB <= 0 || !finiteNonNeg(s.DestroyMS) {
			return fmt.Errorf("session scenario %s measurements invalid", s.ID)
		}
		if err := validateGpu(s.GPU, s.ChildStartMiB, s.AfterLoadMiB, s.PostDestroyMiB); err != nil {
			return fmt.Errorf("session scenario %s: %w", s.ID, err)
		}
		if err := validateSessionScenariosInner(s); err != nil {
			return err
		}
	}
	return nil
}

func validateSessionScenariosInner(s sessionScenarioRecord) error {
	switch s.ID {
	case "session_vision":
		if len(s.Sessions) != 1 {
			return errors.New("session_vision sessions len != 1")
		}
		if err := validateSessionLoad(s.Sessions[0], "vision", "cuda", "strict_cuda", true, false); err != nil {
			return err
		}
		if s.Sessions[0].GPUAfterLoadMiB != s.AfterLoadMiB {
			return errors.New("session_vision gpu_after_load_mib != after_load_mib")
		}
	case "session_embed_cpu":
		if len(s.Sessions) != 1 {
			return errors.New("session_embed_cpu sessions len != 1")
		}
		if err := validateSessionLoad(s.Sessions[0], "embed_tokens", "cpu", "cpu_common", false, false); err != nil {
			return err
		}
		if s.AfterLoadMiB != s.ChildStartMiB || s.Sessions[0].GPUAfterLoadMiB != s.ChildStartMiB {
			return errors.New("session_embed_cpu must not change GPU memory")
		}
	case "session_decoder":
		if len(s.Sessions) != 1 {
			return errors.New("session_decoder sessions len != 1")
		}
		if err := validateSessionLoad(s.Sessions[0], "decoder", "cuda", "strict_cuda_decoder_certified", true, true); err != nil {
			return err
		}
		if s.Sessions[0].GPUAfterLoadMiB != s.AfterLoadMiB {
			return errors.New("session_decoder gpu_after_load_mib != after_load_mib")
		}
	case "session_combined":
		if len(s.Sessions) != 2 {
			return errors.New("session_combined sessions len != 2")
		}
		if err := validateSessionLoad(s.Sessions[0], "vision", "cuda", "strict_cuda", true, false); err != nil {
			return err
		}
		if err := validateSessionLoad(s.Sessions[1], "decoder", "cuda", "strict_cuda_decoder_certified", true, true); err != nil {
			return err
		}
		if s.Sessions[1].GPUAfterLoadMiB != s.AfterLoadMiB || s.Sessions[0].GPUAfterLoadMiB > s.AfterLoadMiB {
			return errors.New("session_combined load checkpoints inconsistent")
		}
	}
	return nil
}

func validateEngineLoad(e engineLoadRecord) error {
	if e.ID != "engine_load" || !e.Success || e.Error != "" || e.ORTVersion != ortVersion {
		return errors.New("engine_load status/ort mismatch")
	}
	if e.ChildStartMiB <= 0 || !finitePositive(e.InitMS) || e.AfterLoadMiB < e.ChildStartMiB || !finiteNonNeg(e.DestroyMS) || e.PostDestroyMiB <= 0 {
		return errors.New("engine_load measurements invalid")
	}
	if err := validateExecution(e.Execution); err != nil {
		return fmt.Errorf("engine_load execution: %w", err)
	}
	if err := validateGpu(e.GPU, e.ChildStartMiB, e.AfterLoadMiB, e.PostDestroyMiB); err != nil {
		return fmt.Errorf("engine_load: %w", err)
	}
	return nil
}

func validateMemoryCases(cases []memoryCaseRecord) error {
	if len(cases) != 1+len(longChunks) {
		return fmt.Errorf("memory_cases len=%d want %d", len(cases), 1+len(longChunks))
	}
	short := cases[0]
	if short.ID != "short_repeat200_chunk256" || short.Kind != "short_context" {
		return errors.New("short memory case id/kind mismatch")
	}
	if err := validateMemoryCaseBase(short, shortRepeat, shortChunk); err != nil {
		return fmt.Errorf("short case: %w", err)
	}
	if short.PromptTokens != shortPromptTokens || short.ImageTokens != imageTokensExpected || short.TextPromptTokens != shortTextPromptTokens || short.GeneratedTokens != maxNewTokensExpected || short.PrefillChunks != shortPrefillChunks || short.FinishReason != "max_new_tokens" || !sameInts(short.Tokens, []int{1986, 2168}) || short.TokensSHA256 != shortTokenSHA {
		return errors.New("short case output/token invariants mismatch")
	}
	for i, chunk := range longChunks {
		c := cases[1+i]
		wantID := fmt.Sprintf("long_repeat2000_chunk%d", chunk)
		if c.ID != wantID || c.Kind != "long_context_chunk_sweep" {
			return fmt.Errorf("long case[%d] id/kind=%q/%q want %q", i, c.ID, c.Kind, wantID)
		}
		if err := validateMemoryCaseBase(c, longRepeat, chunk); err != nil {
			return fmt.Errorf("long case %d: %w", chunk, err)
		}
		if c.PromptTokens != longPromptTokens || c.ImageTokens != imageTokensExpected || c.TextPromptTokens != longTextPromptTokens || c.GeneratedTokens != maxNewTokensExpected || c.PrefillChunks != ceilDiv(longPromptTokens, chunk) || c.FinishReason != "max_new_tokens" || !sameInts(c.Tokens, []int{785, 2168}) || c.TokensSHA256 != longTokenSHA {
			return fmt.Errorf("long case chunk=%d output/token invariants mismatch", chunk)
		}
	}
	return nil
}

func validateMemoryCaseBase(c memoryCaseRecord, wantRepeat, wantChunk int) error {
	if !c.Success || c.Error != "" || c.ORTVersion != ortVersion {
		return errors.New("success/error/ort mismatch")
	}
	if c.Repeat != wantRepeat || c.PrefillChunkTokens != wantChunk || c.MaxNewTokens != maxNewTokensExpected || c.MaxTextLen != 8192 || !c.SystemPromptEmpty || !c.HashVerifyEnabled {
		return errors.New("config fields mismatch")
	}
	if !finitePositive(c.InitMS) || !finitePositive(c.TotalMS) || !finitePositive(c.PrefillMS) || !finiteNonNeg(c.DecodeMS) || !finiteNonNeg(c.DestroyMS) {
		return errors.New("timing fields invalid")
	}
	if c.TotalMS+1e-3 < c.PrefillMS+c.DecodeMS {
		return errors.New("total_ms < prefill_ms+decode_ms")
	}
	if c.ChildStartMiB <= 0 || c.AfterLoadMiB < c.ChildStartMiB || c.PostRunMiB < c.AfterLoadMiB || c.PostDestroyMiB <= 0 {
		return errors.New("memory checkpoints invalid")
	}
	if err := validateExecution(c.Execution); err != nil {
		return fmt.Errorf("execution: %w", err)
	}
	if err := validateGpu(c.GPU, c.ChildStartMiB, c.AfterLoadMiB, c.PostDestroyMiB, c.PostRunMiB); err != nil {
		return err
	}
	return nil
}

func ceilDiv(a, b int) int {
	if b <= 0 {
		return 0
	}
	return (a + b - 1) / b
}

type derivedValues struct {
	idleBaseline         int
	decInc               int
	visInc               int
	embInc               int
	combInc              int
	engInc               int
	engineOverhead       int
	decoderWeightsMiB    float64
	decoderOverheadMiB   float64
	shortPeak            int
	longPeak             int
	shortRuntimeInc      int
	longRuntimeInc       int
	contextGrowth        int
	kvGrowthMiB          float64
	nonKVGrowthMiB       float64
	chunkPeakMin         int
	chunkPeakMax         int
	chunkPeakSpread      int
	shortHeadroom        int
	longHeadroom         int
	hypoVisionHeadroom   int
	decoderSharePct      float64
	allPeaks             []int
	gates                []gateCheck
	gatePassed           int
	gateFailed           int
	gateAllPassed        bool
	rootCauseEstablished bool
}

func scenarioByID(list []sessionScenarioRecord, id string) *sessionScenarioRecord {
	for i := range list {
		if list[i].ID == id {
			return &list[i]
		}
	}
	return nil
}

func longCaseByChunk(cases []memoryCaseRecord, chunk int) *memoryCaseRecord {
	for i := range cases {
		if cases[i].Kind == "long_context_chunk_sweep" && cases[i].PrefillChunkTokens == chunk {
			return &cases[i]
		}
	}
	return nil
}

func incFrom(s *sessionScenarioRecord) int {
	base := s.GPU.IdleBeforeMiB
	if base == 0 {
		base = s.ChildStartMiB
	}
	v := s.AfterLoadMiB - base
	if v < 0 {
		return 0
	}
	return v
}

func derive(r *report) (derivedValues, error) {
	d := derivedValues{}
	vis := scenarioByID(r.SessionScenarios, "session_vision")
	emb := scenarioByID(r.SessionScenarios, "session_embed_cpu")
	dec := scenarioByID(r.SessionScenarios, "session_decoder")
	comb := scenarioByID(r.SessionScenarios, "session_combined")
	if vis == nil || emb == nil || dec == nil || comb == nil {
		return d, errors.New("missing session scenario for derivation")
	}
	short := &r.MemoryCases[0]
	long256 := longCaseByChunk(r.MemoryCases, 256)
	if long256 == nil {
		return d, errors.New("missing long chunk 256 case")
	}
	idleValues := make([]int, 0, len(r.SessionScenarios)+1+len(r.MemoryCases))
	allPeaks := make([]int, 0, len(r.SessionScenarios)+1+len(r.MemoryCases))
	for _, s := range r.SessionScenarios {
		idleValues = append(idleValues, s.GPU.IdleBeforeMiB)
		allPeaks = append(allPeaks, s.GPU.PeakMiB)
	}
	idleValues = append(idleValues, r.EngineLoad.GPU.IdleBeforeMiB)
	allPeaks = append(allPeaks, r.EngineLoad.GPU.PeakMiB)
	for _, c := range r.MemoryCases {
		idleValues = append(idleValues, c.GPU.IdleBeforeMiB)
		allPeaks = append(allPeaks, c.GPU.PeakMiB)
	}
	sort.Ints(idleValues)
	d.idleBaseline = idleValues[len(idleValues)/2]
	d.allPeaks = allPeaks

	d.decInc = incFrom(dec)
	d.visInc = incFrom(vis)
	d.embInc = incFrom(emb)
	d.combInc = incFrom(comb)
	engBase := r.EngineLoad.GPU.IdleBeforeMiB
	if engBase == 0 {
		engBase = r.EngineLoad.ChildStartMiB
	}
	d.engInc = r.EngineLoad.AfterLoadMiB - engBase
	if d.engInc < 0 {
		d.engInc = 0
	}
	d.engineOverhead = d.engInc - d.combInc

	d.decoderWeightsMiB = float64(decoderDataBytes) / (1024.0 * 1024.0)
	d.decoderOverheadMiB = float64(d.decInc) - d.decoderWeightsMiB
	if d.decoderOverheadMiB < 0 {
		d.decoderOverheadMiB = 0
	}
	d.shortPeak = short.GPU.PeakMiB
	d.longPeak = long256.GPU.PeakMiB
	d.shortRuntimeInc = d.shortPeak - r.EngineLoad.AfterLoadMiB
	if d.shortRuntimeInc < 0 {
		d.shortRuntimeInc = 0
	}
	d.longRuntimeInc = d.longPeak - r.EngineLoad.AfterLoadMiB
	if d.longRuntimeInc < 0 {
		d.longRuntimeInc = 0
	}
	d.contextGrowth = d.longPeak - d.shortPeak
	if d.contextGrowth < 0 {
		d.contextGrowth = 0
	}
	kvBytesPerToken := 2 * kernelLayers * kvHeads * headDim * bytesPerFP16
	d.kvGrowthMiB = float64(longPromptTokens-shortPromptTokens) * float64(kvBytesPerToken) / (1024.0 * 1024.0)
	if d.kvGrowthMiB < 0 {
		d.kvGrowthMiB = 0
	}
	d.nonKVGrowthMiB = float64(d.contextGrowth) - d.kvGrowthMiB
	if d.nonKVGrowthMiB < 0 {
		d.nonKVGrowthMiB = 0
	}
	chunkPeaks := make([]int, 0, len(longChunks))
	chunkOutputsExact := true
	for _, chunk := range longChunks {
		c := longCaseByChunk(r.MemoryCases, chunk)
		if c == nil {
			return d, fmt.Errorf("missing long chunk %d case", chunk)
		}
		chunkPeaks = append(chunkPeaks, c.GPU.PeakMiB)
		if !c.Success || c.Error != "" || c.Repeat != longRepeat || c.PromptTokens != longPromptTokens || c.ImageTokens != imageTokensExpected || c.TextPromptTokens != longTextPromptTokens || c.GeneratedTokens != maxNewTokensExpected || c.PrefillChunks != ceilDiv(longPromptTokens, chunk) || c.FinishReason != "max_new_tokens" || !sameInts(c.Tokens, []int{785, 2168}) || c.TokensSHA256 != longTokenSHA || c.MaxTextLen != 8192 || !c.SystemPromptEmpty || !c.HashVerifyEnabled || validateExecution(c.Execution) != nil {
			chunkOutputsExact = false
		}
	}
	sort.Ints(chunkPeaks)
	d.chunkPeakMin = chunkPeaks[0]
	d.chunkPeakMax = chunkPeaks[len(chunkPeaks)-1]
	d.chunkPeakSpread = d.chunkPeakMax - d.chunkPeakMin
	d.shortHeadroom = gpuTotalMiBExpected - d.shortPeak
	d.longHeadroom = gpuTotalMiBExpected - d.longPeak
	d.hypoVisionHeadroom = d.longHeadroom + d.visInc
	if d.engInc > 0 {
		d.decoderSharePct = round6(100.0 * float64(d.decInc) / float64(d.engInc))
	}

	// Recompute every gate exactly as the runner defines it.
	execOK := func(e executionRecord) bool { return validateExecution(e) == nil }
	visionLoadOK := vis.Success && len(vis.Sessions) == 1 &&
		validateSessionLoad(vis.Sessions[0], "vision", "cuda", "strict_cuda", true, false) == nil
	embedLoadOK := emb.Success && len(emb.Sessions) == 1 &&
		validateSessionLoad(emb.Sessions[0], "embed_tokens", "cpu", "cpu_common", false, false) == nil
	decoderGraphOK := false
	if dec.Success && len(dec.Sessions) == 1 {
		s := dec.Sessions[0]
		decoderGraphOK = validateSessionLoad(s, "decoder", "cuda", "strict_cuda_decoder_certified", true, true) == nil
	}
	combinedOK := comb.Success && len(comb.Sessions) == 2 &&
		validateSessionLoad(comb.Sessions[0], "vision", "cuda", "strict_cuda", true, false) == nil &&
		validateSessionLoad(comb.Sessions[1], "decoder", "cuda", "strict_cuda_decoder_certified", true, true) == nil
	strictAssignmentsOK := visionLoadOK && embedLoadOK && decoderGraphOK && combinedOK
	optionsOK := sameStrings(r.ProbeConfig.CommonSessionOptions, commonSessionOptions) &&
		sameStrings(r.ProbeConfig.StrictSessionOptions, strictSessionOptions) &&
		sameStrings(r.ProbeConfig.DecoderSessionOptions, decoderSessionOptions) &&
		strictAssignmentsOK

	shortCaseOK := short.Success && short.Error == "" && short.Repeat == shortRepeat &&
		short.PrefillChunkTokens == shortChunk && short.MaxNewTokens == maxNewTokensExpected &&
		short.PromptTokens == shortPromptTokens && short.ImageTokens == imageTokensExpected &&
		short.TextPromptTokens == shortTextPromptTokens && short.GeneratedTokens == maxNewTokensExpected &&
		short.PrefillChunks == shortPrefillChunks && short.FinishReason == "max_new_tokens" &&
		sameInts(short.Tokens, []int{1986, 2168}) && short.TokensSHA256 == shortTokenSHA &&
		execOK(short.Execution)
	casesExecOK := true
	for _, c := range r.MemoryCases {
		if !c.Success || c.Error != "" || !execOK(c.Execution) {
			casesExecOK = false
		}
	}
	longMatrixOK := len(r.MemoryCases) == 1+len(longChunks) && casesExecOK
	if !chunkOutputsExact || !shortCaseOK {
		longMatrixOK = false
	}
	chunkPeaksOK := len(chunkPeaks) == len(longChunks) && d.chunkPeakSpread <= 512
	contextScalingOK := d.longPeak > d.shortPeak && d.kvGrowthMiB > 0 && d.nonKVGrowthMiB > 0
	twelveGiBOK := true
	for _, p := range allPeaks {
		if p > gpuTotalMiBExpected {
			twelveGiBOK = false
		}
	}
	if d.longHeadroom >= 1024 || d.longPeak <= 0 {
		twelveGiBOK = false
	}
	destroyOK := true
	for _, s := range r.SessionScenarios {
		if s.PostDestroyMiB-s.ChildStartMiB > 512 {
			destroyOK = false
		}
	}
	if r.EngineLoad.PostDestroyMiB-r.EngineLoad.ChildStartMiB > 512 {
		destroyOK = false
	}
	for _, c := range r.MemoryCases {
		if c.PostDestroyMiB-c.ChildStartMiB > 512 {
			destroyOK = false
		}
	}
	hostOK := r.Host.OS == "windows" && r.Host.Arch == "amd64" && r.Host.GPUTotalMiB == gpuTotalMiBExpected && r.Host.ORTVersion == ortVersion && r.Host.GPUName != "" && r.Host.GPUDriver != ""
	artifactBindingOK := r.PublishedArtifact.ManifestSHA256 == publishedManifestSHA && r.PublishedArtifact.ManifestBytes == publishedManifestBytes &&
		r.CandidateArtifact.ManifestSHA256 == candidateManifestSHA && r.CandidateArtifact.ManifestBytes == candidateManifestBytes &&
		r.CandidateArtifact.RecordSHA256 == candidateRecordSHA && r.CandidateArtifact.RecordBytes == candidateRecordBytes &&
		r.Fixture.SHA256 == fixtureSHA && r.Fixture.Bytes == fixtureBytes &&
		r.Fixture.Width == fixtureWidth && r.Fixture.Height == fixtureHeight &&
		r.CandidateArtifact.DecoderSHA256 == candidateDecoderSHA && r.CandidateArtifact.DecoderBytes == candidateDecoderBytes &&
		r.CandidateArtifact.DecoderDataBytes == decoderDataBytes && r.CandidateArtifact.VisionDataBytes == visionDataBytes && r.CandidateArtifact.EmbedDataBytes == embedDataBytes
	embedCPUOK := embedLoadOK && d.embInc <= 256
	combinedMatchesOK := comb.Success && dec.Success && vis.Success &&
		d.combInc >= d.decInc && d.combInc <= d.decInc+d.visInc+512 && absInt(d.engInc-d.combInc) <= 512
	decoderDominatesOK := d.decInc > 7000 && d.decInc > d.visInc && d.decInc > d.embInc && d.decoderOverheadMiB >= 0
	engineLoadOK := r.EngineLoad.Success && r.EngineLoad.Error == "" && execOK(r.EngineLoad.Execution) && r.EngineLoad.GPU.PeakMiB >= r.EngineLoad.AfterLoadMiB

	maxPeak := maxInts(allPeaks)

	d.gates = []gateCheck{
		{"host_and_gpu_probe", hostOK, fmt.Sprintf("os_arch=%s/%s gpu_probed=true total_mib=%d", r.Host.OS, r.Host.Arch, r.Host.GPUTotalMiB)},
		{"artifact_binding", artifactBindingOK, "published_manifest=" + publishedManifestSHA + " candidate_manifest=" + candidateManifestSHA + " fixture=" + fixtureSHA},
		{"session_probe_strict_assignments", strictAssignmentsOK, "vision_cuda=true decoder_cuda=true embed_cpu=true strict_ep=true"},
		{"session_probe_production_options", optionsOK, "common=7 strict=3 decoder=record_ep_graph+profiling mem_pattern=false cpu_arena=false"},
		{"embed_cpu_no_gpu_footprint", embedCPUOK, fmt.Sprintf("embed_increment_mib=%d max=256", d.embInc)},
		{"combined_load_matches_components", combinedMatchesOK, fmt.Sprintf("combined_increment_mib=%d decoder_increment_mib=%d vision_increment_mib=%d engine_increment_mib=%d tolerance_mib=512", d.combInc, d.decInc, d.visInc, d.engInc)},
		{"decoder_weights_dominate_load", decoderDominatesOK, fmt.Sprintf("decoder_increment_mib=%d weights_file_mib=%.3f min=7000", d.decInc, d.decoderWeightsMiB)},
		{"engine_load_strict_gpu_fp16_v4", engineLoadOK, "provider=cuda strict_ep=true variant=fp16 contract=4 hash_verify=true"},
		{"short_context_case_reproducible", shortCaseOK, "repeat=200 chunk=256 prompt_tokens=686 tokens_exact=true"},
		{"long_context_chunk_matrix_outputs_exact", longMatrixOK && chunkOutputsExact, "chunks=32,64,128,256 repeat=2000 tokens_exact=true"},
		{"long_context_chunk_peaks_bounded", chunkPeaksOK, fmt.Sprintf("chunk_peak_spread_mib=%d max=512", d.chunkPeakSpread)},
		{"context_scaling_kv_plus_workspace", contextScalingOK, fmt.Sprintf("long_peak_mib=%d short_peak_mib=%d kv_exact_mib=%.3f non_kv_mib=%.3f", d.longPeak, d.shortPeak, d.kvGrowthMiB, d.nonKVGrowthMiB)},
		{"twelve_gib_peak_fits_device", twelveGiBOK, fmt.Sprintf("max_peak_mib=%d gpu_total_mib=%d long_headroom_mib=%d threshold_mib=1024", maxPeak, gpuTotalMiBExpected, d.longHeadroom)},
		{"engine_destroy_releases_gpu", destroyOK, "post_destroy_residual_mib<=512 all_cases=true"},
		{"production_code_unchanged", !r.ProductionCodeChanged, "production_code_changed=false published_artifact_modified=false"},
	}
	for _, g := range d.gates {
		if g.Passed {
			d.gatePassed++
		}
	}
	d.gateFailed = len(d.gates) - d.gatePassed
	d.gateAllPassed = d.gateFailed == 0
	d.rootCauseEstablished = d.gatePassed >= 12 && d.gateAllPassed
	return d, nil
}

func absInt(v int) int {
	if v < 0 {
		return -v
	}
	return v
}

func maxInts(v []int) int {
	m := 0
	for i, x := range v {
		if i == 0 || x > m {
			m = x
		}
	}
	return m
}

func validateAnalysis(a analysisRecord, d derivedValues) error {
	if a.GPUTotalMiB != gpuTotalMiBExpected || a.IdleBaselineMiB != d.idleBaseline {
		return errors.New("analysis gpu total or idle baseline mismatch")
	}
	if !near6(a.DecoderWeightsFileMiB, round6(d.decoderWeightsMiB)) {
		return fmt.Errorf("decoder_weights_file_mib=%v want %v", a.DecoderWeightsFileMiB, round6(d.decoderWeightsMiB))
	}
	if a.DecoderLoadIncrementMiB != d.decInc || !near6(a.DecoderLoadOverheadMiB, round6(d.decoderOverheadMiB)) {
		return errors.New("analysis decoder load values mismatch")
	}
	if a.VisionLoadIncrementMiB != d.visInc || a.EmbedCPULoadIncrementMiB != d.embInc || a.CombinedLoadIncrementMiB != d.combInc || a.EngineLoadIncrementMiB != d.engInc || a.EngineOverheadVsCombinedMiB != d.engineOverhead {
		return errors.New("analysis load increment values mismatch")
	}
	if a.ShortContextRuntimeIncrementMiB != d.shortRuntimeInc || a.LongContextRuntimeIncrementMiB != d.longRuntimeInc {
		return errors.New("analysis runtime increment values mismatch")
	}
	if a.ContextGrowthTotalMiB != d.contextGrowth || !near6(a.ContextGrowthKVExactMiB, round6(d.kvGrowthMiB)) || !near6(a.ContextGrowthNonKVMiB, round6(d.nonKVGrowthMiB)) {
		return errors.New("analysis context growth values mismatch")
	}
	if a.ChunkPeakMinMiB != d.chunkPeakMin || a.ChunkPeakMaxMiB != d.chunkPeakMax || a.ChunkPeakSpreadMiB != d.chunkPeakSpread {
		return errors.New("analysis chunk peak values mismatch")
	}
	if a.LongPeakMiB != d.longPeak || a.ShortPeakMiB != d.shortPeak || a.LongHeadroomMiB != d.longHeadroom || a.ShortHeadroomMiB != d.shortHeadroom || a.HypotheticalVisionReleaseHeadroom != d.hypoVisionHeadroom {
		return errors.New("analysis peak/headroom values mismatch")
	}
	if !near6(a.DecoderShareOfEngineLoadPct, d.decoderSharePct) {
		return fmt.Errorf("decoder_share_of_engine_load_pct=%v want %v", a.DecoderShareOfEngineLoadPct, d.decoderSharePct)
	}
	if a.DominantComponent != dominantComponent || a.ContextScalingDriver != contextScalingDriver || a.ChunkSizeSensitivity != chunkSizeSensitivity {
		return errors.New("analysis classification strings mismatch")
	}
	if !tailContains(a.Conclusion, "decoder fp16 weights", "KV exact", "ORT BFC workspace/fragmentation residual", "vision session adds", "peak spread", "slowest chunk prefill", "Peak headroom", "Chunk tuning alone cannot provide robust margin") {
		return errors.New("analysis conclusion missing required findings")
	}
	if len(a.Recommendations) != 4 {
		return fmt.Errorf("analysis recommendations len=%d want 4", len(a.Recommendations))
	}
	recNeedles := []string{">=16 GiB", "Do not tune PrefillChunkTokens", "quantization", "CPU embed_tokens placement"}
	for i, n := range recNeedles {
		if !strings.Contains(a.Recommendations[i], n) {
			return fmt.Errorf("recommendation[%d] missing %q", i, n)
		}
	}
	if len(a.Limitations) != 10 {
		return fmt.Errorf("analysis limitations len=%d want 10", len(a.Limitations))
	}
	limNeedles := []string{"nvidia-smi", "Single host/GPU/artifact scope", "Isolated session probes", "Candidate graph contract v4", "KV exact size", "Chunk sweep", "Hypothetical vision-release", "Background desktop GPU", "No quantization", "Mask decoder"}
	joined := strings.Join(a.Limitations, "\n")
	for _, n := range limNeedles {
		if !strings.Contains(joined, n) {
			return fmt.Errorf("limitations missing %q", n)
		}
	}
	return nil
}

func validateDecision(dec decisionRecord, d derivedValues) error {
	if dec.Recommended || dec.Adopted || dec.PublishedArtifactModified || dec.ProductionDefaultChanged {
		return errors.New("decision adoption flags must be false")
	}
	if dec.RootCauseEstablished != d.rootCauseEstablished {
		return fmt.Errorf("decision root_cause_established=%v want %v", dec.RootCauseEstablished, d.rootCauseEstablished)
	}
	if dec.NextAction != nextActionText {
		return errors.New("decision next_action mismatch")
	}
	return nil
}

func validateGates(r *report, d derivedValues) error {
	if len(r.Gates) != len(expectedGateIDs) || len(d.gates) != len(expectedGateIDs) {
		return fmt.Errorf("gate count=%d computed=%d want %d", len(r.Gates), len(d.gates), len(expectedGateIDs))
	}
	for i, want := range d.gates {
		got := r.Gates[i]
		if got.ID != expectedGateIDs[i] || want.ID != expectedGateIDs[i] {
			return fmt.Errorf("gate[%d] id=%q/%q want %q", i, got.ID, want.ID, expectedGateIDs[i])
		}
		if got.Passed != want.Passed {
			return fmt.Errorf("gate %s passed=%v want %v", got.ID, got.Passed, want.Passed)
		}
		if got.Detail != want.Detail {
			return fmt.Errorf("gate %s detail=%q want %q", got.ID, got.Detail, want.Detail)
		}
	}
	if r.GateTotal != len(expectedGateIDs) || r.GatePassed != d.gatePassed || r.GateFailed != d.gateFailed || r.GateAllPassed != d.gateAllPassed {
		return fmt.Errorf("gate totals total/passed/failed/all=%d/%d/%d/%v want %d/%d/%d/%v", r.GateTotal, r.GatePassed, r.GateFailed, r.GateAllPassed, len(expectedGateIDs), d.gatePassed, d.gateFailed, d.gateAllPassed)
	}
	return nil
}

func validateSourceManifestFile(path, repoRoot string) error {
	raw, err := os.ReadFile(path)
	if err != nil {
		return fmt.Errorf("read source manifest: %w", err)
	}
	if bytes.ContainsRune(raw, '\r') {
		return errors.New("source manifest contains CR byte")
	}
	if len(raw) == 0 || raw[len(raw)-1] != '\n' {
		return errors.New("source manifest must end with LF")
	}
	lines := strings.Split(strings.TrimSuffix(string(raw), "\n"), "\n")
	if len(lines) < 5 {
		return errors.New("source manifest too short")
	}
	wantHeader := []string{
		"# schema " + sourceManifestSchema,
		"# roots " + sourceManifestRoots,
		"# suffixes " + sourceManifestSuffixes,
		"# aggregate_sha256 " + sourceManifestAgg,
		fmt.Sprintf("# files %d lines %d", sourceManifestFiles, sourceManifestLines),
	}
	for i, want := range wantHeader {
		if lines[i] != want {
			return fmt.Errorf("source manifest header[%d]=%q want %q", i, lines[i], want)
		}
	}
	entries := lines[5:]
	if len(entries) != sourceManifestFiles {
		return fmt.Errorf("source manifest entries=%d want %d", len(entries), sourceManifestFiles)
	}
	var prev string
	perFile := make([]string, 0, sourceManifestFiles)
	totalLines := 0
	for i, line := range entries {
		parts := strings.SplitN(line, "  ", 2)
		if len(parts) != 2 || !isSHA256Hex(parts[0]) || parts[1] == "" {
			return fmt.Errorf("source manifest line %d malformed", i+6)
		}
		p := parts[1]
		if prev != "" && p <= prev {
			return fmt.Errorf("source manifest paths not strictly sorted at %q after %q", p, prev)
		}
		prev = p
		if strings.Contains(p, "\\") || strings.HasPrefix(p, "/") || strings.Contains(p, "..") {
			return fmt.Errorf("source manifest path %q not repo-relative POSIX", p)
		}
		if !underSourceRoots(p) {
			return fmt.Errorf("source manifest path %q outside roots", p)
		}
		if !hasSourceSuffix(p) {
			return fmt.Errorf("source manifest path %q has unsupported suffix", p)
		}
		if strings.Contains(p, "memprofilecheck") {
			return fmt.Errorf("source manifest path %q is self-referential checker", p)
		}
		perFile = append(perFile, parts[0])
		if repoRoot != "" {
			full := filepath.Join(repoRoot, filepath.FromSlash(p))
			data, err := os.ReadFile(full)
			if err != nil {
				return fmt.Errorf("source manifest file %q: %w", p, err)
			}
			got := sha256Hex(data)
			if got != parts[0] {
				return fmt.Errorf("source manifest hash mismatch for %s got=%s want=%s", p, got, parts[0])
			}
			totalLines += countSourceLines(data)
		}
	}
	agg := sha256.Sum256([]byte(strings.Join(perFile, "\n") + "\n"))
	if hex.EncodeToString(agg[:]) != sourceManifestAgg {
		return fmt.Errorf("source manifest aggregate sha256=%s want %s", hex.EncodeToString(agg[:]), sourceManifestAgg)
	}
	if repoRoot != "" && totalLines != sourceManifestLines {
		return fmt.Errorf("source manifest recomputed lines=%d want %d", totalLines, sourceManifestLines)
	}
	return nil
}

func underSourceRoots(p string) bool {
	for _, root := range strings.Split(sourceManifestRoots, ",") {
		if strings.HasPrefix(p, root+"/") {
			return true
		}
	}
	return false
}

func hasSourceSuffix(p string) bool {
	for _, suffix := range strings.Split(sourceManifestSuffixes, ",") {
		if strings.HasSuffix(p, suffix) {
			return true
		}
	}
	return false
}

func countSourceLines(data []byte) int {
	n := bytes.Count(data, []byte("\n"))
	if len(data) > 0 && data[len(data)-1] != '\n' {
		n++
	}
	return n
}

func isSHA256Hex(s string) bool {
	if len(s) != 64 {
		return false
	}
	for _, c := range s {
		if (c < '0' || c > '9') && (c < 'a' || c > 'f') {
			return false
		}
	}
	return true
}

func sha256Hex(raw []byte) string {
	sum := sha256.Sum256(raw)
	return hex.EncodeToString(sum[:])
}
