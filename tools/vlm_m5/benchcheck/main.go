// Command benchcheck validates the VLM performance/stability benchmark report
// (vision/vlm/TestRealModelPerformanceBaseline) in pure Go. It checks schema
// and provenance invariants, recomputes medians/percentiles/regression slopes
// from the raw samples instead of trusting summary fields, requires all design
// section 6.3 sections, and optionally binds the report to a local manifest.
package main

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"math"
	"os"
	"regexp"
	"sort"
	"strconv"
	"strings"
	"time"
)

const (
	expectedSchema        = "m5-vlm-bench-v1"
	expectedTool          = "vision/vlm/performance_real_test.go"
	expectedGraphContract = 3
	minStabilityCycles    = 100
	expectedPolicy        = "require_gpu"
	expectedVariant       = "fp16"
	expectedActivation    = "float16"
	benchCheckUsageString = "usage: benchcheck [-manifest PATH] REPORT..."
)

var (
	artifactSHA256Pattern = regexp.MustCompile(`#manifest-sha256:([0-9a-f]{64})$`)
	maxReportBytes        = int64(64 << 20)
)

var requiredTopLevelFields = []string{
	"schema", "tool", "timestamp", "environment", "model_load", "ttft",
	"decode", "kv_scaling", "stability_100_cycle", "inference_peak",
	"profiling", "limits",
}

var requiredEnvFields = []string{
	"goos", "goarch", "go_version", "cgo_enabled", "num_cpu",
	"configured_threads", "policy", "model_dir", "ort_lib", "skip_hash",
	"variant", "allow_unverified", "disable_mem_pattern", "embed_on_gpu",
	"record_ep_graph", "sections", "execution_info", "execution_info_cold",
	"after_load_snapshot", "stability_cycles", "kv_targets",
}

var requiredSections = []string{
	"load", "ttft", "decode", "stability", "kv", "profiling", "limits",
}

var requiredTTFTIDs = []string{
	"square_1to1_1obj", "wide_2obj_640x320", "tall_1obj_320x640",
	"extreme_wide_1024x96", "multi_5obj_480x480",
}

var requiredKVTargets = []int{512, 1024, 2048, 4096}

type benchReport struct {
	Schema        string             `json:"schema"`
	Tool          string             `json:"tool"`
	Timestamp     string             `json:"timestamp"`
	Environment   environmentReport  `json:"environment"`
	Load          map[string]loadRec `json:"model_load"`
	TTFT          []ttftCase         `json:"ttft"`
	Decode        decodeResult       `json:"decode"`
	KV            []kvResult         `json:"kv_scaling"`
	Stability     stabilityResult    `json:"stability_100_cycle"`
	InferencePeak *inferencePeak     `json:"inference_peak"`
	Profiling     *profilingResult   `json:"profiling"`
	Limits        *limitsResult      `json:"limits"`
}

type environmentReport struct {
	GoOS              string          `json:"goos"`
	GoArch            string          `json:"goarch"`
	GoVersion         string          `json:"go_version"`
	CGOEnabled        string          `json:"cgo_enabled"`
	NumCPU            int             `json:"num_cpu"`
	ConfiguredThread  int             `json:"configured_threads"`
	Policy            string          `json:"policy"`
	ModelDir          string          `json:"model_dir"`
	ORTLib            string          `json:"ort_lib"`
	SkipHash          bool            `json:"skip_hash"`
	Variant           string          `json:"variant"`
	AllowUnverified   bool            `json:"allow_unverified"`
	DisableMemPattern bool            `json:"disable_mem_pattern"`
	EmbedOnGPU        bool            `json:"embed_on_gpu"`
	RecordEPGraph     bool            `json:"record_ep_graph"`
	Sections          map[string]bool `json:"sections"`
	ExecutionInfo     executionInfo   `json:"execution_info"`
	ExecutionInfoOld  executionInfo   `json:"execution_info_cold"`
	AfterLoad         snapshot        `json:"after_load_snapshot"`
	StabilityCycles   int             `json:"stability_cycles"`
	KVTargets         []int           `json:"kv_targets"`
}

type executionInfo struct {
	Policy               string `json:"Policy"`
	Provider             string `json:"Provider"`
	ORTReportedVersion   string `json:"ORTReportedVersion"`
	CUDAInitialized      bool   `json:"CUDAInitialized"`
	StrictEP             bool   `json:"StrictEP"`
	VisionProvider       string `json:"VisionProvider"`
	EmbedProvider        string `json:"EmbedProvider"`
	DecoderProvider      string `json:"DecoderProvider"`
	FallbackReason       string `json:"FallbackReason"`
	ModelArtifactID      string `json:"ModelArtifactID"`
	GraphContractVersion string `json:"GraphContractVersion"`
	Variant              string `json:"Variant"`
	ActivationDType      string `json:"ActivationDType"`
}

type loadRec struct {
	TotalMS            float64 `json:"total_ms"`
	ManifestValidateMS float64 `json:"manifest_validate_ms"`
	ORTBorrowMS        float64 `json:"ort_borrow_ms"`
	CompatCheckMS      float64 `json:"compat_check_ms"`
	SessionCreateMS    float64 `json:"session_create_ms"`
	TokenizerLoadMS    float64 `json:"tokenizer_load_ms"`
}

type timingSample struct {
	WallMS            float64 `json:"wall_ms"`
	PromptPrepMS      float64 `json:"prompt_prep_ms"`
	PrefillMS         float64 `json:"prefill_execution_ms"`
	FirstSampleMS     float64 `json:"first_token_sampling_ms"`
	TTFTMS            float64 `json:"ttft_ms"`
	PostFirstTokenMS  float64 `json:"post_first_token_ms"`
	PromptTokens      int     `json:"prompt_tokens"`
	TextPromptTokens  int     `json:"text_prompt_tokens"`
	ImageTokens       int     `json:"image_tokens"`
	GeneratedTokens   int     `json:"generated_tokens"`
	FinishReason      string  `json:"finish_reason"`
	ImageTokensPerSec float64 `json:"image_tokens_per_sec"`
	TextTokensPerSec  float64 `json:"text_prompt_tokens_per_sec"`
	TotalTokensPerSec float64 `json:"total_prefill_tokens_per_sec"`
}

type ttftCase struct {
	ID         string         `json:"id"`
	ImageFile  string         `json:"image_file"`
	Width      int            `json:"width"`
	Height     int            `json:"height"`
	ColdFirst  *timingSample  `json:"cold_first"`
	Warmup     timingSample   `json:"warmup"`
	WarmRuns   []timingSample `json:"warm_runs"`
	WarmMedian timingSample   `json:"warm_median"`
}

type decodeStep struct {
	Step       int     `json:"step"`
	HistoryLen int     `json:"history_len"`
	LatencyMS  float64 `json:"latency_ms"`
}

type decodeResult struct {
	Case               string             `json:"case"`
	MaxNewTokens       int                `json:"max_new_tokens"`
	GeneratedTokens    int                `json:"generated_tokens"`
	FinishReason       string             `json:"finish_reason"`
	PromptTokens       int                `json:"prompt_tokens"`
	ImageTokens        int                `json:"image_tokens"`
	PrefillMS          float64            `json:"prefill_ms"`
	DecodeMS           float64            `json:"decode_ms"`
	DecodeTokensPerSec float64            `json:"decode_tokens_per_sec"`
	DecodeSteps        int                `json:"decode_steps"`
	StepLatencyMS      map[string]float64 `json:"step_latency_percentiles_ms"`
	Steps              []decodeStep       `json:"steps"`
}

type snapshot struct {
	WorkingSetMB           float64 `json:"working_set_mb"`
	PrivateMB              float64 `json:"private_mb"`
	Handles                uint32  `json:"handles"`
	GPUUsedMiB             int64   `json:"gpu_used_mib"`
	ProcessGPUDedicatedMiB float64 `json:"process_gpu_dedicated_mib"`
}

type stabilitySample struct {
	Cycle        int     `json:"cycle"`
	WorkingSetMB float64 `json:"working_set_mb"`
	PrivateMB    float64 `json:"private_mb"`
	Handles      uint32  `json:"handles"`
	GPUUsedMiB   int64   `json:"gpu_used_mib"`
	ElapsedMS    float64 `json:"cycle_elapsed_ms"`
}

type stabilityResult struct {
	Case                   string             `json:"case"`
	Cycles                 int                `json:"cycles"`
	MaxNewTokens           int                `json:"max_new_tokens"`
	WarmupRuns             int                `json:"warmup_runs"`
	Start                  stabilitySample    `json:"start"`
	End                    stabilitySample    `json:"end"`
	SlopePerCycle          map[string]float64 `json:"slope_per_cycle"`
	SlopeFirstHalfPerCycle map[string]float64 `json:"slope_first_half_per_cycle"`
	SlopeLastHalfPerCycle  map[string]float64 `json:"slope_last_half_per_cycle"`
	Samples                []stabilitySample  `json:"samples"`
	TokensConsistent       bool               `json:"tokens_consistent"`
}

type inferencePeak struct {
	Start                    snapshot `json:"start"`
	PeakWorkingSetMB         float64  `json:"peak_working_set_mb"`
	PeakPrivateMB            float64  `json:"peak_private_mb"`
	PeakHandles              uint32   `json:"peak_handles"`
	PeakGPUUsedMiB           int64    `json:"peak_gpu_used_mib"`
	IntraOpThreads           int      `json:"intra_op_threads"`
	ProcessCPUPercentAvg     float64  `json:"process_cpu_percent_avg"`
	ProcessCPUPercentPeak    float64  `json:"process_cpu_percent_peak"`
	SystemCPUPercentAvg      float64  `json:"system_cpu_percent_avg"`
	SystemCPUPercentPeak     float64  `json:"system_cpu_percent_peak"`
	GPUUtilPercentAvg        float64  `json:"gpu_util_percent_avg"`
	GPUUtilPercentPeak       float64  `json:"gpu_util_percent_peak"`
	GPUMemoryUtilPercentAvg  float64  `json:"gpu_memory_util_percent_avg"`
	GPUMemoryUtilPercentPeak float64  `json:"gpu_memory_util_percent_peak"`
	GPUSamples               int      `json:"gpu_samples"`
}

type kvResult struct {
	TargetTokens     int      `json:"target_tokens"`
	ReloadMS         float64  `json:"reload_ms"`
	PromptTokens     int      `json:"prompt_tokens"`
	PrefillMS        float64  `json:"prefill_ms"`
	DecodeStepMS     float64  `json:"decode_step_ms"`
	DecodeStepCount  int      `json:"decode_step_count"`
	Before           snapshot `json:"before"`
	After            snapshot `json:"after"`
	PeakWorkingSetMB float64  `json:"peak_working_set_mb"`
	PeakPrivateMB    float64  `json:"peak_private_mb"`
	PeakHandles      uint32   `json:"peak_handles"`
	GPUUsedBeforeMiB int64    `json:"gpu_used_before_mib"`
	GPUPeakMiB       int64    `json:"gpu_peak_mib"`
	BaseGPUUsedMiB   int64    `json:"baseline_gpu_used_mib"`
	Error            string   `json:"error"`
}

type epProviderStats struct {
	EPName        string         `json:"ep_name"`
	SubgraphCount int            `json:"subgraph_count"`
	NodeCount     int            `json:"node_count"`
	OpCounts      map[string]int `json:"op_counts"`
}

type epSessionStats struct {
	Session      string            `json:"session"`
	Providers    []epProviderStats `json:"providers"`
	TotalNodes   int               `json:"total_nodes"`
	ProviderMode string            `json:"provider_mode"`
	Error        string            `json:"error"`
}

type topOp struct {
	Op    string  `json:"op"`
	Count int     `json:"count"`
	DurUS float64 `json:"dur_us"`
}

type sessionProfile struct {
	Prefix             string             `json:"prefix"`
	Files              []string           `json:"files"`
	SizeBytes          int64              `json:"size_bytes"`
	EventCount         int                `json:"event_count"`
	NodeEventCount     int                `json:"node_event_count"`
	NodeDurationUS     float64            `json:"node_duration_us"`
	ProviderNodeCounts map[string]int     `json:"provider_node_counts"`
	ProviderNodeDurUS  map[string]float64 `json:"provider_node_dur_us"`
	OpCounts           map[string]int     `json:"op_counts"`
	OpDurUS            map[string]float64 `json:"op_dur_us"`
	TopOpsByDuration   []topOp            `json:"top_ops_by_duration"`
	Error              string             `json:"error"`
}

type profilingResult struct {
	Case          string                    `json:"case"`
	PromptTokens  int                       `json:"prompt_tokens"`
	ImageTokens   int                       `json:"image_tokens"`
	Generated     int                       `json:"generated_tokens"`
	ProfileRunMS  float64                   `json:"profile_run_ms"`
	ProfileDir    string                    `json:"profile_dir"`
	Sessions      map[string]sessionProfile `json:"sessions"`
	EPSessionInfo map[string]epSessionStats `json:"ep_assignment_info"`
}

type limitCase struct {
	Width            int     `json:"width"`
	Height           int     `json:"height"`
	RequestedPixels  int     `json:"requested_pixels"`
	PromptTokens     int     `json:"prompt_tokens"`
	ImageTokens      int     `json:"image_tokens"`
	PrefillMS        float64 `json:"prefill_ms"`
	DecodeMS         float64 `json:"decode_ms"`
	StartGPUUsedMiB  int64   `json:"start_gpu_used_mib"`
	PeakGPUUsedMiB   int64   `json:"peak_gpu_used_mib"`
	PeakWorkingSetMB float64 `json:"peak_working_set_mb"`
	PeakPrivateMB    float64 `json:"peak_private_mb"`
	Error            string  `json:"error"`
}

type limitsResult struct {
	ModelMaxPixels int         `json:"model_max_pixels"`
	Cases          []limitCase `json:"cases"`
}

type manifestFile struct {
	FormatVersion string `json:"format_version"`
	Params        struct {
		MaxPixels int `json:"max_pixels"`
	} `json:"params"`
	VLM struct {
		GraphContractVersion int `json:"graph_contract_version"`
		RuntimeCompat        struct {
			MinORTVersion string `json:"min_ort_version"`
			ORTApiVersion int    `json:"ort_api_version"`
		} `json:"runtime_compat"`
		Quantization struct {
			Variants map[string]struct {
				ActivationDType string `json:"activation_dtype"`
				Verified        bool   `json:"verified"`
			} `json:"variants"`
		} `json:"quantization"`
	} `json:"vlm"`
}

type manifestBinding struct {
	Path                 string
	SHA256               string
	GraphContractVersion int
	MaxPixels            int
	MinORTVersion        [3]int
	ORTApiVersion        int
	ActivationDType      string
}

func sha256Bytes(data []byte) string {
	sum := sha256.Sum256(data)
	return hex.EncodeToString(sum[:])
}

func parseSemver(text string) ([3]int, error) {
	var out [3]int
	parts := strings.Split(strings.TrimSpace(text), ".")
	if len(parts) != 3 {
		return out, fmt.Errorf("invalid semantic version %q", text)
	}
	for i, part := range parts {
		if part == "" || (len(part) > 1 && part[0] == '0') {
			return out, fmt.Errorf("invalid semantic version %q", text)
		}
		for _, r := range part {
			if r < '0' || r > '9' {
				return out, fmt.Errorf("invalid semantic version %q", text)
			}
		}
		n, err := strconv.Atoi(part)
		if err != nil {
			return out, fmt.Errorf("invalid semantic version %q", text)
		}
		out[i] = n
	}
	return out, nil
}

func compareSemver(a, b [3]int) int {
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

func loadManifestBinding(path string) (*manifestBinding, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("read manifest %s: %w", path, err)
	}
	var m manifestFile
	if err := json.Unmarshal(raw, &m); err != nil {
		return nil, fmt.Errorf("parse manifest %s: %w", path, err)
	}
	if m.FormatVersion != "1.0" {
		return nil, fmt.Errorf("manifest %s format_version=%q (want 1.0)", path, m.FormatVersion)
	}
	if m.VLM.GraphContractVersion <= 0 {
		return nil, fmt.Errorf("manifest %s graph_contract_version must be > 0", path)
	}
	if m.Params.MaxPixels <= 0 {
		return nil, fmt.Errorf("manifest %s params.max_pixels must be > 0", path)
	}
	minVer, err := parseSemver(m.VLM.RuntimeCompat.MinORTVersion)
	if err != nil {
		return nil, fmt.Errorf("manifest %s min_ort_version: %w", path, err)
	}
	if m.VLM.RuntimeCompat.ORTApiVersion <= 0 {
		return nil, fmt.Errorf("manifest %s ort_api_version must be > 0", path)
	}
	fp16, ok := m.VLM.Quantization.Variants[expectedVariant]
	if !ok {
		return nil, fmt.Errorf("manifest %s missing quantization variant %q", path, expectedVariant)
	}
	if !fp16.Verified {
		return nil, fmt.Errorf("manifest %s variant %q is not verified", path, expectedVariant)
	}
	if fp16.ActivationDType != expectedActivation {
		return nil, fmt.Errorf("manifest %s variant %q activation_dtype=%q (want %q)", path, expectedVariant, fp16.ActivationDType, expectedActivation)
	}
	return &manifestBinding{
		Path:                 path,
		SHA256:               sha256Bytes(raw),
		GraphContractVersion: m.VLM.GraphContractVersion,
		MaxPixels:            m.Params.MaxPixels,
		MinORTVersion:        minVer,
		ORTApiVersion:        m.VLM.RuntimeCompat.ORTApiVersion,
		ActivationDType:      fp16.ActivationDType,
	}, nil
}

func finite(name string, v float64) error {
	if math.IsNaN(v) || math.IsInf(v, 0) {
		return fmt.Errorf("%s must be finite, got %v", name, v)
	}
	return nil
}

func requirePositive(name string, v float64) error {
	if err := finite(name, v); err != nil {
		return err
	}
	if v <= 0 {
		return fmt.Errorf("%s must be > 0, got %v", name, v)
	}
	return nil
}

func requireNonNegative(name string, v float64) error {
	if err := finite(name, v); err != nil {
		return err
	}
	if v < 0 {
		return fmt.Errorf("%s must be >= 0, got %v", name, v)
	}
	return nil
}

func near(name string, got, want, rel float64) error {
	if err := finite(name, got); err != nil {
		return err
	}
	tol := rel * math.Max(1, math.Max(math.Abs(got), math.Abs(want)))
	if math.Abs(got-want) > tol {
		return fmt.Errorf("%s=%v does not match recomputed %v (tolerance %g)", name, got, want, tol)
	}
	return nil
}

func validateTimingSample(prefix string, s timingSample) error {
	if err := requirePositive(prefix+".wall_ms", s.WallMS); err != nil {
		return err
	}
	if err := requireNonNegative(prefix+".prompt_prep_ms", s.PromptPrepMS); err != nil {
		return err
	}
	if err := requirePositive(prefix+".prefill_execution_ms", s.PrefillMS); err != nil {
		return err
	}
	if err := requireNonNegative(prefix+".first_token_sampling_ms", s.FirstSampleMS); err != nil {
		return err
	}
	if err := requirePositive(prefix+".ttft_ms", s.TTFTMS); err != nil {
		return err
	}
	if err := near(prefix+".ttft_ms", s.TTFTMS, s.PromptPrepMS+s.PrefillMS+s.FirstSampleMS, 1e-5); err != nil {
		return err
	}
	if s.WallMS+1e-6 < s.TTFTMS {
		return fmt.Errorf("%s.wall_ms=%v is smaller than ttft_ms=%v", prefix, s.WallMS, s.TTFTMS)
	}
	wantPost := math.Max(0, s.WallMS-s.TTFTMS)
	if err := near(prefix+".post_first_token_ms", s.PostFirstTokenMS, wantPost, 1e-4); err != nil {
		return err
	}
	if s.PromptTokens <= 0 || s.TextPromptTokens <= 0 || s.ImageTokens < 0 {
		return fmt.Errorf("%s token counts invalid: prompt=%d text=%d image=%d", prefix, s.PromptTokens, s.TextPromptTokens, s.ImageTokens)
	}
	if s.PromptTokens != s.TextPromptTokens+s.ImageTokens {
		return fmt.Errorf("%s.prompt_tokens=%d != text_prompt_tokens+image_tokens=%d", prefix, s.PromptTokens, s.TextPromptTokens+s.ImageTokens)
	}
	if s.GeneratedTokens <= 0 || s.FinishReason == "" {
		return fmt.Errorf("%s generated_tokens/finish_reason invalid", prefix)
	}
	prefillSec := s.PrefillMS / 1000
	if err := near(prefix+".image_tokens_per_sec", s.ImageTokensPerSec, float64(s.ImageTokens)/prefillSec, 1e-6); err != nil {
		return err
	}
	if err := near(prefix+".text_prompt_tokens_per_sec", s.TextTokensPerSec, float64(s.TextPromptTokens)/prefillSec, 1e-6); err != nil {
		return err
	}
	if err := near(prefix+".total_prefill_tokens_per_sec", s.TotalTokensPerSec, float64(s.PromptTokens)/prefillSec, 1e-6); err != nil {
		return err
	}
	return nil
}

func medianFloat(vals []float64) float64 {
	if len(vals) == 0 {
		return 0
	}
	c := append([]float64(nil), vals...)
	sort.Float64s(c)
	return c[len(c)/2]
}

func validateTimingMedian(prefix string, runs []timingSample, med timingSample) error {
	if len(runs) < 5 {
		return fmt.Errorf("%s.warm_runs has %d entries (want >= 5)", prefix, len(runs))
	}
	fields := []struct {
		name string
		get  func(timingSample) float64
		got  float64
	}{
		{"wall_ms", func(s timingSample) float64 { return s.WallMS }, med.WallMS},
		{"prompt_prep_ms", func(s timingSample) float64 { return s.PromptPrepMS }, med.PromptPrepMS},
		{"prefill_execution_ms", func(s timingSample) float64 { return s.PrefillMS }, med.PrefillMS},
		{"first_token_sampling_ms", func(s timingSample) float64 { return s.FirstSampleMS }, med.FirstSampleMS},
		{"ttft_ms", func(s timingSample) float64 { return s.TTFTMS }, med.TTFTMS},
		{"post_first_token_ms", func(s timingSample) float64 { return s.PostFirstTokenMS }, med.PostFirstTokenMS},
		{"image_tokens_per_sec", func(s timingSample) float64 { return s.ImageTokensPerSec }, med.ImageTokensPerSec},
		{"text_prompt_tokens_per_sec", func(s timingSample) float64 { return s.TextTokensPerSec }, med.TextTokensPerSec},
		{"total_prefill_tokens_per_sec", func(s timingSample) float64 { return s.TotalTokensPerSec }, med.TotalTokensPerSec},
	}
	for _, f := range fields {
		vals := make([]float64, len(runs))
		for i, s := range runs {
			vals[i] = f.get(s)
		}
		want := medianFloat(vals)
		if err := near(prefix+".warm_median."+f.name, f.got, want, 1e-6); err != nil {
			return err
		}
	}
	first := runs[0]
	if med.PromptTokens != first.PromptTokens || med.TextPromptTokens != first.TextPromptTokens ||
		med.ImageTokens != first.ImageTokens || med.GeneratedTokens != first.GeneratedTokens ||
		med.FinishReason != first.FinishReason {
		return fmt.Errorf("%s.warm_median integer/string fields do not match first warm run", prefix)
	}
	if med.WallMS <= 0 || med.PrefillMS <= 0 || med.TTFTMS <= 0 || med.PostFirstTokenMS < 0 ||
		med.PromptPrepMS < 0 || med.FirstSampleMS < 0 {
		return fmt.Errorf("%s.warm_median timing fields invalid", prefix)
	}
	if med.PromptTokens <= 0 || med.TextPromptTokens <= 0 || med.ImageTokens < 0 || med.GeneratedTokens <= 0 || med.FinishReason == "" {
		return fmt.Errorf("%s.warm_median token fields invalid", prefix)
	}
	if err := finite(prefix+".warm_median.image_tokens_per_sec", med.ImageTokensPerSec); err != nil {
		return err
	}
	if err := finite(prefix+".warm_median.text_prompt_tokens_per_sec", med.TextTokensPerSec); err != nil {
		return err
	}
	if err := finite(prefix+".warm_median.total_prefill_tokens_per_sec", med.TotalTokensPerSec); err != nil {
		return err
	}
	return nil
}

func validateLoad(prefix string, p loadRec) error {
	if err := requirePositive(prefix+".total_ms", p.TotalMS); err != nil {
		return err
	}
	parts := []struct {
		name string
		v    float64
	}{
		{"manifest_validate_ms", p.ManifestValidateMS},
		{"ort_borrow_ms", p.ORTBorrowMS},
		{"compat_check_ms", p.CompatCheckMS},
		{"session_create_ms", p.SessionCreateMS},
		{"tokenizer_load_ms", p.TokenizerLoadMS},
	}
	for _, part := range parts {
		if err := requireNonNegative(prefix+"."+part.name, part.v); err != nil {
			return err
		}
		if part.v > p.TotalMS+1 {
			return fmt.Errorf("%s.%s=%v exceeds total_ms=%v", prefix, part.name, part.v, p.TotalMS)
		}
	}
	return nil
}

func validateTTFT(cases []ttftCase) error {
	seen := map[string]bool{}
	for i, c := range cases {
		prefix := fmt.Sprintf("ttft[%d]", i)
		if c.ID == "" || seen[c.ID] {
			return fmt.Errorf("%s id %q is empty or duplicated", prefix, c.ID)
		}
		seen[c.ID] = true
		if c.ImageFile == "" || c.Width <= 0 || c.Height <= 0 {
			return fmt.Errorf("%s image_file/width/height invalid", prefix)
		}
		if err := validateTimingSample(prefix+".warmup", c.Warmup); err != nil {
			return err
		}
		if c.ColdFirst != nil {
			if err := validateTimingSample(prefix+".cold_first", *c.ColdFirst); err != nil {
				return err
			}
		}
		if len(c.WarmRuns) < 5 {
			return fmt.Errorf("%s.warm_runs has %d entries (want >= 5)", prefix, len(c.WarmRuns))
		}
		for j, run := range c.WarmRuns {
			if err := validateTimingSample(fmt.Sprintf("%s.warm_runs[%d]", prefix, j), run); err != nil {
				return err
			}
		}
		if err := validateTimingMedian(prefix, c.WarmRuns, c.WarmMedian); err != nil {
			return err
		}
	}
	for _, id := range requiredTTFTIDs {
		if !seen[id] {
			return fmt.Errorf("ttft missing required case %q", id)
		}
	}
	if len(cases) != len(requiredTTFTIDs) {
		return fmt.Errorf("ttft has %d cases (want %d)", len(cases), len(requiredTTFTIDs))
	}
	if cases[0].ColdFirst == nil {
		return errors.New("ttft[0].cold_first is required")
	}
	return nil
}

func percentileSorted(sorted []float64, p float64) float64 {
	if len(sorted) == 0 {
		return 0
	}
	if p <= 0 {
		return sorted[0]
	}
	if p >= 100 {
		return sorted[len(sorted)-1]
	}
	pos := (p / 100) * float64(len(sorted)-1)
	lo := int(math.Floor(pos))
	hi := int(math.Ceil(pos))
	if lo == hi {
		return sorted[lo]
	}
	frac := pos - float64(lo)
	return sorted[lo]*(1-frac) + sorted[hi]*frac
}

func validateDecode(d *decodeResult) error {
	if d.Case == "" {
		return errors.New("decode.case is empty")
	}
	if d.MaxNewTokens < 2 || d.GeneratedTokens != d.MaxNewTokens {
		return fmt.Errorf("decode generated_tokens=%d max_new_tokens=%d invalid", d.GeneratedTokens, d.MaxNewTokens)
	}
	if d.FinishReason == "" {
		return errors.New("decode.finish_reason is empty")
	}
	if d.PromptTokens <= 0 || d.ImageTokens <= 0 || d.ImageTokens > d.PromptTokens {
		return fmt.Errorf("decode prompt/image tokens invalid: %d/%d", d.PromptTokens, d.ImageTokens)
	}
	if err := requirePositive("decode.prefill_ms", d.PrefillMS); err != nil {
		return err
	}
	if err := requirePositive("decode.decode_ms", d.DecodeMS); err != nil {
		return err
	}
	if d.DecodeSteps != d.GeneratedTokens-1 || len(d.Steps) != d.DecodeSteps {
		return fmt.Errorf("decode steps=%d len=%d generated=%d", d.DecodeSteps, len(d.Steps), d.GeneratedTokens)
	}
	if err := near("decode.decode_tokens_per_sec", d.DecodeTokensPerSec, float64(d.DecodeSteps)/(d.DecodeMS/1000), 1e-6); err != nil {
		return err
	}
	vals := make([]float64, 0, len(d.Steps))
	for i, s := range d.Steps {
		if s.Step != i {
			return fmt.Errorf("decode.steps[%d].step=%d (want %d)", i, s.Step, i)
		}
		if s.HistoryLen != d.PromptTokens+i {
			return fmt.Errorf("decode.steps[%d].history_len=%d (want %d)", i, s.HistoryLen, d.PromptTokens+i)
		}
		if err := requirePositive(fmt.Sprintf("decode.steps[%d].latency_ms", i), s.LatencyMS); err != nil {
			return err
		}
		vals = append(vals, s.LatencyMS)
	}
	sort.Float64s(vals)
	for _, p := range []struct {
		key string
		pct float64
	}{{"min", 0}, {"p50", 50}, {"p90", 90}, {"p95", 95}, {"max", 100}} {
		got, ok := d.StepLatencyMS[p.key]
		if !ok {
			return fmt.Errorf("decode.step_latency_percentiles_ms.%s is missing", p.key)
		}
		if err := near("decode.step_latency_percentiles_ms."+p.key, got, percentileSorted(vals, p.pct), 1e-6); err != nil {
			return err
		}
	}
	if d.StepLatencyMS["min"] > d.StepLatencyMS["p50"]+1e-6 ||
		d.StepLatencyMS["p50"] > d.StepLatencyMS["p90"]+1e-6 ||
		d.StepLatencyMS["p90"] > d.StepLatencyMS["p95"]+1e-6 ||
		d.StepLatencyMS["p95"] > d.StepLatencyMS["max"]+1e-6 {
		return errors.New("decode step latency percentiles are not monotonic")
	}
	return nil
}

func stabilityValue(s stabilitySample, key string) (float64, bool) {
	switch key {
	case "working_set_mb":
		return s.WorkingSetMB, true
	case "private_mb":
		return s.PrivateMB, true
	case "handles":
		return float64(s.Handles), true
	case "gpu_used_mib":
		return float64(s.GPUUsedMiB), true
	default:
		return 0, false
	}
}

func regressionSlope(samples []stabilitySample, key string) float64 {
	n := float64(len(samples))
	if n < 2 {
		return 0
	}
	var sumX, sumY, sumXY, sumXX float64
	for _, s := range samples {
		y, _ := stabilityValue(s, key)
		x := float64(s.Cycle)
		sumX += x
		sumY += y
		sumXY += x * y
		sumXX += x * x
	}
	den := n*sumXX - sumX*sumX
	if den == 0 {
		return 0
	}
	return (n*sumXY - sumX*sumY) / den
}

func validateSlopeMap(name string, got map[string]float64, samples []stabilitySample) error {
	for _, key := range []string{"working_set_mb", "private_mb", "handles", "gpu_used_mib"} {
		v, ok := got[key]
		if !ok {
			return fmt.Errorf("%s.%s is missing", name, key)
		}
		if err := near(name+"."+key, v, regressionSlope(samples, key), 1e-5); err != nil {
			return err
		}
	}
	return nil
}

func sameStabilitySample(a, b stabilitySample) bool {
	return a.Cycle == b.Cycle && a.WorkingSetMB == b.WorkingSetMB && a.PrivateMB == b.PrivateMB &&
		a.Handles == b.Handles && a.GPUUsedMiB == b.GPUUsedMiB && a.ElapsedMS == b.ElapsedMS
}

func validateStability(s *stabilityResult, envCycles int) error {
	if s.Case == "" || s.WarmupRuns < 1 || s.MaxNewTokens < 1 {
		return errors.New("stability_100_cycle case/warmup_runs/max_new_tokens invalid")
	}
	if s.Cycles < minStabilityCycles {
		return fmt.Errorf("stability_100_cycle.cycles=%d must be >= %d", s.Cycles, minStabilityCycles)
	}
	if envCycles != s.Cycles {
		return fmt.Errorf("environment.stability_cycles=%d does not match stability_100_cycle.cycles=%d", envCycles, s.Cycles)
	}
	if !s.TokensConsistent {
		return errors.New("stability_100_cycle.tokens_consistent must be true")
	}
	expectedCycles := make([]int, 0, s.Cycles/10+2)
	for c := 10; c <= s.Cycles; c += 10 {
		expectedCycles = append(expectedCycles, c)
	}
	if expectedCycles[len(expectedCycles)-1] != s.Cycles {
		expectedCycles = append(expectedCycles, s.Cycles)
	}
	if len(s.Samples) != len(expectedCycles)+1 {
		return fmt.Errorf("stability_100_cycle.samples has %d entries (want %d: cycle 0 + every 10 + final)", len(s.Samples), len(expectedCycles)+1)
	}
	if s.Samples[0].Cycle != 0 {
		return fmt.Errorf("stability_100_cycle.samples[0].cycle=%d (want 0)", s.Samples[0].Cycle)
	}
	for i := range expectedCycles {
		if s.Samples[i+1].Cycle != expectedCycles[i] {
			return fmt.Errorf("stability_100_cycle.samples[%d].cycle=%d (want %d)", i+1, s.Samples[i+1].Cycle, expectedCycles[i])
		}
	}
	for i, smp := range s.Samples {
		prefix := fmt.Sprintf("stability_100_cycle.samples[%d]", i)
		if err := requirePositive(prefix+".working_set_mb", smp.WorkingSetMB); err != nil {
			return err
		}
		if err := requirePositive(prefix+".private_mb", smp.PrivateMB); err != nil {
			return err
		}
		if smp.Handles == 0 {
			return fmt.Errorf("%s.handles must be > 0", prefix)
		}
		if smp.GPUUsedMiB <= 0 {
			return fmt.Errorf("%s.gpu_used_mib must be > 0", prefix)
		}
		if err := requireNonNegative(prefix+".cycle_elapsed_ms", smp.ElapsedMS); err != nil {
			return err
		}
		if i == 0 && smp.ElapsedMS != 0 {
			return fmt.Errorf("%s.cycle_elapsed_ms=%v (want 0 for start sample)", prefix, smp.ElapsedMS)
		}
	}
	if !sameStabilitySample(s.Start, s.Samples[0]) {
		return errors.New("stability_100_cycle.start does not match samples[0]")
	}
	if !sameStabilitySample(s.End, s.Samples[len(s.Samples)-1]) {
		return errors.New("stability_100_cycle.end does not match last sample")
	}
	if s.End.Cycle != s.Cycles {
		return fmt.Errorf("stability_100_cycle.end.cycle=%d (want %d)", s.End.Cycle, s.Cycles)
	}
	if err := validateSlopeMap("stability_100_cycle.slope_per_cycle", s.SlopePerCycle, s.Samples); err != nil {
		return err
	}
	firstHalf := make([]stabilitySample, 0, len(s.Samples))
	lastHalf := make([]stabilitySample, 0, len(s.Samples))
	for _, smp := range s.Samples {
		if smp.Cycle <= s.Cycles/2 {
			firstHalf = append(firstHalf, smp)
		}
		if smp.Cycle >= s.Cycles/2 {
			lastHalf = append(lastHalf, smp)
		}
	}
	if err := validateSlopeMap("stability_100_cycle.slope_first_half_per_cycle", s.SlopeFirstHalfPerCycle, firstHalf); err != nil {
		return err
	}
	if err := validateSlopeMap("stability_100_cycle.slope_last_half_per_cycle", s.SlopeLastHalfPerCycle, lastHalf); err != nil {
		return err
	}
	return nil
}

func validateSnapshot(prefix string, s snapshot) error {
	if err := requirePositive(prefix+".working_set_mb", s.WorkingSetMB); err != nil {
		return err
	}
	if err := requirePositive(prefix+".private_mb", s.PrivateMB); err != nil {
		return err
	}
	if s.Handles == 0 {
		return fmt.Errorf("%s.handles must be > 0", prefix)
	}
	if s.GPUUsedMiB <= 0 {
		return fmt.Errorf("%s.gpu_used_mib must be > 0", prefix)
	}
	return nil
}

func validateInferencePeak(p *inferencePeak, env environmentReport) error {
	if p == nil {
		return errors.New("inference_peak is required")
	}
	if err := validateSnapshot("inference_peak.start", p.Start); err != nil {
		return err
	}
	if err := requirePositive("inference_peak.peak_working_set_mb", p.PeakWorkingSetMB); err != nil {
		return err
	}
	if err := requirePositive("inference_peak.peak_private_mb", p.PeakPrivateMB); err != nil {
		return err
	}
	if p.PeakWorkingSetMB+1e-6 < p.Start.WorkingSetMB {
		return fmt.Errorf("inference_peak.peak_working_set_mb=%v < start %v", p.PeakWorkingSetMB, p.Start.WorkingSetMB)
	}
	if p.PeakPrivateMB+1e-6 < p.Start.PrivateMB {
		return fmt.Errorf("inference_peak.peak_private_mb=%v < start %v", p.PeakPrivateMB, p.Start.PrivateMB)
	}
	if p.PeakHandles == 0 || p.PeakHandles < p.Start.Handles {
		return fmt.Errorf("inference_peak.peak_handles=%d invalid (start %d)", p.PeakHandles, p.Start.Handles)
	}
	if p.PeakGPUUsedMiB <= 0 {
		return fmt.Errorf("inference_peak.peak_gpu_used_mib=%d must be > 0", p.PeakGPUUsedMiB)
	}
	if p.IntraOpThreads != env.ConfiguredThread {
		return fmt.Errorf("inference_peak.intra_op_threads=%d != environment.configured_threads=%d", p.IntraOpThreads, env.ConfiguredThread)
	}
	stats := []struct {
		name string
		avg  float64
		peak float64
		max  float64
	}{
		{"process_cpu_percent", p.ProcessCPUPercentAvg, p.ProcessCPUPercentPeak, float64(env.NumCPU) * 100},
		{"system_cpu_percent", p.SystemCPUPercentAvg, p.SystemCPUPercentPeak, 100},
		{"gpu_util_percent", p.GPUUtilPercentAvg, p.GPUUtilPercentPeak, 100},
		{"gpu_memory_util_percent", p.GPUMemoryUtilPercentAvg, p.GPUMemoryUtilPercentPeak, 100},
	}
	for _, st := range stats {
		if err := requireNonNegative("inference_peak."+st.name+"_avg", st.avg); err != nil {
			return err
		}
		if err := requireNonNegative("inference_peak."+st.name+"_peak", st.peak); err != nil {
			return err
		}
		if st.avg > st.peak+1e-6 {
			return fmt.Errorf("inference_peak.%s_avg=%v > peak=%v", st.name, st.avg, st.peak)
		}
		if st.peak > st.max+1e-6 {
			return fmt.Errorf("inference_peak.%s_peak=%v exceeds max %v", st.name, st.peak, st.max)
		}
	}
	if p.GPUSamples <= 0 {
		return fmt.Errorf("inference_peak.gpu_samples=%d must be > 0", p.GPUSamples)
	}
	return nil
}

func validateKV(entries []kvResult, env environmentReport) error {
	if len(env.KVTargets) == 0 {
		return errors.New("environment.kv_targets is empty")
	}
	targetSeen := map[int]bool{}
	for _, target := range env.KVTargets {
		targetSeen[target] = true
	}
	for _, target := range requiredKVTargets {
		if !targetSeen[target] {
			return fmt.Errorf("environment.kv_targets missing required target %d", target)
		}
	}
	if len(entries) != len(env.KVTargets) {
		return fmt.Errorf("kv_scaling has %d entries (want %d matching environment.kv_targets)", len(entries), len(env.KVTargets))
	}
	for i, kv := range entries {
		prefix := fmt.Sprintf("kv_scaling[%d]", i)
		if kv.TargetTokens != env.KVTargets[i] {
			return fmt.Errorf("%s.target_tokens=%d (want %d)", prefix, kv.TargetTokens, env.KVTargets[i])
		}
		if kv.Error != "" {
			return fmt.Errorf("%s target %d reported error: %s", prefix, kv.TargetTokens, kv.Error)
		}
		if kv.PromptTokens != kv.TargetTokens {
			return fmt.Errorf("%s.prompt_tokens=%d (want %d)", prefix, kv.PromptTokens, kv.TargetTokens)
		}
		if err := requirePositive(prefix+".prefill_ms", kv.PrefillMS); err != nil {
			return err
		}
		if err := requirePositive(prefix+".decode_step_ms", kv.DecodeStepMS); err != nil {
			return err
		}
		if kv.DecodeStepCount < 1 {
			return fmt.Errorf("%s.decode_step_count=%d must be >= 1", prefix, kv.DecodeStepCount)
		}
		if err := requirePositive(prefix+".peak_working_set_mb", kv.PeakWorkingSetMB); err != nil {
			return err
		}
		if err := requirePositive(prefix+".peak_private_mb", kv.PeakPrivateMB); err != nil {
			return err
		}
		if kv.PeakHandles == 0 {
			return fmt.Errorf("%s.peak_handles must be > 0", prefix)
		}
		if kv.GPUPeakMiB <= 0 || kv.BaseGPUUsedMiB <= 0 || kv.GPUUsedBeforeMiB <= 0 {
			return fmt.Errorf("%s GPU counters must be > 0 (peak=%d base=%d before=%d)", prefix, kv.GPUPeakMiB, kv.BaseGPUUsedMiB, kv.GPUUsedBeforeMiB)
		}
		if err := validateSnapshot(prefix+".before", kv.Before); err != nil {
			return err
		}
		if err := validateSnapshot(prefix+".after", kv.After); err != nil {
			return err
		}
	}
	return nil
}

func validateProfiling(p *profilingResult, info executionInfo) error {
	if p == nil {
		return errors.New("profiling is required")
	}
	if p.Case == "" || p.PromptTokens <= 0 || p.ImageTokens <= 0 || p.Generated <= 0 {
		return errors.New("profiling case/token counts invalid")
	}
	if err := requirePositive("profiling.profile_run_ms", p.ProfileRunMS); err != nil {
		return err
	}
	if p.ProfileDir == "" {
		return errors.New("profiling.profile_dir is empty")
	}
	for _, name := range []string{"vision", "embed", "decoder"} {
		sp, ok := p.Sessions[name]
		if !ok {
			return fmt.Errorf("profiling.sessions.%s is missing", name)
		}
		prefix := "profiling.sessions." + name
		if sp.Error != "" {
			return fmt.Errorf("%s reported error: %s", prefix, sp.Error)
		}
		if sp.Prefix == "" || len(sp.Files) == 0 || sp.SizeBytes <= 0 {
			return fmt.Errorf("%s files/prefix/size_bytes invalid", prefix)
		}
		if sp.EventCount <= 0 || sp.NodeEventCount <= 0 {
			return fmt.Errorf("%s event_count/node_event_count must be > 0", prefix)
		}
		if err := requirePositive(prefix+".node_duration_us", sp.NodeDurationUS); err != nil {
			return err
		}
		if len(sp.ProviderNodeCounts) == 0 || len(sp.OpCounts) == 0 || len(sp.TopOpsByDuration) == 0 {
			return fmt.Errorf("%s provider/op counts are empty", prefix)
		}
		wantMode := "cuda"
		wantEP := "CUDAExecutionProvider"
		if name == "embed" {
			wantMode = "cpu"
			wantEP = "CPUExecutionProvider"
		}
		st, ok := p.EPSessionInfo[name]
		if !ok {
			return fmt.Errorf("profiling.ep_assignment_info.%s is missing", name)
		}
		epPrefix := "profiling.ep_assignment_info." + name
		if st.Error != "" {
			return fmt.Errorf("%s reported error: %s", epPrefix, st.Error)
		}
		if st.ProviderMode != wantMode {
			return fmt.Errorf("%s.provider_mode=%q (want %q)", epPrefix, st.ProviderMode, wantMode)
		}
		if len(st.Providers) == 0 || st.TotalNodes <= 0 {
			return fmt.Errorf("%s providers/total_nodes invalid", epPrefix)
		}
		sum := 0
		foundEP := false
		for _, prov := range st.Providers {
			if prov.EPName == "" || prov.NodeCount <= 0 || len(prov.OpCounts) == 0 {
				return fmt.Errorf("%s provider entry invalid", epPrefix)
			}
			if prov.EPName == wantEP {
				foundEP = true
			}
			sum += prov.NodeCount
		}
		if !foundEP {
			return fmt.Errorf("%s missing %s", epPrefix, wantEP)
		}
		if sum != st.TotalNodes {
			return fmt.Errorf("%s.total_nodes=%d != sum provider node_count=%d", epPrefix, st.TotalNodes, sum)
		}
	}
	if info.VisionProvider != "cuda" || info.DecoderProvider != "cuda" || info.EmbedProvider != "cpu" {
		return fmt.Errorf("execution_info providers invalid: vision=%q embed=%q decoder=%q", info.VisionProvider, info.EmbedProvider, info.DecoderProvider)
	}
	return nil
}

func validateLimits(l *limitsResult) error {
	if l == nil {
		return errors.New("limits is required")
	}
	if l.ModelMaxPixels <= 0 {
		return fmt.Errorf("limits.model_max_pixels=%d must be > 0", l.ModelMaxPixels)
	}
	if len(l.Cases) == 0 {
		return errors.New("limits.cases is empty")
	}
	seen1216OK := false
	seen1280Err := false
	for i, c := range l.Cases {
		prefix := fmt.Sprintf("limits.cases[%d]", i)
		if c.Width <= 0 || c.Height <= 0 || c.RequestedPixels != c.Width*c.Height {
			return fmt.Errorf("%s dimensions/requested_pixels invalid", prefix)
		}
		if c.PeakGPUUsedMiB <= 0 {
			return fmt.Errorf("%s.peak_gpu_used_mib=%d must be > 0", prefix, c.PeakGPUUsedMiB)
		}
		if c.PeakWorkingSetMB <= 0 || c.PeakPrivateMB <= 0 {
			return fmt.Errorf("%s peak memory must be > 0", prefix)
		}
		if c.Error != "" {
			if c.Width == 1280 && c.Height == 1280 {
				seen1280Err = true
			}
		} else {
			if c.PromptTokens <= 0 || c.ImageTokens <= 0 {
				return fmt.Errorf("%s successful case prompt/image tokens invalid", prefix)
			}
			if err := requirePositive(prefix+".prefill_ms", c.PrefillMS); err != nil {
				return err
			}
			if err := requirePositive(prefix+".decode_ms", c.DecodeMS); err != nil {
				return err
			}
			if c.Width > 1216 || c.Height > 1216 {
				return fmt.Errorf("%s %dx%d is above the 1216 safety envelope but has no error", prefix, c.Width, c.Height)
			}
			if c.Width == 1216 && c.Height == 1216 {
				seen1216OK = true
			}
		}
	}
	if !seen1216OK {
		return errors.New("limits.cases missing successful 1216x1216 boundary case")
	}
	if !seen1280Err {
		return errors.New("limits.cases missing fail-closed 1280x1280 case")
	}
	return nil
}

func validateExecutionInfo(prefix string, info executionInfo) (string, error) {
	if info.Policy != expectedPolicy {
		return "", fmt.Errorf("%s.Policy=%q (want %q)", prefix, info.Policy, expectedPolicy)
	}
	if info.Provider != "cuda" {
		return "", fmt.Errorf("%s.Provider=%q (want cuda)", prefix, info.Provider)
	}
	if !info.CUDAInitialized {
		return "", fmt.Errorf("%s.CUDAInitialized must be true", prefix)
	}
	if !info.StrictEP {
		return "", fmt.Errorf("%s.StrictEP must be true", prefix)
	}
	if info.VisionProvider != "cuda" || info.DecoderProvider != "cuda" || info.EmbedProvider != "cpu" {
		return "", fmt.Errorf("%s providers invalid: vision=%q embed=%q decoder=%q", prefix, info.VisionProvider, info.EmbedProvider, info.DecoderProvider)
	}
	if info.FallbackReason != "" {
		return "", fmt.Errorf("%s.FallbackReason=%q (want empty)", prefix, info.FallbackReason)
	}
	if _, err := parseSemver(info.ORTReportedVersion); err != nil {
		return "", fmt.Errorf("%s.ORTReportedVersion: %w", prefix, err)
	}
	m := artifactSHA256Pattern.FindStringSubmatch(info.ModelArtifactID)
	if len(m) != 2 {
		return "", fmt.Errorf("%s.ModelArtifactID=%q does not end with #manifest-sha256:<64 lowercase hex>", prefix, info.ModelArtifactID)
	}
	if info.GraphContractVersion != strconv.Itoa(expectedGraphContract) {
		return "", fmt.Errorf("%s.GraphContractVersion=%q (want %q)", prefix, info.GraphContractVersion, strconv.Itoa(expectedGraphContract))
	}
	if info.Variant != expectedVariant {
		return "", fmt.Errorf("%s.Variant=%q (want %q)", prefix, info.Variant, expectedVariant)
	}
	if info.ActivationDType != expectedActivation {
		return "", fmt.Errorf("%s.ActivationDType=%q (want %q)", prefix, info.ActivationDType, expectedActivation)
	}
	return m[1], nil
}

func validateReport(rep *benchReport, binding *manifestBinding) error {
	if rep.Schema != expectedSchema {
		return fmt.Errorf("schema=%q (want %q)", rep.Schema, expectedSchema)
	}
	if rep.Tool != expectedTool {
		return fmt.Errorf("tool=%q (want %q)", rep.Tool, expectedTool)
	}
	if _, err := time.Parse(time.RFC3339, rep.Timestamp); err != nil {
		return fmt.Errorf("timestamp=%q is not RFC3339: %v", rep.Timestamp, err)
	}
	env := rep.Environment
	if env.GoOS == "" || env.GoArch == "" {
		return errors.New("environment.goos/goarch is empty")
	}
	if !strings.HasPrefix(env.GoVersion, "go") {
		return fmt.Errorf("environment.go_version=%q invalid", env.GoVersion)
	}
	if env.CGOEnabled != "0" {
		return fmt.Errorf("environment.cgo_enabled=%q (want 0)", env.CGOEnabled)
	}
	if env.NumCPU <= 0 || env.ConfiguredThread < 1 {
		return fmt.Errorf("environment num_cpu=%d configured_threads=%d invalid", env.NumCPU, env.ConfiguredThread)
	}
	if env.Policy != expectedPolicy {
		return fmt.Errorf("environment.policy=%q (want %q)", env.Policy, expectedPolicy)
	}
	if env.Variant != expectedVariant {
		return fmt.Errorf("environment.variant=%q (want %q)", env.Variant, expectedVariant)
	}
	if env.AllowUnverified {
		return errors.New("environment.allow_unverified must be false")
	}
	if !env.DisableMemPattern {
		return errors.New("environment.disable_mem_pattern must be true")
	}
	if env.EmbedOnGPU {
		return errors.New("environment.embed_on_gpu must be false")
	}
	if !env.RecordEPGraph {
		return errors.New("environment.record_ep_graph must be true")
	}
	if env.ModelDir == "" || env.ORTLib == "" {
		return errors.New("environment.model_dir/ort_lib is empty")
	}
	if !strings.HasSuffix(strings.ToLower(strings.ReplaceAll(env.ORTLib, "\\", "/")), "/lib/onnxruntime.dll") &&
		!strings.EqualFold(strings.ReplaceAll(env.ORTLib, "\\", "/"), "onnxruntime.dll") {
		return fmt.Errorf("environment.ort_lib=%q does not end with lib/onnxruntime.dll", env.ORTLib)
	}
	for _, sec := range requiredSections {
		if !env.Sections[sec] {
			return fmt.Errorf("environment.sections.%s must be true", sec)
		}
	}
	if err := validateSnapshot("environment.after_load_snapshot", env.AfterLoad); err != nil {
		return err
	}
	artifactSHA, err := validateExecutionInfo("environment.execution_info", env.ExecutionInfo)
	if err != nil {
		return err
	}
	coldSHA, err := validateExecutionInfo("environment.execution_info_cold", env.ExecutionInfoOld)
	if err != nil {
		return err
	}
	if artifactSHA != coldSHA {
		return fmt.Errorf("environment.execution_info_cold manifest sha %s != execution_info sha %s", coldSHA, artifactSHA)
	}
	if env.ExecutionInfo != env.ExecutionInfoOld {
		return errors.New("environment.execution_info_cold does not match execution_info")
	}

	cold, ok := rep.Load["cold"]
	if !ok {
		return errors.New("model_load.cold is missing")
	}
	if err := validateLoad("model_load.cold", cold); err != nil {
		return err
	}
	hot, ok := rep.Load["hot"]
	if !ok {
		return errors.New("model_load.hot is missing")
	}
	if err := validateLoad("model_load.hot", hot); err != nil {
		return err
	}
	if err := validateTTFT(rep.TTFT); err != nil {
		return err
	}
	if err := validateDecode(&rep.Decode); err != nil {
		return err
	}
	if err := validateStability(&rep.Stability, env.StabilityCycles); err != nil {
		return err
	}
	if err := validateKV(rep.KV, env); err != nil {
		return err
	}
	if err := validateProfiling(rep.Profiling, env.ExecutionInfo); err != nil {
		return err
	}
	if err := validateLimits(rep.Limits); err != nil {
		return err
	}
	if err := validateInferencePeak(rep.InferencePeak, env); err != nil {
		return err
	}
	if binding != nil {
		if artifactSHA != binding.SHA256 {
			return fmt.Errorf("manifest sha256 %s does not match manifest file %s sha256 %s", artifactSHA, binding.Path, binding.SHA256)
		}
		if binding.GraphContractVersion != expectedGraphContract {
			return fmt.Errorf("manifest file graph_contract_version=%d does not match report graph contract %d", binding.GraphContractVersion, expectedGraphContract)
		}
		if rep.Limits.ModelMaxPixels != binding.MaxPixels {
			return fmt.Errorf("limits.model_max_pixels=%d does not match manifest file params.max_pixels=%d", rep.Limits.ModelMaxPixels, binding.MaxPixels)
		}
		if binding.ActivationDType != expectedActivation {
			return fmt.Errorf("manifest file fp16 activation_dtype=%q does not match report %q", binding.ActivationDType, expectedActivation)
		}
		ortVer, _ := parseSemver(env.ExecutionInfo.ORTReportedVersion)
		if compareSemver(ortVer, binding.MinORTVersion) < 0 {
			return fmt.Errorf("environment.execution_info.ORTReportedVersion=%s is older than manifest min_ort_version %v", env.ExecutionInfo.ORTReportedVersion, binding.MinORTVersion)
		}
	}
	return nil
}

func validateFile(path string, binding *manifestBinding) (*benchReport, string, error) {
	info, err := os.Stat(path)
	if err != nil {
		return nil, "", fmt.Errorf("stat report %s: %w", path, err)
	}
	if info.IsDir() {
		return nil, "", fmt.Errorf("report %s is a directory", path)
	}
	if info.Size() > maxReportBytes {
		return nil, "", fmt.Errorf("report %s is too large (%d bytes, max %d)", path, info.Size(), maxReportBytes)
	}
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, "", fmt.Errorf("read report %s: %w", path, err)
	}
	var top map[string]json.RawMessage
	if err := json.Unmarshal(raw, &top); err != nil {
		return nil, "", fmt.Errorf("parse report JSON: %w", err)
	}
	for _, key := range requiredTopLevelFields {
		v, ok := top[key]
		if !ok {
			return nil, "", fmt.Errorf("%s is missing", key)
		}
		if strings.TrimSpace(string(v)) == "null" {
			return nil, "", fmt.Errorf("%s must not be null", key)
		}
	}
	var envRaw map[string]json.RawMessage
	if err := json.Unmarshal(top["environment"], &envRaw); err != nil {
		return nil, "", fmt.Errorf("parse environment: %w", err)
	}
	for _, key := range requiredEnvFields {
		if _, ok := envRaw[key]; !ok {
			return nil, "", fmt.Errorf("environment.%s is missing", key)
		}
	}
	var rep benchReport
	if err := json.Unmarshal(raw, &rep); err != nil {
		return nil, "", fmt.Errorf("parse report: %w", err)
	}
	if err := validateReport(&rep, binding); err != nil {
		return nil, "", err
	}
	return &rep, artifactExtract(&rep), nil
}

func artifactExtract(rep *benchReport) string {
	m := artifactSHA256Pattern.FindStringSubmatch(rep.Environment.ExecutionInfo.ModelArtifactID)
	if len(m) != 2 {
		return ""
	}
	return m[1]
}

func run(args []string, stdout, stderr io.Writer) int {
	var manifestPath string
	fs := flag.NewFlagSet("benchcheck", flag.ContinueOnError)
	fs.SetOutput(stderr)
	fs.StringVar(&manifestPath, "manifest", "", "bind report provenance to manifest.json")
	fs.Usage = func() { fmt.Fprintln(stderr, benchCheckUsageString) }
	if err := fs.Parse(args); err != nil {
		return 2
	}
	if fs.NArg() == 0 {
		fmt.Fprintln(stderr, benchCheckUsageString)
		return 2
	}
	var binding *manifestBinding
	if manifestPath != "" {
		b, err := loadManifestBinding(manifestPath)
		if err != nil {
			fmt.Fprintf(stderr, "benchcheck: %v\n", err)
			return 2
		}
		binding = b
	}
	passed, failed := 0, 0
	for _, path := range fs.Args() {
		rep, sha, err := validateFile(path, binding)
		if err != nil {
			fmt.Fprintf(stderr, "FAIL %s: %v\n", path, err)
			failed++
			continue
		}
		fmt.Fprintf(stdout, "OK   %s schema=%s cycles=%d manifest_sha256=%s\n", path, rep.Schema, rep.Stability.Cycles, sha)
		passed++
	}
	fmt.Fprintf(stdout, "benchcheck: validated %d report(s): passed=%d failed=%d min_cycles=%d\n", passed+failed, passed, failed, minStabilityCycles)
	if failed > 0 {
		return 1
	}
	return 0
}

func main() {
	if code := run(os.Args[1:], os.Stdout, os.Stderr); code != 0 {
		os.Exit(code)
	}
}
