// Command vlmconcurrencycheck is the pure-Go offline gate for the Phase 56
// WeVisOne-VL-2B concurrency/throughput/resource diagnostic report. It
// verifies frozen report bytes, decodes the report strictly, recomputes
// structural and consistency invariants without ONNX Runtime, CUDA, Python,
// or a GPU, and validates the source-manifest binding.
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
	schema       = "m56-vlm-concurrency-throughput-resource-v1"
	reportType   = "vlm_m56_vlm_concurrency_throughput_resource"
	runnerPrefix = "vlmconcurrency:"

	reportSHA256 = "36b2d64bd528adfd7dc60b773aaea667898f8fee9f77c32a0325935ad4581b96"
	reportBytes  = 58605

	sourceManifestSchema   = "phase56-vlm-concurrency-throughput-resource-source-manifest-v1"
	sourceManifestRoots    = "vision/vlm,tools/vlm_m56"
	sourceManifestSuffixes = ".go,.py"
	sourceManifestAgg      = "5bae49c4dd8b3fb3583b857b379af4e135f3ae33f5fd865431a519efbb01a923"
	sourceManifestFiles    = 76
	sourceManifestLines    = 25158

	manifestPathRelative = "models/vlm/wevisone-vl-2b-onnx/manifest.json"
	manifestSHA256       = "671924b98d4f6452078e2c08802f9340ac5efd7e1a947e78ce5b8ddd1bb75188"
	manifestBytes        = 19618
	modelDir             = "models/vlm/wevisone-vl-2b-onnx"
	modelRevision        = "tencent/WeVisOne-VL-2B@fcf8c8ca7fa481b514005ef591c8b72bed39618a"
	modelArtifactID      = "wevisone-vl@" + modelRevision + "#manifest-sha256:" + manifestSHA256
	runtimeVariant       = "fp16"
	publishedActive      = "fp32"
	graphContract        = "3"
	ortVersion           = "1.32.0"

	detectFixturePath   = "tools/vlm_m1/fixtures/images/multi_5obj_480x480.png"
	detectFixtureSHA    = "4178b1726772e1d9821888cefa7e07afe96e8bbe214937917456a9b3c48233b6"
	detectFixtureBytes  = 3409
	detectFixtureWidth  = 480
	detectFixtureHeight = 480
	ocrFixturePath      = "tools/vlm_m1/fixtures/images/ocr_chinese_512x256.png"
	ocrFixtureSHA       = "d1a3462a8bcd3b88a34bc4bd2cdbc574dbeaa15d40c62d57de3b1101f9a86f75"
	ocrFixtureBytes     = 6976
	ocrFixtureWidth     = 512
	ocrFixtureHeight    = 256

	detectTokenSHA = "33687cd59da8e73ae9852c3280242228f09d1ba57f6153542cf536438e0b845b"
	ocrTokenSHA    = "9093c75ac5fa76cf531df74cc4f175682e2ab5cbc597ba219b49f87dbd54edae"
	detectTokens   = 31
	ocrTokens      = 12
	detectItems    = 5
	ocrItems       = 1

	baselineDetectRepeats = 3
	baselineOCRRepeats    = 2
	sameEngineRequests    = 4
	mixedTaskRequests     = 4
	longTailRuns          = 10
	maxNewTokens          = 32
	serializationMin      = 0.5
	serializationMax      = 3.0
	tailP95Max            = 3.0
	multiWallMax          = 4.0
	gpuSampleIntervalMS   = 100
	gpuTotalMiBExpected   = 12282

	adoptionStatus = "diagnostic_evidence_only_not_adopted"
)

var (
	budgetValues    = []int{1, 8, 32, 64}
	expectedGateIDs = []string{
		"host_and_gpu_probe",
		"model_manifest_fixture_binding",
		"engine1_strict_gpu_fp16_v3",
		"engine2_strict_gpu_fp16_v3",
		"detect_baseline_reproducible",
		"ocr_baseline_reproducible",
		"token_budget_prefix_consistent",
		"same_engine_concurrency_outputs_exact",
		"same_engine_serialization_observed",
		"mixed_task_concurrency_outputs_exact",
		"long_tail_outputs_exact",
		"long_tail_p95_over_p50_bounded",
		"multi_engine_baseline_matches_engine1",
		"multi_engine_concurrency_outputs_exact",
		"multi_engine_wall_ratio_bounded",
		"gpu_memory_growth_structured",
		"engine_destroy_clean",
		"production_code_unchanged",
	}
	expectedGateDetails = map[string]string{
		"host_and_gpu_probe":                     "os_arch=windows/amd64 gpu_probed=true",
		"model_manifest_fixture_binding":         "manifest=" + manifestSHA256 + " fixtures=2",
		"engine1_strict_gpu_fp16_v3":             "provider=cuda strict_ep=true variant=fp16 contract=3",
		"engine2_strict_gpu_fp16_v3":             "provider=cuda strict_ep=true variant=fp16 contract=3",
		"detect_baseline_reproducible":           "repeats=3 generated_tokens_equal=true exact=true",
		"ocr_baseline_reproducible":              "repeats=2 generated_tokens_equal=true exact=true",
		"token_budget_prefix_consistent":         "budgets=1,8,32,64 prefix_exact=true",
		"same_engine_concurrency_outputs_exact":  "requests=4 errors=0 tokens_exact=true",
		"same_engine_serialization_observed":     "ratio_range=0.5..3.0 within=true",
		"mixed_task_concurrency_outputs_exact":   "requests=4 errors=0 tokens_exact=true",
		"long_tail_outputs_exact":                "runs=10 errors=0 tokens_exact=true",
		"long_tail_p95_over_p50_bounded":         "runs=10 max_ratio=3.0 within=true",
		"multi_engine_baseline_matches_engine1":  "engines=2 tokens_exact=true",
		"multi_engine_concurrency_outputs_exact": "engines=2 errors=0 tokens_exact=true",
		"multi_engine_wall_ratio_bounded":        "max_ratio=4.0 within=true",
		"gpu_memory_growth_structured":           "observed=true load_growth=true multi_ge_single=true destroy_drop=true within_total=true",
		"engine_destroy_clean":                   "engines=2 errors=0",
		"production_code_unchanged":              "production_code_changed=false",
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
}

type executionRecord struct {
	Policy               string `json:"policy"`
	Provider             string `json:"provider"`
	ORTVersion           string `json:"ort_version"`
	CUDAInitialized      bool   `json:"cuda_initialized"`
	StrictEP             bool   `json:"strict_ep"`
	VisionProvider       string `json:"vision_provider"`
	EmbedProvider        string `json:"embed_provider"`
	DecoderProvider      string `json:"decoder_provider"`
	MaskProvider         string `json:"mask_provider"`
	Variant              string `json:"variant"`
	ActivationDType      string `json:"activation_dtype"`
	GraphContractVersion string `json:"graph_contract_version"`
	ModelArtifactID      string `json:"model_artifact_id"`
}

type engineLoadRecord struct {
	ID        string          `json:"id"`
	LoadMS    float64         `json:"load_ms"`
	Execution executionRecord `json:"execution"`
}

type fixtureRecord struct {
	ID     string `json:"id"`
	Path   string `json:"path"`
	SHA256 string `json:"sha256"`
	Bytes  int    `json:"bytes"`
	Width  int    `json:"width"`
	Height int    `json:"height"`
}

type runRecord struct {
	ID                        string  `json:"id"`
	Task                      string  `json:"task"`
	Query                     string  `json:"query"`
	MaxNewTokens              int     `json:"max_new_tokens"`
	LatencyMS                 float64 `json:"latency_ms"`
	PrefillMS                 float64 `json:"prefill_ms"`
	DecodeMS                  float64 `json:"decode_ms"`
	DecodeMSPerGeneratedToken float64 `json:"decode_ms_per_generated_token"`
	PromptTokens              int     `json:"prompt_tokens"`
	ImageTokens               int     `json:"image_tokens"`
	GeneratedTokens           int     `json:"generated_tokens"`
	PrefillChunks             int     `json:"prefill_chunks"`
	FinishReason              string  `json:"finish_reason"`
	ItemCount                 int     `json:"item_count"`
	TokenCount                int     `json:"token_count"`
	TokenIDs                  []int   `json:"token_ids"`
	TokenIDsSHA256            string  `json:"token_ids_sha256"`
	Text                      string  `json:"text"`
	TextSHA256                string  `json:"text_sha256"`
	Error                     string  `json:"error"`
}

type baselineRecord struct {
	Task           string      `json:"task"`
	Query          string      `json:"query"`
	MaxNewTokens   int         `json:"max_new_tokens"`
	Runs           []runRecord `json:"runs"`
	Exact          bool        `json:"exact"`
	TokenIDsSHA256 string      `json:"token_ids_sha256"`
	TextSHA256     string      `json:"text_sha256"`
}

type baselineBundle struct {
	Detect baselineRecord `json:"detect"`
	OCR    baselineRecord `json:"ocr"`
}

type budgetRunRecord struct {
	MaxNewTokens int       `json:"max_new_tokens"`
	Run          runRecord `json:"run"`
}

type budgetSweepRecord struct {
	Budgets          []budgetRunRecord `json:"budgets"`
	PrefixConsistent bool              `json:"prefix_consistent"`
}

type concurrencyResult struct {
	ID              string  `json:"id"`
	Task            string  `json:"task"`
	LatencyMS       float64 `json:"latency_ms"`
	GeneratedTokens int     `json:"generated_tokens"`
	TokenCount      int     `json:"token_count"`
	TokenIDs        []int   `json:"token_ids"`
	TokenIDsSHA256  string  `json:"token_ids_sha256"`
	Text            string  `json:"text"`
	TextSHA256      string  `json:"text_sha256"`
	ItemCount       int     `json:"item_count"`
	FinishReason    string  `json:"finish_reason"`
	Error           string  `json:"error"`
}

type sameEngineConcurrencyRecord struct {
	Requests               int                 `json:"requests"`
	BaselineTokenIDsSHA256 string              `json:"baseline_token_ids_sha256"`
	ReferenceSumMS         float64             `json:"reference_sum_ms"`
	WallMS                 float64             `json:"wall_ms"`
	SerializationRatio     float64             `json:"serialization_ratio"`
	OutputsExact           bool                `json:"outputs_exact"`
	Errors                 int                 `json:"errors"`
	Results                []concurrencyResult `json:"results"`
}

type mixedTaskConcurrencyRecord struct {
	Requests             int                 `json:"requests"`
	DetectBaselineSHA256 string              `json:"detect_baseline_token_ids_sha256"`
	OCRBaselineSHA256    string              `json:"ocr_baseline_token_ids_sha256"`
	ReferenceSumMS       float64             `json:"reference_sum_ms"`
	WallMS               float64             `json:"wall_ms"`
	OutputsExact         bool                `json:"outputs_exact"`
	Errors               int                 `json:"errors"`
	Results              []concurrencyResult `json:"results"`
}

type timingSummary struct {
	Count     int       `json:"count"`
	MinMS     float64   `json:"min_ms"`
	P50MS     float64   `json:"p50_ms"`
	P95MS     float64   `json:"p95_ms"`
	MaxMS     float64   `json:"max_ms"`
	MeanMS    float64   `json:"mean_ms"`
	SamplesMS []float64 `json:"samples_ms"`
}

type longTailRecord struct {
	Runs         []runRecord   `json:"runs"`
	Summary      timingSummary `json:"summary"`
	P95OverP50   float64       `json:"p95_over_p50"`
	OutputsExact bool          `json:"outputs_exact"`
	Errors       int           `json:"errors"`
}

type multiEngineRecord struct {
	Engine2Baseline        runRecord           `json:"engine2_baseline"`
	Engine2BaselineMatches bool                `json:"engine2_baseline_matches"`
	Engines                int                 `json:"engines"`
	ReferenceSerialPairMS  float64             `json:"reference_serial_pair_ms"`
	WallMS                 float64             `json:"wall_ms"`
	WallRatio              float64             `json:"wall_ratio"`
	WithinWallRatioBound   bool                `json:"within_wall_ratio_bound"`
	OutputsExact           bool                `json:"outputs_exact"`
	Errors                 int                 `json:"errors"`
	Results                []concurrencyResult `json:"results"`
}

type gpuMemoryRecord struct {
	Observed                       bool   `json:"observed"`
	Query                          string `json:"query"`
	SampleIntervalMS               int    `json:"sample_interval_ms"`
	TotalMiB                       int    `json:"total_mib"`
	BeforeLoadMiB                  int    `json:"before_load_mib"`
	AfterEngine1LoadMiB            int    `json:"after_engine1_load_mib"`
	SingleEngineConcurrencyPeakMiB int    `json:"single_engine_concurrency_peak_mib"`
	AfterEngine2LoadMiB            int    `json:"after_engine2_load_mib"`
	MultiEngineConcurrencyPeakMiB  int    `json:"multi_engine_concurrency_peak_mib"`
	AfterEngine2DestroyMiB         int    `json:"after_engine2_destroy_mib"`
	AfterEngine1DestroyMiB         int    `json:"after_engine1_destroy_mib"`
	Error                          string `json:"error"`
}

type destroyRecord struct {
	Engine2Destroyed bool   `json:"engine2_destroyed"`
	Engine1Destroyed bool   `json:"engine1_destroyed"`
	Errors           int    `json:"errors"`
	Engine2Error     string `json:"engine2_error"`
	Engine1Error     string `json:"engine1_error"`
}

type gateCheck struct {
	ID     string `json:"id"`
	Passed bool   `json:"passed"`
	Detail string `json:"detail"`
}

type analysisRecord struct {
	SameEngineSerializationObserved bool     `json:"same_engine_serialization_observed"`
	SameEngineSerializationRatio    float64  `json:"same_engine_serialization_ratio"`
	SameEngineOutputsExact          bool     `json:"same_engine_outputs_exact"`
	MultiEngineConcurrentSupported  bool     `json:"multi_engine_concurrent_supported"`
	MultiEngineWallRatio            float64  `json:"multi_engine_wall_ratio"`
	MultiEngineOutputsExact         bool     `json:"multi_engine_outputs_exact"`
	LongTailRunsExact               bool     `json:"long_tail_runs_exact"`
	LongTailP95OverP50              float64  `json:"long_tail_p95_over_p50"`
	GPUMemoryObserved               bool     `json:"gpu_memory_observed"`
	ProductionCodeChanged           bool     `json:"production_code_changed"`
	Conclusion                      string   `json:"conclusion"`
	Limitations                     []string `json:"limitations"`
}

type decisionRecord struct {
	ProductionChangesRequired bool   `json:"production_changes_required"`
	ProductionCodeChanged     bool   `json:"production_code_changed"`
	AdoptionStatus            string `json:"adoption_status"`
	Rationale                 string `json:"rationale"`
}

type modelRecord struct {
	ModelDir               string             `json:"model_dir"`
	ManifestPath           string             `json:"manifest_path"`
	ManifestSHA256         string             `json:"manifest_sha256"`
	ManifestBytes          int                `json:"manifest_bytes"`
	Variant                string             `json:"variant"`
	PublishedActiveVariant string             `json:"published_active_variant"`
	RuntimeVariant         string             `json:"runtime_variant"`
	GraphContractVersion   string             `json:"graph_contract_version"`
	ModelRevision          string             `json:"model_revision"`
	ModelArtifactID        string             `json:"model_artifact_id"`
	Execution              executionRecord    `json:"execution"`
	EngineLoads            []engineLoadRecord `json:"engine_loads"`
}

type workloadRecord struct {
	DetectionTask        string  `json:"detection_task"`
	DetectionQuery       string  `json:"detection_query"`
	OCRTask              string  `json:"ocr_task"`
	Temperature          int     `json:"temperature"`
	MaxNewTokens         int     `json:"max_new_tokens"`
	BaselineDetectRuns   int     `json:"baseline_detect_repeats"`
	BaselineOCRRuns      int     `json:"baseline_ocr_repeats"`
	SameEngineRequests   int     `json:"same_engine_requests"`
	MixedTaskRequests    int     `json:"mixed_task_requests"`
	LongTailRuns         int     `json:"long_tail_runs"`
	BudgetValues         []int   `json:"budget_values"`
	SerializationBand    string  `json:"serialization_band"`
	TailP95P50Bound      float64 `json:"tail_p95_p50_bound"`
	MultiEngineWallBound float64 `json:"multi_engine_wall_ratio_bound"`
}

type report struct {
	SchemaVersion         string                      `json:"schema_version"`
	ReportType            string                      `json:"report_type"`
	GeneratedAt           string                      `json:"generated_at"`
	RunnerPrefix          string                      `json:"runner_prefix"`
	ProductionCodeChanged bool                        `json:"production_code_changed"`
	AdoptionStatus        string                      `json:"adoption_status"`
	Host                  hostRecord                  `json:"host"`
	Model                 modelRecord                 `json:"model"`
	Fixtures              []fixtureRecord             `json:"fixtures"`
	Workload              workloadRecord              `json:"workload"`
	Baselines             baselineBundle              `json:"baselines"`
	Budgets               budgetSweepRecord           `json:"budgets"`
	SameEngineConcurrency sameEngineConcurrencyRecord `json:"same_engine_concurrency"`
	MixedTaskConcurrency  mixedTaskConcurrencyRecord  `json:"mixed_task_concurrency"`
	LongTail              longTailRecord              `json:"long_tail"`
	MultiEngine           multiEngineRecord           `json:"multi_engine"`
	GPUMemory             gpuMemoryRecord             `json:"gpu_memory"`
	EngineDestroy         destroyRecord               `json:"engine_destroy"`
	Analysis              analysisRecord              `json:"analysis"`
	Decision              decisionRecord              `json:"decision"`
	Gates                 []gateCheck                 `json:"gate_checks"`
	GateTotal             int                         `json:"gate_total"`
	GatePassed            int                         `json:"gate_passed"`
	GateFailed            int                         `json:"gate_failed"`
	GateAllPassed         bool                        `json:"gate_all_passed"`
}

func main() {
	os.Exit(run(os.Args[1:], os.Stdout, os.Stderr))
}

func run(args []string, stdout, stderr io.Writer) int {
	fs := flag.NewFlagSet("vlmconcurrencycheck", flag.ContinueOnError)
	fs.SetOutput(stderr)
	reportPath := fs.String("report", "", "path to frozen Phase 56 report JSON")
	expectedSHA := fs.String("expected-sha256", reportSHA256, "expected frozen report SHA-256")
	sourcePath := fs.String("source-manifest", "", "path to source manifest")
	repoRoot := fs.String("repo-root", "", "repository root for source manifest verification")
	manifestPath := fs.String("manifest", "", "optional published 2B model manifest for provenance binding")
	if err := fs.Parse(args); err != nil {
		return 1
	}
	fail := func(err error) int {
		fmt.Fprintf(stderr, "vlmconcurrencycheck: %v\n", err)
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
	fmt.Fprintf(stdout, "vlmconcurrencycheck: OK report=%s sha256=%s source_manifest=%s\n", *reportPath, reportSHA256, *sourcePath)
	return 0
}

func validatePublishedManifest(path string) error {
	raw, err := os.ReadFile(path)
	if err != nil {
		return fmt.Errorf("read manifest: %w", err)
	}
	if len(raw) != manifestBytes {
		return fmt.Errorf("manifest bytes=%d want %d", len(raw), manifestBytes)
	}
	sum := sha256.Sum256(raw)
	if hex.EncodeToString(sum[:]) != manifestSHA256 {
		return fmt.Errorf("manifest sha256=%s want %s", hex.EncodeToString(sum[:]), manifestSHA256)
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

func near(a, b, tol float64) bool {
	return math.Abs(a-b) <= tol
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

func nearFloats(a, b []float64, tol float64) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if !near(a[i], b[i], tol) {
			return false
		}
	}
	return true
}

func containsAll(s string, needles ...string) error {
	for _, n := range needles {
		if !strings.Contains(s, n) {
			return fmt.Errorf("missing %q", n)
		}
	}
	return nil
}

func tokenIDsHash(ids []int) string {
	h := sha256.New()
	for _, id := range ids {
		_, _ = fmt.Fprintf(h, "%d,", id)
	}
	return hex.EncodeToString(h.Sum(nil))
}

func sha256Hex(raw []byte) string {
	sum := sha256.Sum256(raw)
	return hex.EncodeToString(sum[:])
}

func percentileNearestRank(sorted []float64, p float64) float64 {
	idx := int(math.Ceil(p*float64(len(sorted)))) - 1
	if idx < 0 {
		idx = 0
	}
	if idx >= len(sorted) {
		idx = len(sorted) - 1
	}
	return sorted[idx]
}

func validateExecution(e executionRecord) error {
	if e.Policy != "require_gpu" {
		return fmt.Errorf("policy=%q want require_gpu", e.Policy)
	}
	if e.Provider != "cuda" || !e.CUDAInitialized || !e.StrictEP {
		return fmt.Errorf("execution provider/cuda/strict_ep mismatch: %+v", e)
	}
	if e.VisionProvider != "cuda" || e.EmbedProvider != "cpu" || e.DecoderProvider != "cuda" || e.MaskProvider != "cpu" {
		return fmt.Errorf("provider placement mismatch: %+v", e)
	}
	if e.ORTVersion != ortVersion {
		return fmt.Errorf("ort_version=%q want %q", e.ORTVersion, ortVersion)
	}
	if e.Variant != runtimeVariant || e.ActivationDType != "float16" {
		return fmt.Errorf("variant/activation mismatch: variant=%q dtype=%q", e.Variant, e.ActivationDType)
	}
	if e.GraphContractVersion != graphContract {
		return fmt.Errorf("graph_contract_version=%q want %q", e.GraphContractVersion, graphContract)
	}
	if e.ModelArtifactID != modelArtifactID {
		return fmt.Errorf("model_artifact_id=%q want %q", e.ModelArtifactID, modelArtifactID)
	}
	return nil
}

func validateRun(r runRecord, wantID, wantTask, wantQuery string, wantMaxNew int, wantTokens, wantItems int, wantTokenSHA string) error {
	if r.ID != wantID {
		return fmt.Errorf("run id=%q want %q", r.ID, wantID)
	}
	if r.Task != wantTask || r.Query != wantQuery {
		return fmt.Errorf("%s task/query=%q/%q want %q/%q", wantID, r.Task, r.Query, wantTask, wantQuery)
	}
	if r.MaxNewTokens != wantMaxNew {
		return fmt.Errorf("%s max_new_tokens=%d want %d", wantID, r.MaxNewTokens, wantMaxNew)
	}
	if r.Error != "" {
		return fmt.Errorf("%s error=%q", wantID, r.Error)
	}
	if !finitePositive(r.LatencyMS) || !finiteNonNeg(r.PrefillMS) || !finiteNonNeg(r.DecodeMS) || !finiteNonNeg(r.DecodeMSPerGeneratedToken) {
		return fmt.Errorf("%s timing non-finite/negative", wantID)
	}
	if r.PrefillMS+r.DecodeMS > r.LatencyMS+1.0 {
		return fmt.Errorf("%s prefill+decode exceeds latency", wantID)
	}
	if r.PromptTokens <= 0 || r.ImageTokens <= 0 || r.PrefillChunks <= 0 || r.GeneratedTokens <= 0 {
		return fmt.Errorf("%s usage non-positive", wantID)
	}
	if wantTask == "detection" && (r.PromptTokens != 260 || r.ImageTokens != 225) {
		return fmt.Errorf("%s detection prompt/image tokens=%d/%d want 260/225", wantID, r.PromptTokens, r.ImageTokens)
	}
	if wantTask == "ocr" && (r.PromptTokens != 157 || r.ImageTokens != 128) {
		return fmt.Errorf("%s ocr prompt/image tokens=%d/%d want 157/128", wantID, r.PromptTokens, r.ImageTokens)
	}
	if wantTokens >= 0 && r.GeneratedTokens != wantTokens {
		return fmt.Errorf("%s generated_tokens=%d want %d", wantID, r.GeneratedTokens, wantTokens)
	}
	if r.TokenCount != r.GeneratedTokens || len(r.TokenIDs) != r.TokenCount {
		return fmt.Errorf("%s token count mismatch count=%d generated=%d ids=%d", wantID, r.TokenCount, r.GeneratedTokens, len(r.TokenIDs))
	}
	if r.TokenIDsSHA256 != tokenIDsHash(r.TokenIDs) {
		return fmt.Errorf("%s token_ids_sha256 mismatch", wantID)
	}
	if r.TextSHA256 != sha256Hex([]byte(r.Text)) {
		return fmt.Errorf("%s text_sha256 mismatch", wantID)
	}
	if wantTokenSHA != "" && r.TokenIDsSHA256 != wantTokenSHA {
		return fmt.Errorf("%s token_ids_sha256=%s want %s", wantID, r.TokenIDsSHA256, wantTokenSHA)
	}
	if wantItems >= 0 && r.ItemCount != wantItems {
		return fmt.Errorf("%s item_count=%d want %d", wantID, r.ItemCount, wantItems)
	}
	if wantTokens >= 0 && r.FinishReason != "stop" {
		return fmt.Errorf("%s finish_reason=%q want stop", wantID, r.FinishReason)
	}
	if r.FinishReason == "" {
		return fmt.Errorf("%s finish_reason empty", wantID)
	}
	if r.MaxNewTokens > 0 && r.GeneratedTokens > r.MaxNewTokens {
		return fmt.Errorf("%s generated_tokens > max_new_tokens", wantID)
	}
	return nil
}

func validateConcurrencyResult(c concurrencyResult, wantID, wantTask string, wantTokens, wantItems int, wantSHA, wantTextSHA string, wantIDs []int) error {
	if c.ID != wantID {
		return fmt.Errorf("concurrency result id=%q want %q", c.ID, wantID)
	}
	if c.Task != wantTask {
		return fmt.Errorf("%s task=%q want %q", wantID, c.Task, wantTask)
	}
	if c.Error != "" {
		return fmt.Errorf("%s error=%q", wantID, c.Error)
	}
	if !finitePositive(c.LatencyMS) {
		return fmt.Errorf("%s latency invalid", wantID)
	}
	if c.GeneratedTokens != wantTokens || c.TokenCount != wantTokens || len(c.TokenIDs) != wantTokens {
		return fmt.Errorf("%s token counts mismatch", wantID)
	}
	if c.TokenIDsSHA256 != wantSHA || c.TokenIDsSHA256 != tokenIDsHash(c.TokenIDs) {
		return fmt.Errorf("%s token_ids_sha256 mismatch", wantID)
	}
	if wantIDs != nil && !sameInts(c.TokenIDs, wantIDs) {
		return fmt.Errorf("%s token_ids differ from baseline", wantID)
	}
	if c.TextSHA256 != wantTextSHA || c.TextSHA256 != sha256Hex([]byte(c.Text)) {
		return fmt.Errorf("%s text_sha256 mismatch", wantID)
	}
	if c.ItemCount != wantItems {
		return fmt.Errorf("%s item_count=%d want %d", wantID, c.ItemCount, wantItems)
	}
	if c.FinishReason != "stop" {
		return fmt.Errorf("%s finish_reason=%q want stop", wantID, c.FinishReason)
	}
	return nil
}

func validateBaseline(b baselineRecord, wantTask, wantQuery string, wantRepeats, wantTokens, wantItems int, wantSHA, prefixID string) error {
	if b.Task != wantTask || b.Query != wantQuery || b.MaxNewTokens != maxNewTokens {
		return fmt.Errorf("%s baseline header mismatch", prefixID)
	}
	if b.Runs == nil || len(b.Runs) != wantRepeats {
		return fmt.Errorf("%s baseline runs=%d want %d", prefixID, len(b.Runs), wantRepeats)
	}
	if !b.Exact {
		return fmt.Errorf("%s baseline exact=false", prefixID)
	}
	if b.TokenIDsSHA256 != wantSHA || b.TextSHA256 == "" {
		return fmt.Errorf("%s baseline sha mismatch", prefixID)
	}
	first := b.Runs[0]
	for i := range b.Runs {
		if err := validateRun(b.Runs[i], fmt.Sprintf("%s_repeat_%d", prefixID, i), wantTask, wantQuery, maxNewTokens, wantTokens, wantItems, wantSHA); err != nil {
			return err
		}
		if !sameInts(b.Runs[i].TokenIDs, first.TokenIDs) || b.Runs[i].TokenIDsSHA256 != first.TokenIDsSHA256 ||
			b.Runs[i].TextSHA256 != first.TextSHA256 || b.Runs[i].Text != first.Text || b.Runs[i].ItemCount != first.ItemCount {
			return fmt.Errorf("%s repeat %d differs from baseline", prefixID, i)
		}
	}
	if first.TokenIDsSHA256 != b.TokenIDsSHA256 || first.TextSHA256 != b.TextSHA256 {
		return fmt.Errorf("%s baseline fields differ from first run", prefixID)
	}
	return nil
}

func validateReport(r *report) error {
	if r == nil {
		return errors.New("nil report")
	}
	if r.SchemaVersion != schema {
		return fmt.Errorf("schema_version=%q want %q", r.SchemaVersion, schema)
	}
	if r.ReportType != reportType {
		return fmt.Errorf("report_type=%q want %q", r.ReportType, reportType)
	}
	if r.RunnerPrefix != runnerPrefix {
		return fmt.Errorf("runner_prefix=%q want %q", r.RunnerPrefix, runnerPrefix)
	}
	if _, err := time.Parse(time.RFC3339, r.GeneratedAt); err != nil {
		return fmt.Errorf("generated_at invalid: %w", err)
	}
	if r.ProductionCodeChanged {
		return errors.New("production_code_changed must be false")
	}
	if r.AdoptionStatus != adoptionStatus {
		return fmt.Errorf("adoption_status=%q want %q", r.AdoptionStatus, adoptionStatus)
	}

	h := r.Host
	if h.OS != "windows" || h.Arch != "amd64" || h.NumCPU <= 0 || !strings.HasPrefix(h.GoVersion, "go1.") {
		return fmt.Errorf("host os/arch/cpu/go mismatch: %+v", h)
	}
	if h.GPUName != "NVIDIA GeForce RTX 4070 Ti" || h.GPUDriver != "621.47" || h.GPUTotalMiB != gpuTotalMiBExpected {
		return fmt.Errorf("host gpu mismatch: %+v", h)
	}
	if h.NvidiaSMIPath != "nvidia-smi" {
		return fmt.Errorf("nvidia_smi_path=%q want nvidia-smi", h.NvidiaSMIPath)
	}

	m := r.Model
	if m.ModelDir != modelDir || m.ManifestPath != manifestPathRelative {
		return fmt.Errorf("model paths mismatch: %+v", m)
	}
	if m.ManifestSHA256 != manifestSHA256 || m.ManifestBytes != manifestBytes {
		return fmt.Errorf("model manifest binding mismatch: sha=%s bytes=%d", m.ManifestSHA256, m.ManifestBytes)
	}
	if m.Variant != runtimeVariant || m.RuntimeVariant != runtimeVariant || m.PublishedActiveVariant != publishedActive || m.GraphContractVersion != graphContract {
		return fmt.Errorf("model variant/contract mismatch: %+v", m)
	}
	if m.ModelRevision != modelRevision || m.ModelArtifactID != modelArtifactID {
		return fmt.Errorf("model revision/artifact mismatch: %+v", m)
	}
	if err := validateExecution(m.Execution); err != nil {
		return fmt.Errorf("model execution: %w", err)
	}
	if len(m.EngineLoads) != 2 {
		return fmt.Errorf("engine_loads=%d want 2", len(m.EngineLoads))
	}
	for i, wantID := range []string{"engine1", "engine2"} {
		el := m.EngineLoads[i]
		if el.ID != wantID || !finitePositive(el.LoadMS) {
			return fmt.Errorf("engine_loads[%d] invalid: %+v", i, el)
		}
		if err := validateExecution(el.Execution); err != nil {
			return fmt.Errorf("engine_loads[%d] execution: %w", i, err)
		}
		if el.Execution != m.Execution {
			return fmt.Errorf("engine_loads[%d] execution differs from model execution", i)
		}
	}

	if len(r.Fixtures) != 2 {
		return fmt.Errorf("fixtures=%d want 2", len(r.Fixtures))
	}
	wantFixtures := []fixtureRecord{
		{ID: "detect_multi_5obj", Path: detectFixturePath, SHA256: detectFixtureSHA, Bytes: detectFixtureBytes, Width: detectFixtureWidth, Height: detectFixtureHeight},
		{ID: "ocr_chinese_512x256", Path: ocrFixturePath, SHA256: ocrFixtureSHA, Bytes: ocrFixtureBytes, Width: ocrFixtureWidth, Height: ocrFixtureHeight},
	}
	for i := range wantFixtures {
		if r.Fixtures[i] != wantFixtures[i] {
			return fmt.Errorf("fixtures[%d]=%+v want %+v", i, r.Fixtures[i], wantFixtures[i])
		}
	}

	w := r.Workload
	if w.DetectionTask != "detection" || w.DetectionQuery != "all objects" || w.OCRTask != "ocr" || w.Temperature != 0 || w.MaxNewTokens != maxNewTokens {
		return fmt.Errorf("workload header mismatch: %+v", w)
	}
	if w.BaselineDetectRuns != baselineDetectRepeats || w.BaselineOCRRuns != baselineOCRRepeats ||
		w.SameEngineRequests != sameEngineRequests || w.MixedTaskRequests != mixedTaskRequests || w.LongTailRuns != longTailRuns {
		return fmt.Errorf("workload counts mismatch: %+v", w)
	}
	if !sameInts(w.BudgetValues, budgetValues) || w.SerializationBand != "0.5..3.0" || w.TailP95P50Bound != tailP95Max || w.MultiEngineWallBound != multiWallMax {
		return fmt.Errorf("workload bounds/budgets mismatch: %+v", w)
	}

	detectBaseline := r.Baselines.Detect
	if err := validateBaseline(detectBaseline, "detection", "all objects", baselineDetectRepeats, detectTokens, detectItems, detectTokenSHA, "detect"); err != nil {
		return err
	}
	ocrBaseline := r.Baselines.OCR
	if err := validateBaseline(ocrBaseline, "ocr", "", baselineOCRRepeats, ocrTokens, ocrItems, ocrTokenSHA, "ocr"); err != nil {
		return err
	}

	if len(r.Budgets.Budgets) != len(budgetValues) || !r.Budgets.PrefixConsistent {
		return fmt.Errorf("budgets structure mismatch")
	}
	budgetRuns := r.Budgets.Budgets
	for i, wantBudget := range budgetValues {
		br := budgetRuns[i]
		if br.MaxNewTokens != wantBudget {
			return fmt.Errorf("budgets[%d] max_new_tokens=%d want %d", i, br.MaxNewTokens, wantBudget)
		}
		if err := validateRun(br.Run, fmt.Sprintf("budget_%d", wantBudget), "detection", "all objects", wantBudget, -1, -1, ""); err != nil {
			return err
		}
		if br.Run.GeneratedTokens > wantBudget {
			return fmt.Errorf("budget_%d generated_tokens exceeds budget", wantBudget)
		}
		wantItemsForBudget := 0
		wantFinishForBudget := "max_new_tokens"
		if wantBudget >= detectTokens {
			wantItemsForBudget = detectItems
			wantFinishForBudget = "stop"
		} else if br.Run.GeneratedTokens != wantBudget {
			return fmt.Errorf("budget_%d generated_tokens=%d want exactly %d", wantBudget, br.Run.GeneratedTokens, wantBudget)
		}
		if br.Run.ItemCount != wantItemsForBudget || br.Run.FinishReason != wantFinishForBudget {
			return fmt.Errorf("budget_%d item_count/finish_reason=%d/%q want %d/%q", wantBudget, br.Run.ItemCount, br.Run.FinishReason, wantItemsForBudget, wantFinishForBudget)
		}
		if i > 0 {
			prev := budgetRuns[i-1]
			if !sameInts(br.Run.TokenIDs[:min(len(br.Run.TokenIDs), len(prev.Run.TokenIDs))], prev.Run.TokenIDs[:min(len(br.Run.TokenIDs), len(prev.Run.TokenIDs))]) {
				return fmt.Errorf("budget_%d token prefix differs", wantBudget)
			}
		}
	}
	if budgetRuns[len(budgetRuns)-1].Run.TokenIDsSHA256 != detectTokenSHA || budgetRuns[len(budgetRuns)-2].Run.TokenIDsSHA256 != detectTokenSHA {
		return errors.New("budget 32/64 runs do not match detect baseline")
	}

	same := r.SameEngineConcurrency
	if same.Requests != sameEngineRequests || same.BaselineTokenIDsSHA256 != detectTokenSHA || !same.OutputsExact || same.Errors != 0 {
		return fmt.Errorf("same_engine_concurrency summary mismatch: %+v", same)
	}
	if !finitePositive(same.WallMS) || !finitePositive(same.ReferenceSumMS) || !finitePositive(same.SerializationRatio) {
		return errors.New("same_engine_concurrency timing non-positive")
	}
	if !near(same.ReferenceSumMS, float64(sameEngineRequests)*detectBaseline.Runs[0].LatencyMS, 1e-3) {
		return fmt.Errorf("same_engine reference_sum_ms=%v want %v", same.ReferenceSumMS, float64(sameEngineRequests)*detectBaseline.Runs[0].LatencyMS)
	}
	if !near(same.SerializationRatio, same.WallMS/same.ReferenceSumMS, 1e-9) {
		return fmt.Errorf("same_engine serialization_ratio=%v want %v", same.SerializationRatio, same.WallMS/same.ReferenceSumMS)
	}
	if same.SerializationRatio < serializationMin || same.SerializationRatio > serializationMax {
		return fmt.Errorf("same_engine serialization_ratio=%v out of bounds", same.SerializationRatio)
	}
	if len(same.Results) != sameEngineRequests {
		return fmt.Errorf("same_engine results=%d want %d", len(same.Results), sameEngineRequests)
	}
	maxSameLatency := 0.0
	for i := range same.Results {
		if err := validateConcurrencyResult(same.Results[i], fmt.Sprintf("same_engine_%d", i), "detection", detectTokens, detectItems,
			detectTokenSHA, detectBaseline.TextSHA256, detectBaseline.Runs[0].TokenIDs); err != nil {
			return fmt.Errorf("same_engine result: %w", err)
		}
		if same.Results[i].LatencyMS > maxSameLatency {
			maxSameLatency = same.Results[i].LatencyMS
		}
	}
	if maxSameLatency > same.WallMS+1e-3 {
		return fmt.Errorf("same_engine max result latency %v exceeds wall %v", maxSameLatency, same.WallMS)
	}

	mixed := r.MixedTaskConcurrency
	if mixed.Requests != mixedTaskRequests || mixed.DetectBaselineSHA256 != detectTokenSHA || mixed.OCRBaselineSHA256 != ocrTokenSHA || !mixed.OutputsExact || mixed.Errors != 0 {
		return fmt.Errorf("mixed_task_concurrency summary mismatch: %+v", mixed)
	}
	if !finitePositive(mixed.WallMS) || !finitePositive(mixed.ReferenceSumMS) {
		return errors.New("mixed_task_concurrency timing non-positive")
	}
	wantMixedRef := 2*detectBaseline.Runs[0].LatencyMS + 2*ocrBaseline.Runs[0].LatencyMS
	if !near(mixed.ReferenceSumMS, wantMixedRef, 1e-3) {
		return fmt.Errorf("mixed_task reference_sum_ms=%v want %v", mixed.ReferenceSumMS, wantMixedRef)
	}
	if len(mixed.Results) != mixedTaskRequests {
		return fmt.Errorf("mixed_task results=%d want %d", len(mixed.Results), mixedTaskRequests)
	}
	for i := range mixed.Results {
		if i < 2 {
			if err := validateConcurrencyResult(mixed.Results[i], fmt.Sprintf("mixed_detect_%d", i), "detection", detectTokens, detectItems,
				detectTokenSHA, detectBaseline.TextSHA256, detectBaseline.Runs[0].TokenIDs); err != nil {
				return fmt.Errorf("mixed result: %w", err)
			}
		} else {
			if err := validateConcurrencyResult(mixed.Results[i], fmt.Sprintf("mixed_ocr_%d", i), "ocr", ocrTokens, ocrItems,
				ocrTokenSHA, ocrBaseline.TextSHA256, ocrBaseline.Runs[0].TokenIDs); err != nil {
				return fmt.Errorf("mixed result: %w", err)
			}
		}
	}

	tail := r.LongTail
	if len(tail.Runs) != longTailRuns || !tail.OutputsExact || tail.Errors != 0 {
		return fmt.Errorf("long_tail summary mismatch: %+v", tail)
	}
	samples := make([]float64, 0, longTailRuns)
	for i := range tail.Runs {
		if err := validateRun(tail.Runs[i], fmt.Sprintf("tail_%d", i), "detection", "all objects", maxNewTokens, detectTokens, detectItems, detectTokenSHA); err != nil {
			return fmt.Errorf("long_tail run: %w", err)
		}
		if !sameInts(tail.Runs[i].TokenIDs, detectBaseline.Runs[0].TokenIDs) || tail.Runs[i].TextSHA256 != detectBaseline.TextSHA256 {
			return fmt.Errorf("long_tail run %d differs from baseline", i)
		}
		samples = append(samples, tail.Runs[i].LatencyMS)
	}
	sum := tail.Summary
	if sum.Count != longTailRuns || len(sum.SamplesMS) != longTailRuns || !nearFloats(sum.SamplesMS, samples, 1e-9) {
		return errors.New("long_tail summary samples mismatch")
	}
	sorted := append([]float64(nil), samples...)
	sort.Float64s(sorted)
	mean := 0.0
	for _, v := range samples {
		mean += v
	}
	mean /= float64(len(samples))
	if !near(sum.MinMS, sorted[0], 1e-3) || !near(sum.P50MS, percentileNearestRank(sorted, 0.50), 1e-3) ||
		!near(sum.P95MS, percentileNearestRank(sorted, 0.95), 1e-3) || !near(sum.MaxMS, sorted[len(sorted)-1], 1e-3) ||
		!near(sum.MeanMS, mean, 1e-3) {
		return fmt.Errorf("long_tail summary values mismatch: %+v", sum)
	}
	if !(sum.MinMS <= sum.P50MS && sum.P50MS <= sum.P95MS && sum.P95MS <= sum.MaxMS) {
		return errors.New("long_tail summary ordering invalid")
	}
	if !finitePositive(tail.P95OverP50) || !near(tail.P95OverP50, sum.P95MS/sum.P50MS, 1e-9) || tail.P95OverP50 > tailP95Max {
		return fmt.Errorf("long_tail p95_over_p50=%v invalid", tail.P95OverP50)
	}

	multi := r.MultiEngine
	if err := validateRun(multi.Engine2Baseline, "engine2_baseline", "detection", "all objects", maxNewTokens, detectTokens, detectItems, detectTokenSHA); err != nil {
		return fmt.Errorf("multi_engine engine2_baseline: %w", err)
	}
	if !sameInts(multi.Engine2Baseline.TokenIDs, detectBaseline.Runs[0].TokenIDs) || multi.Engine2Baseline.TextSHA256 != detectBaseline.TextSHA256 {
		return errors.New("multi_engine engine2_baseline differs from baseline")
	}
	if !multi.Engine2BaselineMatches || multi.Engines != 2 || !multi.OutputsExact || multi.Errors != 0 || !multi.WithinWallRatioBound {
		return fmt.Errorf("multi_engine summary mismatch: %+v", multi)
	}
	if !finitePositive(multi.WallMS) || !finitePositive(multi.ReferenceSerialPairMS) || !finitePositive(multi.WallRatio) {
		return errors.New("multi_engine timing non-positive")
	}
	wantMultiRef := 2 * detectBaseline.Runs[0].LatencyMS
	if !near(multi.ReferenceSerialPairMS, wantMultiRef, 1e-3) {
		return fmt.Errorf("multi_engine reference_serial_pair_ms=%v want %v", multi.ReferenceSerialPairMS, wantMultiRef)
	}
	if !near(multi.WallRatio, multi.WallMS/multi.ReferenceSerialPairMS, 1e-9) || multi.WallRatio > multiWallMax {
		return fmt.Errorf("multi_engine wall_ratio=%v invalid", multi.WallRatio)
	}
	if len(multi.Results) != 2 {
		return fmt.Errorf("multi_engine results=%d want 2", len(multi.Results))
	}
	for i := range multi.Results {
		if err := validateConcurrencyResult(multi.Results[i], fmt.Sprintf("multi_engine_%d", i), "detection", detectTokens, detectItems,
			detectTokenSHA, detectBaseline.TextSHA256, detectBaseline.Runs[0].TokenIDs); err != nil {
			return fmt.Errorf("multi_engine result: %w", err)
		}
	}

	g := r.GPUMemory
	if !g.Observed || g.Query != "nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits" || g.SampleIntervalMS != gpuSampleIntervalMS || g.TotalMiB != h.GPUTotalMiB || g.Error != "" {
		return fmt.Errorf("gpu_memory metadata mismatch: %+v", g)
	}
	if g.BeforeLoadMiB <= 0 || g.AfterEngine1LoadMiB <= g.BeforeLoadMiB ||
		g.SingleEngineConcurrencyPeakMiB < g.AfterEngine1LoadMiB ||
		g.AfterEngine2LoadMiB <= g.AfterEngine1LoadMiB ||
		g.MultiEngineConcurrencyPeakMiB < g.AfterEngine2LoadMiB ||
		g.MultiEngineConcurrencyPeakMiB > g.TotalMiB ||
		g.AfterEngine2DestroyMiB >= g.AfterEngine2LoadMiB ||
		g.AfterEngine1DestroyMiB >= g.AfterEngine1LoadMiB ||
		g.AfterEngine1DestroyMiB >= g.AfterEngine2DestroyMiB ||
		g.AfterEngine1DestroyMiB <= 0 {
		return fmt.Errorf("gpu_memory structure invalid: %+v", g)
	}

	d := r.EngineDestroy
	if !d.Engine2Destroyed || !d.Engine1Destroyed || d.Errors != 0 || d.Engine2Error != "" || d.Engine1Error != "" {
		return fmt.Errorf("engine_destroy invalid: %+v", d)
	}

	a := r.Analysis
	if !a.SameEngineSerializationObserved || !a.SameEngineOutputsExact || !a.MultiEngineConcurrentSupported || !a.MultiEngineOutputsExact ||
		!a.LongTailRunsExact || !a.GPUMemoryObserved || a.ProductionCodeChanged {
		return fmt.Errorf("analysis flags mismatch: %+v", a)
	}
	if !near(a.SameEngineSerializationRatio, same.SerializationRatio, 1e-9) ||
		!near(a.MultiEngineWallRatio, multi.WallRatio, 1e-9) ||
		!near(a.LongTailP95OverP50, tail.P95OverP50, 1e-9) {
		return errors.New("analysis numeric fields mismatch")
	}
	if err := containsAll(a.Conclusion, "published WeVisOne-VL-2B fp16 contract-v3 artifact", "opMu", "bit-identical", "two separate Engine instances", "diagnostic only", "no production change is required"); err != nil {
		return fmt.Errorf("analysis conclusion: %w", err)
	}
	if len(a.Limitations) != 12 {
		return fmt.Errorf("analysis limitations=%d want 12", len(a.Limitations))
	}
	limNeedles := []string{
		"Single host/GPU/artifact scope",
		"Timing values",
		"opMu",
		"two Engine instances",
		"video, multi-image, multi-turn",
		"No production code",
		"detection and OCR",
		"cross-platform",
		"Long-tail latency",
		"race detector",
		"100 ms",
		"MaskThreshold",
	}
	for i, n := range limNeedles {
		if !strings.Contains(a.Limitations[i], n) {
			return fmt.Errorf("analysis limitations[%d] missing %q", i, n)
		}
	}

	dec := r.Decision
	if dec.ProductionChangesRequired || dec.ProductionCodeChanged || dec.AdoptionStatus != adoptionStatus {
		return fmt.Errorf("decision mismatch: %+v", dec)
	}
	if err := containsAll(dec.Rationale, "Diagnostic evidence only", "opMu", "strict-EP fp16 contract-v3", "no production code"); err != nil {
		return fmt.Errorf("decision rationale: %w", err)
	}

	return validateGates(r.Gates, r.GateTotal, r.GatePassed, r.GateFailed, r.GateAllPassed)
}

func validateGates(checks []gateCheck, total, passed, failed int, allPassed bool) error {
	if len(checks) != len(expectedGateIDs) {
		return fmt.Errorf("gate_checks=%d want %d", len(checks), len(expectedGateIDs))
	}
	if total != len(checks) {
		return fmt.Errorf("gate_total=%d want %d", total, len(checks))
	}
	seen := map[string]bool{}
	countPassed := 0
	for i, c := range checks {
		if c.ID != expectedGateIDs[i] {
			return fmt.Errorf("gate_checks[%d] id=%q want %q", i, c.ID, expectedGateIDs[i])
		}
		if seen[c.ID] {
			return fmt.Errorf("gate check %q duplicated", c.ID)
		}
		seen[c.ID] = true
		if !c.Passed {
			return fmt.Errorf("gate check %q did not pass", c.ID)
		}
		countPassed++
		wantDetail, ok := expectedGateDetails[c.ID]
		if !ok {
			return fmt.Errorf("gate check %q missing expected detail", c.ID)
		}
		if c.Detail != wantDetail {
			return fmt.Errorf("gate check %q detail=%q want %q", c.ID, c.Detail, wantDetail)
		}
	}
	if passed != countPassed || failed != len(checks)-countPassed {
		return fmt.Errorf("gate counts passed=%d failed=%d want passed=%d failed=%d", passed, failed, countPassed, len(checks)-countPassed)
	}
	if !allPassed || failed != 0 {
		return errors.New("gate_all_passed must be true with zero failures")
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
		if strings.Contains(p, "concurrencycheck") {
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
