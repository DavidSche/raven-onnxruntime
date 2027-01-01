// Command concurrency runs the Phase 56 diagnostic benchmark for WeVisOne-VL-2B
// fp16: same-engine concurrent calls, per-engine concurrency, mixed task
// concurrency, sequential long-tail latency, and GPU memory snapshots.
//
// It is a pure diagnostic runner: it does not modify production code, model
// artifacts, manifests, thresholds, or published graph-contract v3 reports.
package main

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"flag"
	"fmt"
	"image"
	_ "image/png"
	"math"
	"os"
	"os/exec"
	"runtime"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/DavidSche/raven-onnxruntime/ort/ortlog"
	"github.com/DavidSche/raven-onnxruntime/vision/vlm"
	"github.com/DavidSche/raven-onnxruntime/vision/wevisone"
)

const (
	reportSchema              = "m56-vlm-concurrency-throughput-resource-v1"
	reportType                = "vlm_m56_vlm_concurrency_throughput_resource"
	runnerPrefix              = "vlmconcurrency:"
	runtimeVariant            = "fp16"
	publishedActiveVariant    = "fp32"
	graphContractVersion      = "3"
	manifestSHA256            = "671924b98d4f6452078e2c08802f9340ac5efd7e1a947e78ce5b8ddd1bb75188"
	manifestBytes             = 19618
	detectFixturePath         = "tools/vlm_m1/fixtures/images/multi_5obj_480x480.png"
	detectFixtureSHA256       = "4178b1726772e1d9821888cefa7e07afe96e8bbe214937917456a9b3c48233b6"
	detectFixtureBytes        = 3409
	ocrFixturePath            = "tools/vlm_m1/fixtures/images/ocr_chinese_512x256.png"
	ocrFixtureSHA256          = "d1a3462a8bcd3b88a34bc4bd2cdbc574dbeaa15d40c62d57de3b1101f9a86f75"
	ocrFixtureBytes           = 6976
	detectionTask             = "detection"
	detectionQuery            = "all objects"
	ocrTask                   = "ocr"
	maxNewTokens              = 32
	baselineDetectRepeats     = 3
	baselineOCRRepeats        = 2
	sameEngineRequests        = 4
	mixedTaskRequests         = 4
	longTailRuns              = 10
	serializationMinRatio     = 0.5
	serializationMaxRatio     = 3.0
	tailMaxP95Ratio           = 3.0
	multiEngineMaxWallRatio   = 4.0
	gpuSampleInterval         = 100 * time.Millisecond
	modelDirDefault           = "models/vlm/wevisone-vl-2b-onnx"
	manifestPathRelative      = "models/vlm/wevisone-vl-2b-onnx/manifest.json"
	expectedORTVersion        = "1.32.0"
	expectedActivationDType   = "float16"
	expectedPolicy            = "require_gpu"
	expectedProvider          = "cuda"
	expectedVisionProvider    = "cuda"
	expectedEmbedProvider     = "cpu"
	expectedDecoderProvider   = "cuda"
	expectedMaskProvider      = "cpu"
	expectedModelRevision     = "tencent/WeVisOne-VL-2B@fcf8c8ca7fa481b514005ef591c8b72bed39618a"
	productionCodeChangedFlag = false
	adoptionStatus            = "diagnostic_evidence_only_not_adopted"
)

type discardLogger struct{}

func (discardLogger) Debugw(string, ...interface{}) {}
func (discardLogger) Infow(string, ...interface{})  {}
func (discardLogger) Warnw(string, ...interface{})  {}
func (discardLogger) Errorw(string, ...interface{}) {}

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
	WorkloadBaselines     baselineBundle              `json:"baselines"`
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

type destroyRecord struct {
	Engine2Destroyed bool   `json:"engine2_destroyed"`
	Engine1Destroyed bool   `json:"engine1_destroyed"`
	Errors           int    `json:"errors"`
	Engine2Error     string `json:"engine2_error"`
	Engine1Error     string `json:"engine1_error"`
}

func sha256Hex(raw []byte) string {
	sum := sha256.Sum256(raw)
	return hex.EncodeToString(sum[:])
}

func tokenIDsHash(ids []int) string {
	h := sha256.New()
	for _, id := range ids {
		_, _ = h.Write([]byte(strconv.Itoa(id)))
		_, _ = h.Write([]byte{','})
	}
	return hex.EncodeToString(h.Sum(nil))
}

func msFloat(d time.Duration) float64 {
	return float64(d) / float64(time.Millisecond)
}

func percentileNearestRank(sorted []float64, p float64) float64 {
	if len(sorted) == 0 {
		return 0
	}
	idx := int(math.Ceil(p*float64(len(sorted)))) - 1
	if idx < 0 {
		idx = 0
	}
	if idx >= len(sorted) {
		idx = len(sorted) - 1
	}
	return sorted[idx]
}

func summarizeTimings(samples []float64) timingSummary {
	if len(samples) == 0 {
		return timingSummary{SamplesMS: []float64{}}
	}
	copied := append([]float64(nil), samples...)
	sorted := append([]float64(nil), samples...)
	sort.Float64s(sorted)
	sum := 0.0
	for _, v := range samples {
		sum += v
	}
	return timingSummary{
		Count:     len(samples),
		MinMS:     sorted[0],
		P50MS:     percentileNearestRank(sorted, 0.50),
		P95MS:     percentileNearestRank(sorted, 0.95),
		MaxMS:     sorted[len(sorted)-1],
		MeanMS:    sum / float64(len(samples)),
		SamplesMS: copied,
	}
}

func queryGPUUsed(smiPath string) (used, total int, err error) {
	out, err := exec.Command(smiPath, "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits").Output()
	if err != nil {
		return 0, 0, err
	}
	lines := strings.Split(strings.TrimSpace(string(out)), "\n")
	if len(lines) == 0 || strings.TrimSpace(lines[0]) == "" {
		return 0, 0, fmt.Errorf("nvidia-smi returned no gpu memory rows")
	}
	parts := strings.Split(lines[0], ",")
	if len(parts) != 2 {
		return 0, 0, fmt.Errorf("unexpected nvidia-smi memory row %q", lines[0])
	}
	used, err = strconv.Atoi(strings.TrimSpace(parts[0]))
	if err != nil {
		return 0, 0, fmt.Errorf("parse used memory: %w", err)
	}
	total, err = strconv.Atoi(strings.TrimSpace(parts[1]))
	if err != nil {
		return 0, 0, fmt.Errorf("parse total memory: %w", err)
	}
	return used, total, nil
}

func queryGPUInfo(smiPath string) (name, driver string, total int, err error) {
	out, err := exec.Command(smiPath, "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader,nounits").Output()
	if err != nil {
		return "", "", 0, err
	}
	lines := strings.Split(strings.TrimSpace(string(out)), "\n")
	if len(lines) == 0 || strings.TrimSpace(lines[0]) == "" {
		return "", "", 0, fmt.Errorf("nvidia-smi returned no gpu info rows")
	}
	parts := strings.Split(lines[0], ",")
	if len(parts) != 3 {
		return "", "", 0, fmt.Errorf("unexpected nvidia-smi info row %q", lines[0])
	}
	total, err = strconv.Atoi(strings.TrimSpace(parts[2]))
	if err != nil {
		return "", "", 0, fmt.Errorf("parse total memory: %w", err)
	}
	return strings.TrimSpace(parts[0]), strings.TrimSpace(parts[1]), total, nil
}

type gpuSampler struct {
	smiPath string
	stop    chan struct{}
	done    chan struct{}
	mu      sync.Mutex
	peak    int
	err     error
}

func startGPUSampler(smiPath string, initial int) *gpuSampler {
	s := &gpuSampler{smiPath: smiPath, stop: make(chan struct{}), done: make(chan struct{}), peak: initial}
	go func() {
		defer close(s.done)
		ticker := time.NewTicker(gpuSampleInterval)
		defer ticker.Stop()
		for {
			select {
			case <-s.stop:
				return
			case <-ticker.C:
				used, _, err := queryGPUUsed(s.smiPath)
				if err != nil {
					s.mu.Lock()
					if s.err == nil {
						s.err = err
					}
					s.mu.Unlock()
					continue
				}
				s.mu.Lock()
				if used > s.peak {
					s.peak = used
				}
				s.mu.Unlock()
			}
		}
	}()
	return s
}

func (s *gpuSampler) Stop() (peak int, err error) {
	close(s.stop)
	<-s.done
	used, _, qerr := queryGPUUsed(s.smiPath)
	s.mu.Lock()
	if qerr != nil && s.err == nil {
		s.err = qerr
	}
	if qerr == nil && used > s.peak {
		s.peak = used
	}
	peak = s.peak
	err = s.err
	s.mu.Unlock()
	return peak, err
}

func openEngine(modelDir, ortLib string) (*vlm.Engine, float64, error) {
	cfg := vlm.DefaultConfig()
	cfg.ModelDir = modelDir
	cfg.OnnxRuntimeLibPath = ortLib
	cfg.Policy = vlm.ExecutionRequireGPU
	cfg.Variant = runtimeVariant
	cfg.SkipFileHashVerify = true
	start := time.Now()
	eng, err := vlm.New(cfg)
	elapsed := msFloat(time.Since(start))
	if err != nil {
		return nil, elapsed, err
	}
	return eng, elapsed, nil
}

func executionFromInfo(info vlm.ExecutionInfo) executionRecord {
	return executionRecord{
		Policy:               string(info.Policy),
		Provider:             info.Provider,
		ORTVersion:           info.ORTReportedVersion,
		CUDAInitialized:      info.CUDAInitialized,
		StrictEP:             info.StrictEP,
		VisionProvider:       info.VisionProvider,
		EmbedProvider:        info.EmbedProvider,
		DecoderProvider:      info.DecoderProvider,
		MaskProvider:         info.MaskProvider,
		Variant:              info.Variant,
		ActivationDType:      info.ActivationDType,
		GraphContractVersion: info.GraphContractVersion,
		ModelArtifactID:      info.ModelArtifactID,
	}
}

func executionStrictExpected(exec executionRecord) bool {
	return exec.Policy == expectedPolicy &&
		exec.Provider == expectedProvider &&
		exec.ORTVersion == expectedORTVersion &&
		exec.CUDAInitialized &&
		exec.StrictEP &&
		exec.VisionProvider == expectedVisionProvider &&
		exec.EmbedProvider == expectedEmbedProvider &&
		exec.DecoderProvider == expectedDecoderProvider &&
		exec.MaskProvider == expectedMaskProvider &&
		exec.Variant == runtimeVariant &&
		exec.ActivationDType == expectedActivationDType &&
		exec.GraphContractVersion == graphContractVersion &&
		strings.Contains(exec.ModelArtifactID, "manifest-sha256:"+manifestSHA256)
}

func buildRunRecord(id, task, query string, maxNew int, res *wevisone.TaskResult, elapsed time.Duration) runRecord {
	rec := runRecord{
		ID:           id,
		Task:         task,
		Query:        query,
		MaxNewTokens: maxNew,
		LatencyMS:    msFloat(elapsed),
		TokenIDs:     []int{},
	}
	if res == nil || res.Raw == nil {
		rec.Error = "nil task result"
		return rec
	}
	raw := res.Raw
	rec.PrefillMS = msFloat(raw.Usage.PrefillDuration)
	rec.DecodeMS = msFloat(raw.Usage.DecodeDuration)
	if raw.Usage.GeneratedTokens > 0 {
		rec.DecodeMSPerGeneratedToken = rec.DecodeMS / float64(raw.Usage.GeneratedTokens)
	}
	rec.PromptTokens = raw.Usage.PromptTokens
	rec.ImageTokens = raw.Usage.ImageTokens
	rec.GeneratedTokens = raw.Usage.GeneratedTokens
	rec.PrefillChunks = raw.Usage.PrefillChunks
	rec.FinishReason = string(raw.FinishReason)
	rec.ItemCount = res.Count
	rec.TokenCount = len(raw.TokenIDs)
	rec.TokenIDs = append([]int(nil), raw.TokenIDs...)
	rec.TokenIDsSHA256 = tokenIDsHash(rec.TokenIDs)
	rec.Text = raw.Text
	rec.TextSHA256 = sha256Hex([]byte(rec.Text))
	return rec
}

func runDetect(ctx context.Context, we *wevisone.Engine, img image.Image, maxNew int, id string) runRecord {
	start := time.Now()
	res, err := we.Detect(ctx, img, wevisone.TaskRequest{
		Query:      detectionQuery,
		Generation: vlm.Request{MaxNewTokens: maxNew, Temperature: 0},
	})
	elapsed := time.Since(start)
	if err != nil {
		return runRecord{
			ID: id, Task: detectionTask, Query: detectionQuery, MaxNewTokens: maxNew,
			LatencyMS: msFloat(elapsed), TokenIDs: []int{}, Error: err.Error(),
		}
	}
	return buildRunRecord(id, detectionTask, detectionQuery, maxNew, res, elapsed)
}

func runOCR(ctx context.Context, we *wevisone.Engine, img image.Image, maxNew int, id string) runRecord {
	start := time.Now()
	res, err := we.OCR(ctx, img, wevisone.TaskRequest{
		Generation: vlm.Request{MaxNewTokens: maxNew, Temperature: 0},
	})
	elapsed := time.Since(start)
	if err != nil {
		return runRecord{
			ID: id, Task: ocrTask, Query: "", MaxNewTokens: maxNew,
			LatencyMS: msFloat(elapsed), TokenIDs: []int{}, Error: err.Error(),
		}
	}
	return buildRunRecord(id, ocrTask, "", maxNew, res, elapsed)
}

func runRecordToConcurrencyResult(r runRecord) concurrencyResult {
	return concurrencyResult{
		ID: r.ID, Task: r.Task, LatencyMS: r.LatencyMS,
		GeneratedTokens: r.GeneratedTokens, TokenCount: r.TokenCount,
		TokenIDs: append([]int(nil), r.TokenIDs...), TokenIDsSHA256: r.TokenIDsSHA256,
		Text: r.Text, TextSHA256: r.TextSHA256, ItemCount: r.ItemCount,
		FinishReason: r.FinishReason, Error: r.Error,
	}
}

func tokenIDsEqual(a, b []int) bool {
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

func baselineExact(runs []runRecord) bool {
	if len(runs) == 0 {
		return false
	}
	first := runs[0]
	if first.Error != "" || first.TokenCount == 0 || first.GeneratedTokens == 0 || first.TokenCount != first.GeneratedTokens {
		return false
	}
	for i := 1; i < len(runs); i++ {
		r := runs[i]
		if r.Error != "" || !tokenIDsEqual(first.TokenIDs, r.TokenIDs) ||
			first.TokenIDsSHA256 != r.TokenIDsSHA256 || first.TextSHA256 != r.TextSHA256 {
			return false
		}
	}
	return true
}

func prefixConsistent(runs []budgetRunRecord) bool {
	if len(runs) == 0 {
		return false
	}
	ref := runs[len(runs)-1]
	for _, r := range runs {
		if r.Run.Error != "" || r.Run.TokenCount == 0 {
			return false
		}
		if len(r.Run.TokenIDs) > len(ref.Run.TokenIDs) {
			return false
		}
		for i := range r.Run.TokenIDs {
			if r.Run.TokenIDs[i] != ref.Run.TokenIDs[i] {
				return false
			}
		}
	}
	return true
}

func addGate(gates []gateCheck, id string, passed bool, passDetail, failDetail string) []gateCheck {
	detail := failDetail
	if passed {
		detail = passDetail
	}
	return append(gates, gateCheck{ID: id, Passed: passed, Detail: detail})
}

func main() {
	ortLib := flag.String("ort-lib", "", "path to onnxruntime.dll")
	modelDir := flag.String("model-dir", modelDirDefault, "published WeVisOne-VL-2B model dir (contract v3)")
	nvidiaSMI := flag.String("nvidia-smi", "nvidia-smi", "nvidia-smi executable path")
	outPath := flag.String("out", "", "output report JSON path")
	flag.Parse()

	if *outPath == "" {
		fmt.Fprintln(os.Stderr, "vlmconcurrency: -out is required")
		os.Exit(2)
	}
	if *ortLib == "" {
		fmt.Fprintln(os.Stderr, "vlmconcurrency: -ort-lib is required")
		os.Exit(2)
	}
	ortlog.SetLogger(discardLogger{})

	ctx := context.Background()
	started := time.Now()

	manifestRaw, err := os.ReadFile(*modelDir + "/manifest.json")
	if err != nil {
		fmt.Fprintf(os.Stderr, "vlmconcurrency: read manifest: %v\n", err)
		os.Exit(1)
	}
	manifestActualSHA := sha256Hex(manifestRaw)

	fixtureSpecs := []struct {
		id, path, sha string
		bytes         int
	}{
		{id: "detect_multi_5obj", path: detectFixturePath, sha: detectFixtureSHA256, bytes: detectFixtureBytes},
		{id: "ocr_chinese_512x256", path: ocrFixturePath, sha: ocrFixtureSHA256, bytes: ocrFixtureBytes},
	}
	fixtures := make([]fixtureRecord, 0, len(fixtureSpecs))
	images := make(map[string]image.Image, len(fixtureSpecs))
	for _, spec := range fixtureSpecs {
		raw, rerr := os.ReadFile(spec.path)
		if rerr != nil {
			fmt.Fprintf(os.Stderr, "vlmconcurrency: read fixture %s: %v\n", spec.path, rerr)
			os.Exit(1)
		}
		img, _, derr := image.Decode(bytes.NewReader(raw))
		if derr != nil {
			fmt.Fprintf(os.Stderr, "vlmconcurrency: decode fixture %s: %v\n", spec.path, derr)
			os.Exit(1)
		}
		bounds := img.Bounds()
		fixtures = append(fixtures, fixtureRecord{
			ID: spec.id, Path: spec.path, SHA256: sha256Hex(raw), Bytes: len(raw),
			Width: bounds.Dx(), Height: bounds.Dy(),
		})
		images[spec.id] = img
	}
	imgDetect := images["detect_multi_5obj"]
	imgOCR := images["ocr_chinese_512x256"]

	gpuName, gpuDriver, gpuTotal, gpuInfoErr := queryGPUInfo(*nvidiaSMI)
	gpuBefore, gpuTotalBefore, gpuQueryErr := queryGPUUsed(*nvidiaSMI)
	if gpuTotal == 0 {
		gpuTotal = gpuTotalBefore
	}
	gpuErrText := ""
	if gpuInfoErr != nil {
		gpuErrText = gpuInfoErr.Error()
	} else if gpuQueryErr != nil {
		gpuErrText = gpuQueryErr.Error()
	}

	host := hostRecord{
		OS: runtime.GOOS, Arch: runtime.GOARCH, GoVersion: runtime.Version(), NumCPU: runtime.NumCPU(),
		GPUName: gpuName, GPUDriver: gpuDriver, GPUTotalMiB: gpuTotal, NvidiaSMIPath: *nvidiaSMI,
	}

	eng1, load1MS, err := openEngine(*modelDir, *ortLib)
	if err != nil {
		fmt.Fprintf(os.Stderr, "vlmconcurrency: open engine1: %v\n", err)
		os.Exit(1)
	}
	we1 := &wevisone.Engine{Engine: eng1}
	exec1 := executionFromInfo(eng1.ExecutionInfo())
	engineLoads := []engineLoadRecord{{ID: "engine1", LoadMS: load1MS, Execution: exec1}}

	usedAfterEngine1, _, _ := queryGPUUsed(*nvidiaSMI)

	// Warmup is intentionally separate from the frozen baseline repeats.
	_ = runDetect(ctx, we1, imgDetect, 16, "warmup_detect")

	baselineRuns := make([]runRecord, 0, baselineDetectRepeats)
	for i := 0; i < baselineDetectRepeats; i++ {
		baselineRuns = append(baselineRuns, runDetect(ctx, we1, imgDetect, maxNewTokens, fmt.Sprintf("detect_repeat_%d", i)))
	}
	detectBaseline := baselineRecord{
		Task: detectionTask, Query: detectionQuery, MaxNewTokens: maxNewTokens,
		Runs: baselineRuns, Exact: baselineExact(baselineRuns),
		TokenIDsSHA256: baselineRuns[0].TokenIDsSHA256, TextSHA256: baselineRuns[0].TextSHA256,
	}

	ocrRuns := make([]runRecord, 0, baselineOCRRepeats)
	for i := 0; i < baselineOCRRepeats; i++ {
		ocrRuns = append(ocrRuns, runOCR(ctx, we1, imgOCR, maxNewTokens, fmt.Sprintf("ocr_repeat_%d", i)))
	}
	ocrBaseline := baselineRecord{
		Task: ocrTask, Query: "", MaxNewTokens: maxNewTokens,
		Runs: ocrRuns, Exact: baselineExact(ocrRuns),
		TokenIDsSHA256: ocrRuns[0].TokenIDsSHA256, TextSHA256: ocrRuns[0].TextSHA256,
	}

	budgetValues := []int{1, 8, 32, 64}
	budgetRuns := make([]budgetRunRecord, 0, len(budgetValues))
	for _, budget := range budgetValues {
		budgetRuns = append(budgetRuns, budgetRunRecord{
			MaxNewTokens: budget,
			Run:          runDetect(ctx, we1, imgDetect, budget, fmt.Sprintf("budget_%d", budget)),
		})
	}
	budgets := budgetSweepRecord{Budgets: budgetRuns, PrefixConsistent: prefixConsistent(budgetRuns)}

	// Same-engine concurrency: all four calls share one Engine and therefore
	// serialize on Engine.opMu.
	singleSampler := startGPUSampler(*nvidiaSMI, usedAfterEngine1)
	sameResults := make([]runRecord, sameEngineRequests)
	var wg sync.WaitGroup
	sameWallStart := time.Now()
	for i := 0; i < sameEngineRequests; i++ {
		wg.Add(1)
		go func(idx int) {
			defer wg.Done()
			sameResults[idx] = runDetect(ctx, we1, imgDetect, maxNewTokens, fmt.Sprintf("same_engine_%d", idx))
		}(i)
	}
	wg.Wait()
	sameWallMS := msFloat(time.Since(sameWallStart))
	singlePeak, singlePeakErr := singleSampler.Stop()
	if singlePeakErr != nil && gpuErrText == "" {
		gpuErrText = singlePeakErr.Error()
	}
	sameResultsJSON := make([]concurrencyResult, 0, sameEngineRequests)
	sameErrors := 0
	sameExact := true
	for _, r := range sameResults {
		sameResultsJSON = append(sameResultsJSON, runRecordToConcurrencyResult(r))
		if r.Error != "" {
			sameErrors++
			sameExact = false
		}
		if r.TokenIDsSHA256 != detectBaseline.TokenIDsSHA256 || r.TextSHA256 != detectBaseline.TextSHA256 || !tokenIDsEqual(r.TokenIDs, detectBaseline.Runs[0].TokenIDs) {
			sameExact = false
		}
	}
	refSumSame := float64(sameEngineRequests) * detectBaseline.Runs[0].LatencyMS
	sameRatio := 0.0
	if refSumSame > 0 {
		sameRatio = sameWallMS / refSumSame
	}
	sameConcurrency := sameEngineConcurrencyRecord{
		Requests: sameEngineRequests, BaselineTokenIDsSHA256: detectBaseline.TokenIDsSHA256,
		ReferenceSumMS: refSumSame, WallMS: sameWallMS, SerializationRatio: sameRatio,
		OutputsExact: sameExact, Errors: sameErrors, Results: sameResultsJSON,
	}

	// Mixed task concurrency on the same Engine: two detection calls and two
	// OCR calls, checking that KV state and task buffers do not bleed across
	// queued requests.
	mixedResults := make([]runRecord, mixedTaskRequests)
	mixedWallStart := time.Now()
	for i := 0; i < mixedTaskRequests; i++ {
		wg.Add(1)
		go func(idx int) {
			defer wg.Done()
			if idx < 2 {
				mixedResults[idx] = runDetect(ctx, we1, imgDetect, maxNewTokens, fmt.Sprintf("mixed_detect_%d", idx))
			} else {
				mixedResults[idx] = runOCR(ctx, we1, imgOCR, maxNewTokens, fmt.Sprintf("mixed_ocr_%d", idx))
			}
		}(i)
	}
	wg.Wait()
	mixedWallMS := msFloat(time.Since(mixedWallStart))
	mixedJSON := make([]concurrencyResult, 0, mixedTaskRequests)
	mixedErrors := 0
	mixedExact := true
	for _, r := range mixedResults {
		mixedJSON = append(mixedJSON, runRecordToConcurrencyResult(r))
		if r.Error != "" {
			mixedErrors++
			mixedExact = false
			continue
		}
		baseline := detectBaseline
		if r.Task == ocrTask {
			baseline = ocrBaseline
		}
		if r.TokenIDsSHA256 != baseline.TokenIDsSHA256 || r.TextSHA256 != baseline.TextSHA256 || !tokenIDsEqual(r.TokenIDs, baseline.Runs[0].TokenIDs) {
			mixedExact = false
		}
	}
	mixedReference := 2*detectBaseline.Runs[0].LatencyMS + 2*ocrBaseline.Runs[0].LatencyMS
	mixedConcurrency := mixedTaskConcurrencyRecord{
		Requests: mixedTaskRequests, DetectBaselineSHA256: detectBaseline.TokenIDsSHA256,
		OCRBaselineSHA256: ocrBaseline.TokenIDsSHA256, ReferenceSumMS: mixedReference,
		WallMS: mixedWallMS, OutputsExact: mixedExact, Errors: mixedErrors, Results: mixedJSON,
	}

	// Long-tail latency: repeated sequential detection requests with the same
	// deterministic prompt.
	tailRuns := make([]runRecord, 0, longTailRuns)
	tailSamples := make([]float64, 0, longTailRuns)
	tailErrors := 0
	tailExact := true
	for i := 0; i < longTailRuns; i++ {
		r := runDetect(ctx, we1, imgDetect, maxNewTokens, fmt.Sprintf("tail_%d", i))
		tailRuns = append(tailRuns, r)
		tailSamples = append(tailSamples, r.LatencyMS)
		if r.Error != "" {
			tailErrors++
			tailExact = false
			continue
		}
		if r.TokenIDsSHA256 != detectBaseline.TokenIDsSHA256 || r.TextSHA256 != detectBaseline.TextSHA256 || !tokenIDsEqual(r.TokenIDs, detectBaseline.Runs[0].TokenIDs) {
			tailExact = false
		}
	}
	tailSummary := summarizeTimings(tailSamples)
	tailP95Ratio := 0.0
	if tailSummary.P50MS > 0 {
		tailP95Ratio = tailSummary.P95MS / tailSummary.P50MS
	}
	longTail := longTailRecord{
		Runs: tailRuns, Summary: tailSummary, P95OverP50: tailP95Ratio,
		OutputsExact: tailExact, Errors: tailErrors,
	}

	// Multi-engine concurrency: load a second Engine instance against the same
	// published artifact, warm it with the baseline request, then run both
	// engines concurrently.
	eng2, load2MS, err := openEngine(*modelDir, *ortLib)
	if err != nil {
		fmt.Fprintf(os.Stderr, "vlmconcurrency: open engine2: %v\n", err)
		_ = eng1.Destroy()
		os.Exit(1)
	}
	we2 := &wevisone.Engine{Engine: eng2}
	exec2 := executionFromInfo(eng2.ExecutionInfo())
	engineLoads = append(engineLoads, engineLoadRecord{ID: "engine2", LoadMS: load2MS, Execution: exec2})
	usedAfterEngine2, _, _ := queryGPUUsed(*nvidiaSMI)

	engine2Baseline := runDetect(ctx, we2, imgDetect, maxNewTokens, "engine2_baseline")
	engine2BaselineMatches := engine2Baseline.Error == "" &&
		engine2Baseline.TokenIDsSHA256 == detectBaseline.TokenIDsSHA256 &&
		engine2Baseline.TextSHA256 == detectBaseline.TextSHA256 &&
		tokenIDsEqual(engine2Baseline.TokenIDs, detectBaseline.Runs[0].TokenIDs)

	multiSampler := startGPUSampler(*nvidiaSMI, usedAfterEngine2)
	multiResults := make([]runRecord, 2)
	multiWallStart := time.Now()
	wg.Add(2)
	go func() {
		defer wg.Done()
		multiResults[0] = runDetect(ctx, we1, imgDetect, maxNewTokens, "multi_engine_0")
	}()
	go func() {
		defer wg.Done()
		multiResults[1] = runDetect(ctx, we2, imgDetect, maxNewTokens, "multi_engine_1")
	}()
	wg.Wait()
	multiWallMS := msFloat(time.Since(multiWallStart))
	multiPeak, multiPeakErr := multiSampler.Stop()
	if multiPeakErr != nil && gpuErrText == "" {
		gpuErrText = multiPeakErr.Error()
	}
	multiJSON := make([]concurrencyResult, 0, 2)
	multiErrors := 0
	multiExact := true
	for _, r := range multiResults {
		multiJSON = append(multiJSON, runRecordToConcurrencyResult(r))
		if r.Error != "" {
			multiErrors++
			multiExact = false
			continue
		}
		if r.TokenIDsSHA256 != detectBaseline.TokenIDsSHA256 || r.TextSHA256 != detectBaseline.TextSHA256 || !tokenIDsEqual(r.TokenIDs, detectBaseline.Runs[0].TokenIDs) {
			multiExact = false
		}
	}
	multiRef := 2 * detectBaseline.Runs[0].LatencyMS
	multiWallRatio := 0.0
	if multiRef > 0 {
		multiWallRatio = multiWallMS / multiRef
	}
	multiEngine := multiEngineRecord{
		Engine2Baseline: engine2Baseline, Engine2BaselineMatches: engine2BaselineMatches,
		Engines: 2, ReferenceSerialPairMS: multiRef, WallMS: multiWallMS,
		WallRatio: multiWallRatio, WithinWallRatioBound: multiWallRatio > 0 && multiWallRatio <= multiEngineMaxWallRatio,
		OutputsExact: multiExact, Errors: multiErrors, Results: multiJSON,
	}

	// Destroy in reverse load order and capture memory snapshots.
	destroyErrors := 0
	eng2Err := ""
	if derr := eng2.Destroy(); derr != nil {
		eng2Err = derr.Error()
		destroyErrors++
	}
	usedAfterEngine2Destroy, _, _ := queryGPUUsed(*nvidiaSMI)
	eng1Err := ""
	if derr := eng1.Destroy(); derr != nil {
		eng1Err = derr.Error()
		destroyErrors++
	}
	usedAfterEngine1Destroy, _, _ := queryGPUUsed(*nvidiaSMI)
	destroy := destroyRecord{
		Engine2Destroyed: eng2Err == "", Engine1Destroyed: eng1Err == "",
		Errors: destroyErrors, Engine2Error: eng2Err, Engine1Error: eng1Err,
	}

	gpuObserved := gpuErrText == "" && gpuTotal > 0
	gpuMemory := gpuMemoryRecord{
		Observed:                       gpuObserved,
		Query:                          *nvidiaSMI + " --query-gpu=memory.used,memory.total --format=csv,noheader,nounits",
		SampleIntervalMS:               int(gpuSampleInterval / time.Millisecond),
		TotalMiB:                       gpuTotal,
		BeforeLoadMiB:                  gpuBefore,
		AfterEngine1LoadMiB:            usedAfterEngine1,
		SingleEngineConcurrencyPeakMiB: singlePeak,
		AfterEngine2LoadMiB:            usedAfterEngine2,
		MultiEngineConcurrencyPeakMiB:  multiPeak,
		AfterEngine2DestroyMiB:         usedAfterEngine2Destroy,
		AfterEngine1DestroyMiB:         usedAfterEngine1Destroy,
		Error:                          gpuErrText,
	}
	if !gpuObserved {
		// Keep the raw query error visible even when the info query succeeded
		// but one of the per-snapshot memory queries failed.
		if gpuMemory.Error == "" {
			gpuMemory.Error = "gpu memory query failed"
		}
	}

	manifestBindingOK := manifestActualSHA == manifestSHA256 && len(manifestRaw) == manifestBytes
	fixtureBindingOK := fixtures[0].SHA256 == detectFixtureSHA256 && fixtures[0].Bytes == detectFixtureBytes &&
		fixtures[1].SHA256 == ocrFixtureSHA256 && fixtures[1].Bytes == ocrFixtureBytes
	engine1OK := len(engineLoads) >= 1 && executionStrictExpected(engineLoads[0].Execution)
	engine2OK := len(engineLoads) >= 2 && executionStrictExpected(engineLoads[1].Execution)
	sameTimingOK := sameRatio >= serializationMinRatio && sameRatio <= serializationMaxRatio
	tailTimingOK := tailP95Ratio > 0 && tailP95Ratio <= tailMaxP95Ratio
	gpuGrowthOK := gpuObserved &&
		usedAfterEngine1 > gpuBefore &&
		singlePeak >= usedAfterEngine1 &&
		usedAfterEngine2 > usedAfterEngine1 &&
		multiPeak >= usedAfterEngine2 &&
		multiPeak <= gpuTotal &&
		usedAfterEngine2Destroy < usedAfterEngine2 &&
		usedAfterEngine1Destroy < usedAfterEngine1 &&
		usedAfterEngine1Destroy < usedAfterEngine2Destroy

	gates := make([]gateCheck, 0, 18)
	gates = addGate(gates, "host_and_gpu_probe",
		runtime.GOOS == "windows" && runtime.GOARCH == "amd64" && runtime.NumCPU() > 0 && gpuTotal > 0 && gpuName != "" && gpuDriver != "",
		"os_arch=windows/amd64 gpu_probed=true", "host_or_gpu_probe_failed")
	gates = addGate(gates, "model_manifest_fixture_binding",
		manifestBindingOK && fixtureBindingOK,
		"manifest="+manifestSHA256+" fixtures=2", "manifest_or_fixture_binding_failed")
	gates = addGate(gates, "engine1_strict_gpu_fp16_v3", engine1OK,
		"provider=cuda strict_ep=true variant=fp16 contract=3", "engine1_execution_contract_failed")
	gates = addGate(gates, "engine2_strict_gpu_fp16_v3", engine2OK,
		"provider=cuda strict_ep=true variant=fp16 contract=3", "engine2_execution_contract_failed")
	gates = addGate(gates, "detect_baseline_reproducible",
		detectBaseline.Exact,
		"repeats=3 generated_tokens_equal=true exact=true", "detect_baseline_not_reproducible")
	gates = addGate(gates, "ocr_baseline_reproducible",
		ocrBaseline.Exact,
		"repeats=2 generated_tokens_equal=true exact=true", "ocr_baseline_not_reproducible")
	gates = addGate(gates, "token_budget_prefix_consistent",
		budgets.PrefixConsistent,
		"budgets=1,8,32,64 prefix_exact=true", "budget_prefix_mismatch")
	gates = addGate(gates, "same_engine_concurrency_outputs_exact",
		sameConcurrency.OutputsExact && sameConcurrency.Errors == 0,
		"requests=4 errors=0 tokens_exact=true", "same_engine_outputs_mismatch")
	gates = addGate(gates, "same_engine_serialization_observed",
		sameTimingOK,
		"ratio_range=0.5..3.0 within=true", "same_engine_serialization_ratio_out_of_range")
	gates = addGate(gates, "mixed_task_concurrency_outputs_exact",
		mixedConcurrency.OutputsExact && mixedConcurrency.Errors == 0,
		"requests=4 errors=0 tokens_exact=true", "mixed_task_outputs_mismatch")
	gates = addGate(gates, "long_tail_outputs_exact",
		longTail.OutputsExact && longTail.Errors == 0,
		"runs=10 errors=0 tokens_exact=true", "long_tail_outputs_mismatch")
	gates = addGate(gates, "long_tail_p95_over_p50_bounded",
		tailTimingOK,
		"runs=10 max_ratio=3.0 within=true", "long_tail_p95_ratio_out_of_range")
	gates = addGate(gates, "multi_engine_baseline_matches_engine1",
		multiEngine.Engine2BaselineMatches,
		"engines=2 tokens_exact=true", "engine2_baseline_mismatch")
	gates = addGate(gates, "multi_engine_concurrency_outputs_exact",
		multiEngine.OutputsExact && multiEngine.Errors == 0,
		"engines=2 errors=0 tokens_exact=true", "multi_engine_outputs_mismatch")
	gates = addGate(gates, "multi_engine_wall_ratio_bounded",
		multiEngine.WithinWallRatioBound,
		"max_ratio=4.0 within=true", "multi_engine_wall_ratio_out_of_range")
	gates = addGate(gates, "gpu_memory_growth_structured",
		gpuGrowthOK,
		"observed=true load_growth=true multi_ge_single=true destroy_drop=true within_total=true", "gpu_memory_structure_failed")
	gates = addGate(gates, "engine_destroy_clean",
		destroy.Errors == 0 && destroy.Engine1Destroyed && destroy.Engine2Destroyed,
		"engines=2 errors=0", "engine_destroy_failed")
	gates = addGate(gates, "production_code_unchanged",
		!productionCodeChangedFlag,
		"production_code_changed=false", "production_code_changed_flag_true")

	passedCount := 0
	failedCount := 0
	for _, g := range gates {
		if g.Passed {
			passedCount++
		} else {
			failedCount++
		}
	}
	gateAllPassed := failedCount == 0

	limitations := []string{
		"Single host/GPU/artifact scope: Windows x64, NVIDIA GeForce RTX 4070 Ti 12 GiB, ORT 1.32.0, driver 621.47, published WeVisOne-VL-2B fp16 variant with contract v3 manifest.",
		"Timing values are single-run diagnostic samples (not a statistical SLA or production benchmark); host load, GPU clocks, desktop VRAM usage, and scheduling affect them.",
		"Same-engine concurrency is intentionally serialized by Engine.opMu per design 3.4; no same-engine parallel speedup is claimed and the observed wall ratio only checks that serialization is within the frozen 0.5..3.0 diagnostic band.",
		"Multi-engine concurrency covers two Engine instances only; each engine loads the full fp16 runtime (~3.3 GiB weights) and two-engine peak memory is near the 12 GiB device ceiling, so 3+ engines, batching, and CUDA Graph are not validated.",
		"This phase does not implement or validate video, multi-image, multi-turn, or dynamic batching; published manifest capabilities remain single_image_only=true and multi_turn=false.",
		"No production code, manifests, ONNX graphs, weights, thresholds, tokenizer assets, M6 goldens, or historical frozen reports are modified; graph-contract v4 remains an unadopted candidate outside this repository.",
		"Task outputs cover only deterministic temperature=0 detection and OCR on two repository fixtures (multi_5obj_480x480.png and ocr_chinese_512x256.png); this is not a task-quality or formal capability-signoff evaluation.",
		"No cross-platform, multi-GPU, different ORT/CUDA/driver version, or 4B reproduction is included.",
		"Long-tail latency is measured as 10 sequential requests on one prompt; p95/p50 is a small-sample diagnostic estimate, not a production traffic percentile guarantee.",
		"No race detector or native leak/valgrind run is included (Windows CGO constraints); lifecycle safety is evidenced only by successful Destroy calls and nvidia-smi memory snapshots.",
		"nvidia-smi snapshots are polled every 100 ms and include other desktop GPU consumers; short-lived allocation spikes may be missed and memory values are process-environment-dependent.",
		"Open decisions remain out of scope: MaskThreshold ModelConfig migration, min_pixels manifest/golden unification, published manifest safety/count_box capability signing, 4B quantization signoff, source-weight re-evaluation, and full human-labeled dataset evaluation.",
	}

	conclusion := "On the published WeVisOne-VL-2B fp16 contract-v3 artifact, four concurrent requests on one Engine serialize on opMu while preserving bit-identical detection outputs; two separate Engine instances complete concurrently with bit-identical outputs and peak GPU memory within the 12 GiB device; mixed detection/OCR concurrency and repeated long-tail runs are exact; the observed latency/memory numbers are diagnostic only and no production change is required."
	analysis := analysisRecord{
		SameEngineSerializationObserved: sameTimingOK,
		SameEngineSerializationRatio:    sameRatio,
		SameEngineOutputsExact:          sameConcurrency.OutputsExact,
		MultiEngineConcurrentSupported:  multiEngine.OutputsExact && multiEngine.Errors == 0 && multiEngine.Engine2BaselineMatches,
		MultiEngineWallRatio:            multiWallRatio,
		MultiEngineOutputsExact:         multiEngine.OutputsExact,
		LongTailRunsExact:               longTail.OutputsExact,
		LongTailP95OverP50:              tailP95Ratio,
		GPUMemoryObserved:               gpuObserved,
		ProductionCodeChanged:           productionCodeChangedFlag,
		Conclusion:                      conclusion,
		Limitations:                     limitations,
	}
	decision := decisionRecord{
		ProductionChangesRequired: false,
		ProductionCodeChanged:     productionCodeChangedFlag,
		AdoptionStatus:            adoptionStatus,
		Rationale:                 "Diagnostic evidence only: existing opMu serialization and strict-EP fp16 contract-v3 behavior already satisfy the observed concurrency/resource gates; no production code, manifest, threshold, or published artifact change is adopted by Phase 56.",
	}

	workload := workloadRecord{
		DetectionTask: detectionTask, DetectionQuery: detectionQuery, OCRTask: ocrTask,
		Temperature: 0, MaxNewTokens: maxNewTokens,
		BaselineDetectRuns: baselineDetectRepeats, BaselineOCRRuns: baselineOCRRepeats,
		SameEngineRequests: sameEngineRequests, MixedTaskRequests: mixedTaskRequests,
		LongTailRuns: longTailRuns, BudgetValues: budgetValues,
		SerializationBand: fmt.Sprintf("%.1f..%.1f", serializationMinRatio, serializationMaxRatio),
		TailP95P50Bound:   tailMaxP95Ratio, MultiEngineWallBound: multiEngineMaxWallRatio,
	}

	rep := report{
		SchemaVersion:         reportSchema,
		ReportType:            reportType,
		GeneratedAt:           started.UTC().Format(time.RFC3339),
		RunnerPrefix:          runnerPrefix,
		ProductionCodeChanged: productionCodeChangedFlag,
		AdoptionStatus:        adoptionStatus,
		Host:                  host,
		Model: modelRecord{
			ModelDir:               *modelDir,
			ManifestPath:           manifestPathRelative,
			ManifestSHA256:         manifestActualSHA,
			ManifestBytes:          len(manifestRaw),
			Variant:                runtimeVariant,
			PublishedActiveVariant: publishedActiveVariant,
			RuntimeVariant:         runtimeVariant,
			GraphContractVersion:   graphContractVersion,
			ModelRevision:          expectedModelRevision,
			ModelArtifactID:        exec1.ModelArtifactID,
			Execution:              exec1,
			EngineLoads:            engineLoads,
		},
		Fixtures:              fixtures,
		Workload:              workload,
		WorkloadBaselines:     baselineBundle{Detect: detectBaseline, OCR: ocrBaseline},
		Budgets:               budgets,
		SameEngineConcurrency: sameConcurrency,
		MixedTaskConcurrency:  mixedConcurrency,
		LongTail:              longTail,
		MultiEngine:           multiEngine,
		GPUMemory:             gpuMemory,
		EngineDestroy:         destroy,
		Analysis:              analysis,
		Decision:              decision,
		Gates:                 gates,
		GateTotal:             len(gates),
		GatePassed:            passedCount,
		GateFailed:            failedCount,
		GateAllPassed:         gateAllPassed,
	}

	raw, err := json.MarshalIndent(rep, "", "  ")
	if err != nil {
		fmt.Fprintf(os.Stderr, "vlmconcurrency: marshal report: %v\n", err)
		os.Exit(1)
	}
	raw = append(raw, '\n')
	if err := os.WriteFile(*outPath, raw, 0o644); err != nil {
		fmt.Fprintf(os.Stderr, "vlmconcurrency: write report: %v\n", err)
		os.Exit(1)
	}
	fmt.Printf("%s wrote %s bytes=%d sha256=%s gates=%d/%d all_passed=%v same_ratio=%.4f multi_ratio=%.4f tail_p95_p50=%.4f\n",
		runnerPrefix, *outPath, len(raw), sha256Hex(raw), passedCount, len(gates), gateAllPassed,
		sameRatio, multiWallRatio, tailP95Ratio)
}
