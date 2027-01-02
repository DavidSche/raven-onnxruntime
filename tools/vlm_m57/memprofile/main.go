// Command vlm4bmemprofile runs the Phase 57 Qwen3-VL-4B graph-contract-v4
// GPU memory decomposition probe on one Windows/CUDA host.
//
// The parent process spawns one fresh child subprocess per probe so that no
// ORT session, CUDA context, or allocator state leaks between measurements.
// Four isolated session probes (vision, CPU embed, decoder, combined
// vision+decoder) decompose the production engine's load footprint, and one
// production qwen3vl.New child plus five production Chat children (one short
// context and a 32/64/128/256 chunk sweep at repeat=2000) quantify the
// long-context working set. Every child writes a strict JSON result; the
// parent samples whole-device nvidia-smi memory.used at 100 ms and writes one
// frozen report.
package main

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"image"
	_ "image/png"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/DavidSche/raven-onnxruntime/ort"
	"github.com/DavidSche/raven-onnxruntime/vision/qwen3vl"
	"github.com/DavidSche/raven-onnxruntime/vision/vlm"
)

const (
	runnerPrefix = "vlm4bmemprofile:"
	reportSchema = "m57-qwen3vl-4b-v4-memory-profile-v1"
	reportType   = "vlm_m57_qwen3vl_4b_v4_memory_profile"

	publishedManifestRelative = "models/vlm/qwen3-vl-4b-onnx/manifest.json"
	publishedManifestSHA      = "5d71b0191a5333f1ddebdee2f28aa631abf7ce353706dd0ac662e4ab58f3d782"
	publishedManifestBytes    = 14984
	publishedDecoderSHA       = "fbeaa4a7fa493fea9c58c89c814fa1c07345288b3541726da43864d1905f636e"
	publishedDecoderBytes     = 765660
	candidateModelDir         = "../_vlm_m47/4b-v4"
	candidateManifestSHA      = "e69b79bc434e4bc3ae89a5e397d41d8c6eaa279ff8247d05d24b2e800d29d353"
	candidateManifestBytes    = 14984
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
	graphContractPublished    = "3"
	graphContractCandidate    = "4"
	fixturePath               = "tools/vlm_m39/qwen3vl4bprofile/fixtures/small_96x64.png"
	fixtureSHA                = "c5d4fa12c6cbdd8d6b005c2d1cce889ff589decfe3979760a34de2c5106beb3e"
	fixtureBytes              = 18564
	fixtureWidth              = 96
	fixtureHeight             = 64
	ortVersionExpected        = "1.32.0"
	gpuTotalMiBExpected       = 12282
	gpuSampleIntervalMS       = 100
	longPrefix                = "benchmark context token "
	longSuffix                = "What is in this image?"
	basePromptTokens          = 86
	repeatStepTokens          = 3
	imageTokensExpected       = 70
	shortRepeat               = 200
	shortChunk                = 256
	longRepeat                = 2000
	longPromptTokens          = 6086
	maxNewTokensExpected      = 2
	kernelLayers              = 36
	kvHeads                   = 8
	headDim                   = 128
	bytesPerFP16              = 2
	adoptionStatus            = "memory_profile_evidence_only_not_adopted"
	productionCodeChangedFlag = false
	shortTokenSHA             = "6d22c74381bd2e1dd87a3529659c6f7be6bcec05aa5cf7f347fcb95965eb18d6"
	longTokenSHA              = "1abe344f3d8178e6bd96f42183440592dfb7f90084aa6c3f1dbd0da069ccd0e6"
	childTimeout              = 15 * time.Minute
	commonOptionList          = "intra_op_threads=1,inter_op_threads=1,execution_mode=sequential,graph_optimization_level=all,memory_pattern=false,cpu_memory_arena=false,use_device_allocator_for_initializers=1"
)

var longChunks = []int{32, 64, 128, 256}

var (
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

type engineConfigRecord struct {
	Variant            string `json:"variant"`
	Policy             string `json:"policy"`
	PrefillChunkTokens int    `json:"prefill_chunk_tokens"`
	MaxNewTokens       int    `json:"max_new_tokens"`
	MaxTextLen         int    `json:"max_text_len"`
	EmbedOnGPU         bool   `json:"embed_on_gpu"`
	SystemPrompt       string `json:"system_prompt"`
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

type conversionRecord struct {
	Schema                  string `json:"schema"`
	Variant                 string `json:"variant"`
	GraphContractVersionIn  int    `json:"graph_contract_version_in"`
	GraphContractVersionOut int    `json:"graph_contract_version_out"`
	SourceManifestSHA256    string `json:"source_manifest_sha256"`
	SourceManifestBytes     int    `json:"source_manifest_bytes"`
	OutputManifestSHA256    string `json:"output_manifest_sha256"`
	OutputManifestBytes     int    `json:"output_manifest_bytes"`
	SourceDecoderSHA256     string `json:"source_decoder_sha256"`
	SourceDecoderBytes      int    `json:"source_decoder_bytes"`
	OutputDecoderSHA256     string `json:"output_decoder_sha256"`
	OutputDecoderBytes      int    `json:"output_decoder_bytes"`
	DecoderDataSHA256       string `json:"decoder_data_sha256"`
	DecoderDataBytes        int    `json:"decoder_data_bytes"`
	OutputScatterNDNodes    int    `json:"output_scatternd_nodes"`
}

type manifestCheck struct {
	VLM struct {
		ModelFamily          string `json:"model_family"`
		ModelRevision        string `json:"model_revision"`
		WeightsSHA256        string `json:"weights_sha256"`
		GraphContractVersion int    `json:"graph_contract_version"`
		Quantization         struct {
			ActiveVariant string `json:"active_variant"`
		} `json:"quantization"`
	} `json:"vlm"`
}

type childResult struct {
	Session *sessionChildResult `json:"session,omitempty"`
	Engine  *engineChildResult  `json:"engine,omitempty"`
	Memory  *memoryChildResult  `json:"memory,omitempty"`
}

type sessionChildResult struct {
	Scenario       string        `json:"scenario"`
	Success        bool          `json:"success"`
	Error          string        `json:"error"`
	ORTVersion     string        `json:"ort_version"`
	ChildStartMiB  int           `json:"child_start_mib"`
	Sessions       []sessionLoad `json:"sessions"`
	AfterLoadMiB   int           `json:"after_load_mib"`
	DestroyMS      float64       `json:"destroy_ms"`
	PostDestroyMiB int           `json:"post_destroy_mib"`
}

type engineChildResult struct {
	Success        bool            `json:"success"`
	Error          string          `json:"error"`
	ORTVersion     string          `json:"ort_version"`
	ChildStartMiB  int             `json:"child_start_mib"`
	InitMS         float64         `json:"init_ms"`
	AfterLoadMiB   int             `json:"after_load_mib"`
	DestroyMS      float64         `json:"destroy_ms"`
	PostDestroyMiB int             `json:"post_destroy_mib"`
	Execution      executionRecord `json:"execution"`
}

type memoryChildResult struct {
	ID                 string          `json:"id"`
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
	DestroyMS          float64         `json:"destroy_ms"`
	PostDestroyMiB     int             `json:"post_destroy_mib"`
	Execution          executionRecord `json:"execution"`
}

type gpuMemorySample struct {
	Sampler       string
	IntervalMS    int
	Samples       int
	IdleBeforeMiB int
	PeakMiB       int
	PostMiB       int
	SamplerError  string
}

func main() {
	ortLib := flag.String("ort-lib", "", "path to onnxruntime.dll")
	model4B := flag.String("model-4b", "models/vlm/qwen3-vl-4b-onnx", "published 4B model directory (bound read-only)")
	candidate4B := flag.String("candidate-4b", candidateModelDir, "repository-external candidate 4B v4 model directory")
	record4B := flag.String("record-4b", "../_vlm_m47/4b-record.json", "repository-external 4B v4 conversion record")
	fixture := flag.String("fixture", fixturePath, "96x64 PNG fixture for memory cases")
	outPath := flag.String("out", "", "frozen report output path")
	workDir := flag.String("work-dir", "", "optional temporary child result directory")
	childScenario := flag.String("child-scenario", "", "internal child scenario")
	childModel := flag.String("child-model", "", "internal child model directory")
	childORTLib := flag.String("child-ort-lib", "", "internal child ORT DLL")
	childFixture := flag.String("child-fixture", "", "internal child fixture")
	childOut := flag.String("child-out", "", "internal child output JSON")
	childCaseID := flag.String("child-case-id", "", "internal child memory case ID")
	childRepeat := flag.Int("child-repeat", 0, "internal child prompt repeat")
	childChunk := flag.Int("child-chunk", 0, "internal child prefill chunk")
	childMaxNew := flag.Int("child-max-new", 0, "internal child max new tokens")
	flag.Parse()

	if *childScenario != "" {
		if err := runChildMain(*childScenario, *childModel, *childORTLib, *childFixture, *childOut, *childCaseID, *childRepeat, *childChunk, *childMaxNew); err != nil {
			fmt.Fprintf(os.Stderr, runnerPrefix+" child %s: %v\n", *childScenario, err)
			os.Exit(1)
		}
		return
	}

	if *ortLib == "" || *outPath == "" {
		fatal("required flags -ort-lib and -out")
	}
	if err := runParent(*ortLib, *model4B, *candidate4B, *record4B, *fixture, *outPath, *workDir); err != nil {
		fatal("%v", err)
	}
}

func fatal(format string, args ...any) {
	fmt.Fprintf(os.Stderr, runnerPrefix+" "+format+"\n", args...)
	os.Exit(2)
}

func round6(v float64) float64 {
	return math.Round(v*1e6) / 1e6
}

func sha256HexBytes(b []byte) string {
	s := sha256.Sum256(b)
	return hex.EncodeToString(s[:])
}

func sha256File(path string) (string, int, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return "", 0, err
	}
	return sha256HexBytes(raw), len(raw), nil
}

func fileSize(path string) (int, error) {
	st, err := os.Stat(path)
	if err != nil {
		return 0, err
	}
	return int(st.Size()), nil
}

func normalizePath(p string) string {
	return filepath.ToSlash(filepath.Clean(p))
}

func intsSHA256(ids []int) string {
	if len(ids) == 0 {
		return sha256HexBytes(nil)
	}
	b := make([]byte, len(ids)*4)
	for i, v := range ids {
		binary.LittleEndian.PutUint32(b[i*4:], uint32(int32(v)))
	}
	return sha256HexBytes(b)
}

func queryGPUUsedMiB() (int, error) {
	cmd := exec.Command("nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits")
	out, err := cmd.Output()
	if err != nil {
		return 0, err
	}
	lines := strings.Split(strings.TrimSpace(string(out)), "\n")
	if len(lines) == 0 {
		return 0, errors.New("nvidia-smi returned no lines")
	}
	first := strings.TrimSpace(strings.Split(lines[0], ",")[0])
	first = strings.TrimSpace(strings.TrimSuffix(first, "MiB"))
	v, err := strconv.Atoi(first)
	if err != nil {
		return 0, fmt.Errorf("parse nvidia-smi output %q: %w", first, err)
	}
	return v, nil
}

func sampleGPUForCommand(cmd *exec.Cmd) (gpuMemorySample, error) {
	sample := gpuMemorySample{Sampler: "nvidia-smi memory.used", IntervalMS: gpuSampleIntervalMS}
	idle, err := queryGPUUsedMiB()
	if err != nil {
		sample.SamplerError = err.Error()
		return sample, err
	}
	sample.IdleBeforeMiB = idle
	sample.PeakMiB = idle
	if err := cmd.Start(); err != nil {
		return sample, err
	}
	done := make(chan struct{})
	var wg sync.WaitGroup
	var mu sync.Mutex
	var sampleErr string
	wg.Add(1)
	go func() {
		defer wg.Done()
		ticker := time.NewTicker(time.Duration(gpuSampleIntervalMS) * time.Millisecond)
		defer ticker.Stop()
		for {
			select {
			case <-done:
				return
			case <-ticker.C:
				v, qerr := queryGPUUsedMiB()
				if qerr != nil {
					mu.Lock()
					sampleErr = qerr.Error()
					mu.Unlock()
					continue
				}
				mu.Lock()
				sample.Samples++
				if v > sample.PeakMiB {
					sample.PeakMiB = v
				}
				mu.Unlock()
			}
		}
	}()
	waitErr := cmd.Wait()
	close(done)
	wg.Wait()
	if post, err := queryGPUUsedMiB(); err == nil {
		sample.PostMiB = post
		if post > sample.PeakMiB {
			sample.PeakMiB = post
		}
	} else {
		mu.Lock()
		sampleErr = err.Error()
		mu.Unlock()
	}
	mu.Lock()
	sample.SamplerError = sampleErr
	mu.Unlock()
	return sample, waitErr
}

func collectHostInfo() (hostRecord, error) {
	out, err := exec.Command("nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader,nounits").Output()
	if err != nil {
		return hostRecord{}, fmt.Errorf("nvidia-smi host probe: %w", err)
	}
	line := strings.TrimSpace(strings.Split(string(out), "\n")[0])
	parts := strings.Split(line, ",")
	if len(parts) < 3 {
		return hostRecord{}, fmt.Errorf("unexpected nvidia-smi host line %q", line)
	}
	total, err := strconv.Atoi(strings.TrimSpace(parts[1]))
	if err != nil {
		return hostRecord{}, fmt.Errorf("parse gpu total %q: %w", parts[1], err)
	}
	smiPath, err := exec.LookPath("nvidia-smi")
	if err != nil {
		smiPath = "nvidia-smi"
	}
	return hostRecord{
		OS: runtime.GOOS, Arch: runtime.GOARCH, GoVersion: runtime.Version(), NumCPU: runtime.NumCPU(),
		GPUName: strings.TrimSpace(parts[0]), GPUDriver: strings.TrimSpace(parts[2]), GPUTotalMiB: total,
		NvidiaSMIPath: smiPath,
	}, nil
}

func verifyArtifacts(model4B, candidate4B, record4B, fixture string) (publishedArtifactRecord, candidateArtifactRecord, fixtureRecord, error) {
	pubManifestPath := filepath.Join(model4B, "manifest.json")
	pubSHA, pubBytes, err := sha256File(pubManifestPath)
	if err != nil {
		return publishedArtifactRecord{}, candidateArtifactRecord{}, fixtureRecord{}, fmt.Errorf("read published manifest: %w", err)
	}
	if pubSHA != publishedManifestSHA || pubBytes != publishedManifestBytes {
		return publishedArtifactRecord{}, candidateArtifactRecord{}, fixtureRecord{}, fmt.Errorf("published manifest mismatch sha=%s bytes=%d", pubSHA, pubBytes)
	}
	pubRaw, _ := os.ReadFile(pubManifestPath)
	var pubMan manifestCheck
	if err := json.Unmarshal(pubRaw, &pubMan); err != nil {
		return publishedArtifactRecord{}, candidateArtifactRecord{}, fixtureRecord{}, fmt.Errorf("parse published manifest: %w", err)
	}
	if pubMan.VLM.GraphContractVersion != 3 || pubMan.VLM.Quantization.ActiveVariant != "fp16" || pubMan.VLM.WeightsSHA256 != weightsSHA || pubMan.VLM.ModelRevision != modelRevision || pubMan.VLM.ModelFamily != modelFamily {
		return publishedArtifactRecord{}, candidateArtifactRecord{}, fixtureRecord{}, errors.New("published manifest content mismatch")
	}
	pubDecoderSHA, pubDecoderBytes, err := sha256File(filepath.Join(model4B, "fp16", "decoder.onnx"))
	if err != nil {
		return publishedArtifactRecord{}, candidateArtifactRecord{}, fixtureRecord{}, fmt.Errorf("read published decoder: %w", err)
	}
	if pubDecoderSHA != publishedDecoderSHA || pubDecoderBytes != publishedDecoderBytes {
		return publishedArtifactRecord{}, candidateArtifactRecord{}, fixtureRecord{}, fmt.Errorf("published decoder mismatch sha=%s bytes=%d", pubDecoderSHA, pubDecoderBytes)
	}
	pubDataBytes, err := fileSize(filepath.Join(model4B, "fp16", "decoder.onnx.data"))
	if err != nil || pubDataBytes != decoderDataBytes {
		return publishedArtifactRecord{}, candidateArtifactRecord{}, fixtureRecord{}, fmt.Errorf("published decoder data size mismatch bytes=%d err=%v", pubDataBytes, err)
	}

	candManifestPath := filepath.Join(candidate4B, "manifest.json")
	candSHA, candBytes, err := sha256File(candManifestPath)
	if err != nil {
		return publishedArtifactRecord{}, candidateArtifactRecord{}, fixtureRecord{}, fmt.Errorf("read candidate manifest: %w", err)
	}
	if candSHA != candidateManifestSHA || candBytes != candidateManifestBytes {
		return publishedArtifactRecord{}, candidateArtifactRecord{}, fixtureRecord{}, fmt.Errorf("candidate manifest mismatch sha=%s bytes=%d", candSHA, candBytes)
	}
	candRaw, _ := os.ReadFile(candManifestPath)
	var candMan manifestCheck
	if err := json.Unmarshal(candRaw, &candMan); err != nil {
		return publishedArtifactRecord{}, candidateArtifactRecord{}, fixtureRecord{}, fmt.Errorf("parse candidate manifest: %w", err)
	}
	if candMan.VLM.GraphContractVersion != 4 || candMan.VLM.Quantization.ActiveVariant != "fp16" || candMan.VLM.WeightsSHA256 != weightsSHA || candMan.VLM.ModelRevision != modelRevision || candMan.VLM.ModelFamily != modelFamily {
		return publishedArtifactRecord{}, candidateArtifactRecord{}, fixtureRecord{}, errors.New("candidate manifest content mismatch")
	}
	recSHA, recBytes, err := sha256File(record4B)
	if err != nil {
		return publishedArtifactRecord{}, candidateArtifactRecord{}, fixtureRecord{}, fmt.Errorf("read conversion record: %w", err)
	}
	if recSHA != candidateRecordSHA || recBytes != candidateRecordBytes {
		return publishedArtifactRecord{}, candidateArtifactRecord{}, fixtureRecord{}, fmt.Errorf("conversion record mismatch sha=%s bytes=%d", recSHA, recBytes)
	}
	recRaw, _ := os.ReadFile(record4B)
	var rec conversionRecord
	if err := json.Unmarshal(recRaw, &rec); err != nil {
		return publishedArtifactRecord{}, candidateArtifactRecord{}, fixtureRecord{}, fmt.Errorf("parse conversion record: %w", err)
	}
	if rec.Schema != "m47-dynamic-kv-graph-conversion-v1" || rec.Variant != "fp16" ||
		rec.GraphContractVersionIn != 3 || rec.GraphContractVersionOut != 4 ||
		rec.SourceManifestSHA256 != publishedManifestSHA || rec.SourceManifestBytes != publishedManifestBytes ||
		rec.OutputManifestSHA256 != candidateManifestSHA || rec.OutputManifestBytes != candidateManifestBytes ||
		rec.SourceDecoderSHA256 != publishedDecoderSHA || rec.SourceDecoderBytes != publishedDecoderBytes ||
		rec.OutputDecoderSHA256 != candidateDecoderSHA || rec.OutputDecoderBytes != candidateDecoderBytes ||
		rec.DecoderDataSHA256 != decoderDataSHA || rec.DecoderDataBytes != decoderDataBytes ||
		rec.OutputScatterNDNodes != 0 {
		return publishedArtifactRecord{}, candidateArtifactRecord{}, fixtureRecord{}, errors.New("conversion record does not bind published and candidate artifacts")
	}
	candDecoderSHA, candDecoderBytes, err := sha256File(filepath.Join(candidate4B, "fp16", "decoder.onnx"))
	if err != nil || candDecoderSHA != candidateDecoderSHA || candDecoderBytes != candidateDecoderBytes {
		return publishedArtifactRecord{}, candidateArtifactRecord{}, fixtureRecord{}, fmt.Errorf("candidate decoder mismatch sha=%s bytes=%d err=%v", candDecoderSHA, candDecoderBytes, err)
	}
	dataBytes, err := fileSize(filepath.Join(candidate4B, "fp16", "decoder.onnx.data"))
	if err != nil || dataBytes != decoderDataBytes {
		return publishedArtifactRecord{}, candidateArtifactRecord{}, fixtureRecord{}, fmt.Errorf("candidate decoder data size mismatch bytes=%d err=%v", dataBytes, err)
	}
	visionBytes, err := fileSize(filepath.Join(candidate4B, "fp16", "vision.onnx.data"))
	if err != nil || visionBytes != visionDataBytes {
		return publishedArtifactRecord{}, candidateArtifactRecord{}, fixtureRecord{}, fmt.Errorf("candidate vision data size mismatch bytes=%d err=%v", visionBytes, err)
	}
	embedBytes, err := fileSize(filepath.Join(candidate4B, "fp16", "embed_tokens.onnx.data"))
	if err != nil || embedBytes != embedDataBytes {
		return publishedArtifactRecord{}, candidateArtifactRecord{}, fixtureRecord{}, fmt.Errorf("candidate embed data size mismatch bytes=%d err=%v", embedBytes, err)
	}
	fixSHA, fixBytes, err := sha256File(fixture)
	if err != nil {
		return publishedArtifactRecord{}, candidateArtifactRecord{}, fixtureRecord{}, fmt.Errorf("read fixture: %w", err)
	}
	if fixSHA != fixtureSHA || fixBytes != fixtureBytes {
		return publishedArtifactRecord{}, candidateArtifactRecord{}, fixtureRecord{}, fmt.Errorf("fixture mismatch sha=%s bytes=%d", fixSHA, fixBytes)
	}
	fixRaw, _ := os.ReadFile(fixture)
	cfg, _, err := image.DecodeConfig(bytes.NewReader(fixRaw))
	if err != nil {
		return publishedArtifactRecord{}, candidateArtifactRecord{}, fixtureRecord{}, fmt.Errorf("decode fixture config: %w", err)
	}
	if cfg.Width != fixtureWidth || cfg.Height != fixtureHeight {
		return publishedArtifactRecord{}, candidateArtifactRecord{}, fixtureRecord{}, fmt.Errorf("fixture dims=%dx%d want %dx%d", cfg.Width, cfg.Height, fixtureWidth, fixtureHeight)
	}

	return publishedArtifactRecord{
			ModelDir: normalizePath(model4B), ManifestPath: normalizePath(pubManifestPath), ManifestSHA256: pubSHA, ManifestBytes: pubBytes,
			ActiveVariant: "fp16", GraphContractVersion: graphContractPublished, WeightsSHA256: weightsSHA,
			DecoderSHA256: pubDecoderSHA, DecoderBytes: pubDecoderBytes, DecoderDataSHA256: decoderDataSHA, DecoderDataBytes: pubDataBytes,
		}, candidateArtifactRecord{
			ModelDir: normalizePath(candidate4B), ManifestPath: normalizePath(candManifestPath), ManifestSHA256: candSHA, ManifestBytes: candBytes,
			RecordPath: normalizePath(record4B), RecordSHA256: recSHA, RecordBytes: recBytes,
			SourceManifestSHA256: rec.SourceManifestSHA256, SourceManifestBytes: rec.SourceManifestBytes,
			GraphContractVersionIn: rec.GraphContractVersionIn, GraphContractVersionOut: rec.GraphContractVersionOut,
			ActiveVariant: "fp16", Variant: rec.Variant, WeightsSHA256: weightsSHA,
			DecoderSHA256: candDecoderSHA, DecoderBytes: candDecoderBytes,
			DecoderDataSHA256: rec.DecoderDataSHA256, DecoderDataBytes: dataBytes,
			VisionDataBytes: visionBytes, EmbedDataBytes: embedBytes,
			PublishedDecoderSHA256: pubDecoderSHA, PublishedDecoderBytes: pubDecoderBytes,
		}, fixtureRecord{
			ID: "small_96x64", Path: normalizePath(fixture), SHA256: fixSHA, Bytes: fixBytes, Width: cfg.Width, Height: cfg.Height,
		}, nil
}

func probeFromSample(s gpuMemorySample, childStart int, checkpoints ...int) probeGpuRecord {
	peak := s.PeakMiB
	if childStart > peak {
		peak = childStart
	}
	for _, v := range checkpoints {
		if v > peak {
			peak = v
		}
	}
	return probeGpuRecord{
		Sampler: s.Sampler, IntervalMS: s.IntervalMS, Samples: s.Samples, IdleBeforeMiB: s.IdleBeforeMiB,
		ChildStartMiB: childStart, SampledPeakMiB: s.PeakMiB, PeakMiB: peak, PostExitMiB: s.PostMiB, SamplerError: s.SamplerError,
	}
}

func runParent(ortLib, model4B, candidate4B, record4B, fixture, outPath, workDir string) error {
	started := time.Now()
	host, err := collectHostInfo()
	if err != nil {
		return err
	}
	if host.OS != "windows" || host.Arch != "amd64" || host.GPUTotalMiB != gpuTotalMiBExpected {
		return fmt.Errorf("unexpected host %s/%s gpu_total=%d", host.OS, host.Arch, host.GPUTotalMiB)
	}
	pub, cand, fixtureRec, err := verifyArtifacts(model4B, candidate4B, record4B, fixture)
	if err != nil {
		return err
	}
	exe, err := os.Executable()
	if err != nil {
		return fmt.Errorf("os.Executable: %w", err)
	}
	if workDir == "" {
		workDir, err = os.MkdirTemp("", "vlm57-work-*")
		if err != nil {
			return fmt.Errorf("create work dir: %w", err)
		}
		defer func() { _ = os.RemoveAll(workDir) }()
	}
	if err := os.MkdirAll(workDir, 0o755); err != nil {
		return fmt.Errorf("work dir: %w", err)
	}

	runChild := func(scenario, modelDir string, extra ...string) ([]byte, gpuMemorySample, string, error) {
		outFile := filepath.Join(workDir, scenario+".json")
		args := []string{"-child-scenario", scenario, "-child-model", modelDir, "-child-ort-lib", ortLib, "-child-fixture", fixture, "-child-out", outFile}
		args = append(args, extra...)
		ctx, cancel := context.WithTimeout(context.Background(), childTimeout)
		defer cancel()
		cmd := exec.CommandContext(ctx, exe, args...)
		var log bytes.Buffer
		cmd.Stdout = &log
		cmd.Stderr = &log
		probe, waitErr := sampleGPUForCommand(cmd)
		raw, readErr := os.ReadFile(outFile)
		if readErr != nil {
			return nil, probe, log.String(), fmt.Errorf("read child result %s: %w (wait=%v log=%s)", scenario, readErr, waitErr, tailString(log.String(), 1200))
		}
		if waitErr != nil && len(raw) == 0 {
			return nil, probe, log.String(), fmt.Errorf("child %s wait: %w log=%s", scenario, waitErr, tailString(log.String(), 1200))
		}
		return raw, probe, log.String(), nil
	}

	scenariosSpec := []struct {
		id, desc string
	}{
		{"session_vision", "isolated candidate contract-v4 fp16 vision.onnx strict CUDA session load"},
		{"session_embed_cpu", "isolated candidate contract-v4 fp16 embed_tokens.onnx CPU session load (default EmbedOnGPU=false)"},
		{"session_decoder", "isolated candidate contract-v4 fp16 decoder.onnx certified CUDA session load (disable_prepacking + EP graph record + profiling)"},
		{"session_combined", "isolated candidate contract-v4 fp16 vision.onnx then decoder.onnx in one ORT engine"},
	}
	sessionScenarios := make([]sessionScenarioRecord, 0, len(scenariosSpec))
	for _, spec := range scenariosSpec {
		raw, probe, logText, err := runChild(spec.id, candidate4B)
		if err != nil {
			return err
		}
		var wrapper childResult
		if err := json.Unmarshal(raw, &wrapper); err != nil || wrapper.Session == nil {
			return fmt.Errorf("decode %s child result: err=%v nil=%v log=%s", spec.id, err, wrapper.Session == nil, tailString(logText, 800))
		}
		child := *wrapper.Session
		sessionScenarios = append(sessionScenarios, sessionScenarioRecord{
			ID: spec.id, Description: spec.desc, Success: child.Success, Error: child.Error, ORTVersion: child.ORTVersion,
			ChildStartMiB: child.ChildStartMiB, Sessions: child.Sessions, AfterLoadMiB: child.AfterLoadMiB,
			DestroyMS: child.DestroyMS, PostDestroyMiB: child.PostDestroyMiB,
			GPU: probeFromSample(probe, child.ChildStartMiB, child.AfterLoadMiB, child.PostDestroyMiB),
		})
	}

	raw, probe, logText, err := runChild("engine_load", candidate4B)
	if err != nil {
		return err
	}
	var engineWrapper childResult
	if err := json.Unmarshal(raw, &engineWrapper); err != nil || engineWrapper.Engine == nil {
		return fmt.Errorf("decode engine_load child result: err=%v nil=%v log=%s", err, engineWrapper.Engine == nil, tailString(logText, 800))
	}
	engineChild := *engineWrapper.Engine
	engineLoad := engineLoadRecord{
		ID: "engine_load", Success: engineChild.Success, Error: engineChild.Error, ORTVersion: engineChild.ORTVersion,
		ChildStartMiB: engineChild.ChildStartMiB, InitMS: engineChild.InitMS, AfterLoadMiB: engineChild.AfterLoadMiB,
		DestroyMS: engineChild.DestroyMS, PostDestroyMiB: engineChild.PostDestroyMiB, Execution: engineChild.Execution,
		GPU: probeFromSample(probe, engineChild.ChildStartMiB, engineChild.AfterLoadMiB, engineChild.PostDestroyMiB),
	}
	host.ORTVersion = engineChild.ORTVersion

	memoryCases := make([]memoryCaseRecord, 0, 1+len(longChunks))
	runMemoryCase := func(kind, id string, repeat, chunk, maxNew int) error {
		raw, probe, logText, err := runChild("memory_case", candidate4B,
			"-child-case-id", id,
			"-child-repeat", strconv.Itoa(repeat),
			"-child-chunk", strconv.Itoa(chunk),
			"-child-max-new", strconv.Itoa(maxNew),
		)
		if err != nil {
			return err
		}
		var memoryWrapper childResult
		if err := json.Unmarshal(raw, &memoryWrapper); err != nil || memoryWrapper.Memory == nil {
			return fmt.Errorf("decode memory child %s: err=%v nil=%v log=%s", id, err, memoryWrapper.Memory == nil, tailString(logText, 800))
		}
		child := *memoryWrapper.Memory
		memoryCases = append(memoryCases, memoryCaseRecord{
			ID: id, Kind: kind, Success: child.Success, Error: child.Error, ORTVersion: child.ORTVersion,
			ChildStartMiB: child.ChildStartMiB, Repeat: child.Repeat, PrefillChunkTokens: child.PrefillChunkTokens,
			MaxNewTokens: child.MaxNewTokens, MaxTextLen: child.MaxTextLen, SystemPromptEmpty: child.SystemPromptEmpty,
			HashVerifyEnabled: child.HashVerifyEnabled, InitMS: child.InitMS, TotalMS: child.TotalMS,
			PrefillMS: child.PrefillMS, DecodeMS: child.DecodeMS, PromptTokens: child.PromptTokens,
			ImageTokens: child.ImageTokens, TextPromptTokens: child.TextPromptTokens, GeneratedTokens: child.GeneratedTokens,
			PrefillChunks: child.PrefillChunks, FinishReason: child.FinishReason, Tokens: child.Tokens,
			TokensSHA256: child.TokensSHA256, AfterLoadMiB: child.AfterLoadMiB, PostRunMiB: child.PostRunMiB,
			PostDestroyMiB: child.PostDestroyMiB, DestroyMS: child.DestroyMS, Execution: child.Execution,
			GPU: probeFromSample(probe, child.ChildStartMiB, child.AfterLoadMiB, child.PostRunMiB, child.PostDestroyMiB),
		})
		return nil
	}
	if err := runMemoryCase("short_context", "short_repeat200_chunk256", shortRepeat, shortChunk, maxNewTokensExpected); err != nil {
		return err
	}
	for _, chunk := range longChunks {
		id := fmt.Sprintf("long_repeat2000_chunk%d", chunk)
		if err := runMemoryCase("long_context_chunk_sweep", id, longRepeat, chunk, maxNewTokensExpected); err != nil {
			return err
		}
	}

	// Re-verify immutable bindings after all children have run.
	pubSHA2, pubBytes2, err := sha256File(filepath.Join(model4B, "manifest.json"))
	if err != nil || pubSHA2 != pub.ManifestSHA256 || pubBytes2 != pub.ManifestBytes {
		return fmt.Errorf("published manifest changed during run sha=%s bytes=%d", pubSHA2, pubBytes2)
	}
	candSHA2, candBytes2, err := sha256File(filepath.Join(candidate4B, "manifest.json"))
	if err != nil || candSHA2 != cand.ManifestSHA256 || candBytes2 != cand.ManifestBytes {
		return fmt.Errorf("candidate manifest changed during run sha=%s bytes=%d", candSHA2, candBytes2)
	}
	fixSHA2, fixBytes2, err := sha256File(fixture)
	if err != nil || fixSHA2 != fixtureRec.SHA256 || fixBytes2 != fixtureRec.Bytes {
		return fmt.Errorf("fixture changed during run sha=%s bytes=%d", fixSHA2, fixBytes2)
	}

	probeCfg := probeConfigRecord{
		GPUSampleIntervalMS:   gpuSampleIntervalMS,
		CommonSessionOptions:  append([]string(nil), commonSessionOptions...),
		StrictSessionOptions:  append([]string(nil), strictSessionOptions...),
		DecoderSessionOptions: append([]string(nil), decoderSessionOptions...),
		CommonOptionsSummary:  commonOptionList,
		HashVerifyEnabled:     true,
		EngineConfig: engineConfigRecord{
			Variant: "fp16", Policy: "require_gpu", PrefillChunkTokens: 1024, MaxNewTokens: 64,
			MaxTextLen: 8192, EmbedOnGPU: false, SystemPrompt: "",
		},
		BasePromptTokens: basePromptTokens, RepeatStepTokens: repeatStepTokens,
		ImageTokensExpected: imageTokensExpected, MaxNewTokens: maxNewTokensExpected,
		SystemPrompt: "", MaxTextLen: 8192,
		SessionProbeNote: "Isolated probes reproduce the common, strict vision, and certified decoder session options used by production (excluding post-load probe runs, mask sessions, and engine-level validation); CPU embed probe creates the same CPU session options without registering CUDA.",
	}

	idleValues := make([]int, 0, len(sessionScenarios)+1+len(memoryCases))
	allPeaks := make([]int, 0, len(sessionScenarios)+1+len(memoryCases))
	for _, s := range sessionScenarios {
		idleValues = append(idleValues, s.GPU.IdleBeforeMiB)
		allPeaks = append(allPeaks, s.GPU.PeakMiB)
	}
	idleValues = append(idleValues, engineLoad.GPU.IdleBeforeMiB)
	allPeaks = append(allPeaks, engineLoad.GPU.PeakMiB)
	for _, c := range memoryCases {
		idleValues = append(idleValues, c.GPU.IdleBeforeMiB)
		allPeaks = append(allPeaks, c.GPU.PeakMiB)
	}
	sort.Ints(idleValues)
	idleBaseline := idleValues[len(idleValues)/2]

	findScenario := func(id string) sessionScenarioRecord {
		for _, s := range sessionScenarios {
			if s.ID == id {
				return s
			}
		}
		return sessionScenarioRecord{}
	}
	visionScenario := findScenario("session_vision")
	embedScenario := findScenario("session_embed_cpu")
	decoderScenario := findScenario("session_decoder")
	combinedScenario := findScenario("session_combined")
	var shortCase, longCase memoryCaseRecord
	chunkPeaks := make([]int, 0, len(longChunks))
	chunkCaseByToken := map[int]memoryCaseRecord{}
	chunkPrefillMinMS := math.MaxFloat64
	chunkPrefillMaxMS := 0.0
	for _, c := range memoryCases {
		if c.ID == "short_repeat200_chunk256" {
			shortCase = c
		}
		if c.Kind == "long_context_chunk_sweep" {
			chunkPeaks = append(chunkPeaks, c.GPU.PeakMiB)
			chunkCaseByToken[c.PrefillChunkTokens] = c
			if c.PrefillMS > 0 && c.PrefillMS < chunkPrefillMinMS {
				chunkPrefillMinMS = c.PrefillMS
			}
			if c.PrefillMS > chunkPrefillMaxMS {
				chunkPrefillMaxMS = c.PrefillMS
			}
			if c.PrefillChunkTokens == 256 {
				longCase = c
			}
		}
	}
	sort.Ints(chunkPeaks)
	chunkPeakMin := 0
	chunkPeakMax := 0
	if len(chunkPeaks) > 0 {
		chunkPeakMin = chunkPeaks[0]
		chunkPeakMax = chunkPeaks[len(chunkPeaks)-1]
	}

	decInc := int(math.Max(0, float64(decoderScenario.AfterLoadMiB-decoderScenario.GPU.IdleBeforeMiB)))
	if decoderScenario.GPU.IdleBeforeMiB == 0 {
		decInc = int(math.Max(0, float64(decoderScenario.AfterLoadMiB-decoderScenario.ChildStartMiB)))
	}
	visInc := int(math.Max(0, float64(visionScenario.AfterLoadMiB-visionScenario.GPU.IdleBeforeMiB)))
	if visionScenario.GPU.IdleBeforeMiB == 0 {
		visInc = int(math.Max(0, float64(visionScenario.AfterLoadMiB-visionScenario.ChildStartMiB)))
	}
	embInc := int(math.Max(0, float64(embedScenario.AfterLoadMiB-embedScenario.GPU.IdleBeforeMiB)))
	if embedScenario.GPU.IdleBeforeMiB == 0 {
		embInc = int(math.Max(0, float64(embedScenario.AfterLoadMiB-embedScenario.ChildStartMiB)))
	}
	combInc := int(math.Max(0, float64(combinedScenario.AfterLoadMiB-combinedScenario.GPU.IdleBeforeMiB)))
	if combinedScenario.GPU.IdleBeforeMiB == 0 {
		combInc = int(math.Max(0, float64(combinedScenario.AfterLoadMiB-combinedScenario.ChildStartMiB)))
	}
	engInc := int(math.Max(0, float64(engineLoad.AfterLoadMiB-engineLoad.GPU.IdleBeforeMiB)))
	if engineLoad.GPU.IdleBeforeMiB == 0 {
		engInc = int(math.Max(0, float64(engineLoad.AfterLoadMiB-engineLoad.ChildStartMiB)))
	}
	shortPeak := shortCase.GPU.PeakMiB
	longPeak := longCase.GPU.PeakMiB
	if longPeak == 0 {
		longPeak = chunkPeakMax
	}
	shortRuntimeInc := int(math.Max(0, float64(shortPeak-engineLoad.AfterLoadMiB)))
	longRuntimeInc := int(math.Max(0, float64(longPeak-engineLoad.AfterLoadMiB)))
	contextGrowth := longPeak - shortPeak
	if contextGrowth < 0 {
		contextGrowth = 0
	}
	kvBytesPerToken := 2 * kernelLayers * kvHeads * headDim * bytesPerFP16
	kvvMiB := float64(kvBytesPerToken) / (1024.0 * 1024.0)
	kvGrowthMiB := float64(longCase.PromptTokens-shortCase.PromptTokens) * kvvMiB
	nonKVGrowth := float64(contextGrowth) - kvGrowthMiB
	if nonKVGrowth < 0 {
		nonKVGrowth = 0
	}
	if kvGrowthMiB < 0 {
		kvGrowthMiB = 0
	}
	decoderWeightsMiB := float64(decoderDataBytes) / (1024.0 * 1024.0)
	decoderOverhead := float64(decInc) - decoderWeightsMiB
	if decoderOverhead < 0 {
		decoderOverhead = 0
	}
	headroomShort := gpuTotalMiBExpected - shortPeak
	headroomLong := gpuTotalMiBExpected - longPeak
	hypoVisionRelease := headroomLong + visInc
	decoderShare := 0.0
	if engInc > 0 {
		decoderShare = 100.0 * float64(decInc) / float64(engInc)
	}

	analysis := analysisRecord{
		GPUTotalMiB:                       gpuTotalMiBExpected,
		IdleBaselineMiB:                   idleBaseline,
		DecoderWeightsFileMiB:             round6(decoderWeightsMiB),
		DecoderLoadIncrementMiB:           decInc,
		DecoderLoadOverheadMiB:            round6(decoderOverhead),
		VisionLoadIncrementMiB:            visInc,
		EmbedCPULoadIncrementMiB:          embInc,
		CombinedLoadIncrementMiB:          combInc,
		EngineLoadIncrementMiB:            engInc,
		EngineOverheadVsCombinedMiB:       engInc - combInc,
		ShortContextRuntimeIncrementMiB:   shortRuntimeInc,
		LongContextRuntimeIncrementMiB:    longRuntimeInc,
		ContextGrowthTotalMiB:             contextGrowth,
		ContextGrowthKVExactMiB:           round6(kvGrowthMiB),
		ContextGrowthNonKVMiB:             round6(nonKVGrowth),
		ChunkPeakMinMiB:                   chunkPeakMin,
		ChunkPeakMaxMiB:                   chunkPeakMax,
		ChunkPeakSpreadMiB:                chunkPeakMax - chunkPeakMin,
		LongPeakMiB:                       longPeak,
		ShortPeakMiB:                      shortPeak,
		LongHeadroomMiB:                   headroomLong,
		ShortHeadroomMiB:                  headroomShort,
		HypotheticalVisionReleaseHeadroom: hypoVisionRelease,
		DecoderShareOfEngineLoadPct:       round6(decoderShare),
		DominantComponent:                 "decoder_fp16_weights",
		ContextScalingDriver:              "kv_cache_plus_bfc_workspace_retention",
		ChunkSizeSensitivity:              "low_under_chunk32_to_256_peak_spread",
		Conclusion: fmt.Sprintf("On the %d MiB GPU, Qwen3-VL-4B v4 long-context (repeat=2000, prompt=6086, chunk 32..256) peak whole-device memory is dominated by decoder fp16 weights (%.2f GiB on disk, %d MiB loaded increment); context growth adds %d MiB (KV exact %.2f GiB plus ORT BFC workspace/fragmentation residual %.2f GiB), and the vision session adds %d MiB. Chunk sizes 32..256 keep peak spread at %d MiB (<=512 MiB), while the slowest chunk prefill is %.2fx the fastest. Peak headroom is %d MiB (%.2f GiB). Chunk tuning alone cannot provide robust margin on %d MiB; a larger GPU, decoder weight quantization, or a staged session lifecycle is required.",
			gpuTotalMiBExpected, decoderWeightsMiB/1024.0, decInc, contextGrowth, kvGrowthMiB/1024.0, nonKVGrowth/1024.0, visInc,
			chunkPeakMax-chunkPeakMin, chunkPrefillMaxMS/chunkPrefillMinMS, headroomLong, float64(headroomLong)/1024.0, gpuTotalMiBExpected),
		Recommendations: []string{
			"Use >=16 GiB GPU memory for production Qwen3-VL-4B v4 long-context workloads; treat 12 GiB as a tight diagnostic boundary.",
			"Do not tune PrefillChunkTokens as a 12 GiB peak-memory fix; chunk 32..256 peaks are flat within the measured spread.",
			"Evaluate decoder weight quantization (INT8/INT4) or a staged vision session lifecycle in a future phase if 12 GiB must be supported.",
			"Preserve CPU embed_tokens placement and disable_prepacking/device-allocator-for-initializers session options; they avoid additional GPU weight copies.",
		},
		Limitations: []string{
			"Whole-device nvidia-smi memory.used sampled at 100 ms includes desktop/background GPU usage on this host (idle baseline ~0.3-0.9 GiB) and is not process-attributed; sub-100 ms peaks may be missed.",
			"Single host/GPU/artifact scope: Windows x64, RTX 4070 Ti 12 GiB, ORT 1.32.0, CUDA 12.9; no >=16 GiB GPU, multi-GPU, driver, or ORT-version cross-check was possible.",
			"Isolated session probes reproduce production session options (strict CUDA, disable_prepacking, device allocator for initializers, memory pattern off, CPU arena off, decoder profiling/EP graph record) but omit post-load embed/decoder probe runs and mask sessions; engine_load is the production-path reference.",
			"Candidate graph contract v4 lives outside the repository and is diagnostic-only; it is not published or adopted and no production default changed.",
			"KV exact size is derived from 4B config (36 layers, 8 KV heads, head_dim 128, fp16 K+V) for prompt token deltas; ORT BFC workspace/fragmentation is inferred as residual and not directly attributed per allocation.",
			"Chunk sweep covers 32/64/128/256 at repeat=2000 (prompt 6086) and short repeat=200 at chunk=256 only; chunks 512/1024 and other repeats are covered by prior Phase 48/50 evidence.",
			"Hypothetical vision-release headroom adds the measured vision session increment and is not implemented or validated; unloading/reloading vision sessions would require production API changes.",
			"Background desktop GPU usage can shift absolute MiB by hundreds of MiB; gates use deltas and bounded tolerances rather than exact absolute peaks.",
			"No quantization or kernel-level profiler was run; recommendations are derived from measured decomposition and prior Phase 48/50 evidence.",
			"Mask decoder, WeVisOne-VL-2B, and CPU-only execution memory are out of scope for this Phase 57 run.",
		},
	}

	casesSuccessAll := true
	for _, c := range memoryCases {
		if !c.Success || c.Error != "" {
			casesSuccessAll = false
		}
	}

	execOK := func(e executionRecord) bool {
		return e.Provider == "cuda" && e.ORTVersion == ortVersionExpected && e.CUDAInitialized && e.StrictEP &&
			e.VisionProvider == "cuda" && e.EmbedProvider == "cpu" && e.DecoderProvider == "cuda" &&
			e.FallbackReason == "" && e.GraphContractVersion == graphContractCandidate &&
			e.Variant == "fp16" && e.ActivationDType == "float16" &&
			strings.Contains(e.ModelArtifactID, candidateManifestSHA)
	}
	engineExecOK := execOK(engineLoad.Execution)
	casesExecOK := casesSuccessAll
	for _, c := range memoryCases {
		if !execOK(c.Execution) {
			casesExecOK = false
		}
	}
	visionLoadOK := visionScenario.Success && len(visionScenario.Sessions) == 1 &&
		visionScenario.Sessions[0].Name == "vision" && visionScenario.Sessions[0].Provider == "cuda" &&
		visionScenario.Sessions[0].StrictEPVerified &&
		sameStringSet(visionScenario.Sessions[0].InputEPNames, []string{"CUDAExecutionProvider"}) &&
		sameStringSet(visionScenario.Sessions[0].OutputEPNames, []string{"CUDAExecutionProvider"})
	embedLoadOK := embedScenario.Success && len(embedScenario.Sessions) == 1 &&
		embedScenario.Sessions[0].Name == "embed_tokens" && embedScenario.Sessions[0].Provider == "cpu" &&
		!embedScenario.Sessions[0].StrictEPVerified &&
		sameStringSet(embedScenario.Sessions[0].InputEPNames, []string{"CPUExecutionProvider"}) &&
		sameStringSet(embedScenario.Sessions[0].OutputEPNames, []string{"CPUExecutionProvider"})
	decoderGraphOK := false
	if decoderScenario.Success && len(decoderScenario.Sessions) == 1 {
		d := decoderScenario.Sessions[0]
		decoderGraphOK = d.Name == "decoder" && d.Provider == "cuda" && d.StrictEPVerified &&
			sameStringSet(d.InputEPNames, []string{"CUDAExecutionProvider"}) &&
			sameStringSet(d.OutputEPNames, []string{"CUDAExecutionProvider"}) &&
			hasAssignment(d.GraphAssignment, "CUDAExecutionProvider") &&
			hasAssignment(d.GraphAssignment, "CPUExecutionProvider")
	}
	combinedOK := combinedScenario.Success && len(combinedScenario.Sessions) == 2 &&
		combinedScenario.Sessions[0].Name == "vision" && combinedScenario.Sessions[0].Provider == "cuda" &&
		combinedScenario.Sessions[0].StrictEPVerified &&
		combinedScenario.Sessions[1].Name == "decoder" && combinedScenario.Sessions[1].Provider == "cuda" &&
		combinedScenario.Sessions[1].StrictEPVerified &&
		sameStringSet(combinedScenario.Sessions[1].InputEPNames, []string{"CUDAExecutionProvider"}) &&
		sameStringSet(combinedScenario.Sessions[1].OutputEPNames, []string{"CUDAExecutionProvider"}) &&
		hasAssignment(combinedScenario.Sessions[1].GraphAssignment, "CUDAExecutionProvider")
	strictAssignmentsOK := visionLoadOK && embedLoadOK && decoderGraphOK && combinedOK
	optionsOK := sameStrings(probeCfg.CommonSessionOptions, commonSessionOptions) &&
		sameStrings(probeCfg.StrictSessionOptions, strictSessionOptions) &&
		sameStrings(probeCfg.DecoderSessionOptions, decoderSessionOptions) &&
		strictAssignmentsOK

	shortCaseOK := shortCase.Success && shortCase.Error == "" && shortCase.Repeat == shortRepeat &&
		shortCase.PrefillChunkTokens == shortChunk && shortCase.MaxNewTokens == maxNewTokensExpected &&
		shortCase.PromptTokens == 686 && shortCase.ImageTokens == imageTokensExpected &&
		shortCase.TextPromptTokens == 616 && shortCase.GeneratedTokens == maxNewTokensExpected &&
		shortCase.PrefillChunks == 3 && shortCase.FinishReason == "max_new_tokens" &&
		sameInts(shortCase.Tokens, []int{1986, 2168}) && shortCase.TokensSHA256 == shortTokenSHA &&
		execOK(shortCase.Execution)
	longMatrixOK := len(memoryCases) == 1+len(longChunks) && casesExecOK
	chunkOutputsExact := true
	for _, chunk := range longChunks {
		c, ok := chunkCaseByToken[chunk]
		if !ok || !c.Success || c.Error != "" || c.Repeat != longRepeat ||
			c.PromptTokens != longPromptTokens || c.ImageTokens != imageTokensExpected ||
			c.TextPromptTokens != longPromptTokens-imageTokensExpected ||
			c.GeneratedTokens != maxNewTokensExpected || c.PrefillChunks != ceilDiv(longPromptTokens, chunk) ||
			c.FinishReason != "max_new_tokens" || !sameInts(c.Tokens, []int{785, 2168}) ||
			c.TokensSHA256 != longTokenSHA || c.MaxTextLen != 8192 || !c.SystemPromptEmpty ||
			!c.HashVerifyEnabled || !execOK(c.Execution) {
			chunkOutputsExact = false
		}
	}
	if len(memoryCases) != 1+len(longChunks) {
		longMatrixOK = false
	}
	if !chunkOutputsExact || !shortCaseOK {
		longMatrixOK = false
	}

	embedCPUOK := embedLoadOK && embInc <= 256
	combinedMatchesOK := combinedScenario.Success && decoderScenario.Success && visionScenario.Success &&
		combInc >= decInc &&
		combInc <= decInc+visInc+512 &&
		absInt(engInc-combInc) <= 512
	decoderDominatesOK := decInc > 7000 && decInc > visInc && decInc > embInc &&
		decoderOverhead >= 0
	engineLoadOK := engineLoad.Success && engineLoad.Error == "" && engineExecOK &&
		engineLoad.GPU.PeakMiB >= engineLoad.AfterLoadMiB
	chunkPeaksOK := len(chunkPeaks) == len(longChunks) && (chunkPeakMax-chunkPeakMin) <= 512
	contextScalingOK := longPeak > shortPeak && kvGrowthMiB > 0 && nonKVGrowth > 0
	twelveGiBOK := true
	for _, p := range allPeaks {
		if p > gpuTotalMiBExpected {
			twelveGiBOK = false
		}
	}
	if headroomLong >= 1024 || longPeak <= 0 {
		twelveGiBOK = false
	}
	destroyOK := true
	for _, s := range sessionScenarios {
		if s.PostDestroyMiB-s.ChildStartMiB > 512 {
			destroyOK = false
		}
	}
	if engineLoad.PostDestroyMiB-engineLoad.ChildStartMiB > 512 {
		destroyOK = false
	}
	for _, c := range memoryCases {
		if c.PostDestroyMiB-c.ChildStartMiB > 512 {
			destroyOK = false
		}
	}
	artifactBindingOK := pub.ManifestSHA256 == publishedManifestSHA && pub.ManifestBytes == publishedManifestBytes &&
		cand.ManifestSHA256 == candidateManifestSHA && cand.ManifestBytes == candidateManifestBytes &&
		cand.RecordSHA256 == candidateRecordSHA && cand.RecordBytes == candidateRecordBytes &&
		fixtureRec.SHA256 == fixtureSHA && fixtureRec.Bytes == fixtureBytes &&
		fixtureRec.Width == fixtureWidth && fixtureRec.Height == fixtureHeight &&
		cand.DecoderSHA256 == candidateDecoderSHA && cand.DecoderBytes == candidateDecoderBytes &&
		cand.DecoderDataBytes == decoderDataBytes && cand.VisionDataBytes == visionDataBytes && cand.EmbedDataBytes == embedDataBytes
	hostOK := host.OS == "windows" && host.Arch == "amd64" && host.GPUTotalMiB == gpuTotalMiBExpected &&
		host.ORTVersion == ortVersionExpected && host.GPUName != "" && host.GPUDriver != ""

	gates := []gateCheck{
		{"host_and_gpu_probe", hostOK, fmt.Sprintf("os_arch=%s/%s gpu_probed=true total_mib=%d", host.OS, host.Arch, host.GPUTotalMiB)},
		{"artifact_binding", artifactBindingOK, "published_manifest=" + publishedManifestSHA + " candidate_manifest=" + candidateManifestSHA + " fixture=" + fixtureSHA},
		{"session_probe_strict_assignments", strictAssignmentsOK, "vision_cuda=true decoder_cuda=true embed_cpu=true strict_ep=true"},
		{"session_probe_production_options", optionsOK, "common=7 strict=3 decoder=record_ep_graph+profiling mem_pattern=false cpu_arena=false"},
		{"embed_cpu_no_gpu_footprint", embedCPUOK, fmt.Sprintf("embed_increment_mib=%d max=256", embInc)},
		{"combined_load_matches_components", combinedMatchesOK, fmt.Sprintf("combined_increment_mib=%d decoder_increment_mib=%d vision_increment_mib=%d engine_increment_mib=%d tolerance_mib=512", combInc, decInc, visInc, engInc)},
		{"decoder_weights_dominate_load", decoderDominatesOK, fmt.Sprintf("decoder_increment_mib=%d weights_file_mib=%.3f min=7000", decInc, decoderWeightsMiB)},
		{"engine_load_strict_gpu_fp16_v4", engineLoadOK, "provider=cuda strict_ep=true variant=fp16 contract=4 hash_verify=true"},
		{"short_context_case_reproducible", shortCaseOK, "repeat=200 chunk=256 prompt_tokens=686 tokens_exact=true"},
		{"long_context_chunk_matrix_outputs_exact", longMatrixOK && chunkOutputsExact, "chunks=32,64,128,256 repeat=2000 tokens_exact=true"},
		{"long_context_chunk_peaks_bounded", chunkPeaksOK, fmt.Sprintf("chunk_peak_spread_mib=%d max=512", chunkPeakMax-chunkPeakMin)},
		{"context_scaling_kv_plus_workspace", contextScalingOK, fmt.Sprintf("long_peak_mib=%d short_peak_mib=%d kv_exact_mib=%.3f non_kv_mib=%.3f", longPeak, shortPeak, kvGrowthMiB, nonKVGrowth)},
		{"twelve_gib_peak_fits_device", twelveGiBOK, fmt.Sprintf("max_peak_mib=%d gpu_total_mib=%d long_headroom_mib=%d threshold_mib=1024", maxInts(allPeaks), gpuTotalMiBExpected, headroomLong)},
		{"engine_destroy_releases_gpu", destroyOK, "post_destroy_residual_mib<=512 all_cases=true"},
		{"production_code_unchanged", !productionCodeChangedFlag, "production_code_changed=false published_artifact_modified=false"},
	}
	passed := 0
	for _, g := range gates {
		if g.Passed {
			passed++
		}
	}
	failed := len(gates) - passed
	allPassed := failed == 0

	decision := decisionRecord{
		Recommended:               false,
		Adopted:                   false,
		PublishedArtifactModified: false,
		ProductionDefaultChanged:  false,
		RootCauseEstablished:      passed >= 12 && allPassed,
		NextAction:                "Keep Phase 48/50 candidate v4 diagnostic-only; do not tune PrefillChunkTokens as a 12 GiB memory fix; evaluate >=16 GiB GPU hardware or decoder weight quantization / staged vision lifecycle in a future phase.",
	}

	rep := report{
		Schema: reportSchema, ReportType: reportType, GeneratedAt: started.UTC().Format(time.RFC3339),
		RunnerPrefix: runnerPrefix, ProductionCodeChanged: productionCodeChangedFlag, AdoptionStatus: adoptionStatus,
		Host: host, PublishedArtifact: pub, CandidateArtifact: cand, Fixture: fixtureRec,
		ProbeConfig: probeCfg, IdleGPUMiB: idleBaseline,
		SessionScenarios: sessionScenarios, EngineLoad: engineLoad, MemoryCases: memoryCases,
		Analysis: analysis, Decision: decision, Gates: gates,
		GateTotal: len(gates), GatePassed: passed, GateFailed: failed, GateAllPassed: allPassed,
	}
	raw, err = json.MarshalIndent(rep, "", "  ")
	if err != nil {
		return fmt.Errorf("marshal report: %w", err)
	}
	raw = append(raw, '\n')
	if err := os.WriteFile(outPath, raw, 0o644); err != nil {
		return fmt.Errorf("write report: %w", err)
	}
	fmt.Printf("%s wrote %s bytes=%d sha256=%s gates=%d/%d all_passed=%v idle=%d long_peak=%d long_headroom=%d chunk_spread=%d decoder_inc=%d vision_inc=%d embed_inc=%d\n",
		runnerPrefix, outPath, len(raw), sha256HexBytes(raw), passed, len(gates), allPassed,
		idleBaseline, longPeak, headroomLong, chunkPeakMax-chunkPeakMin, decInc, visInc, embInc)
	return nil
}

func tailString(s string, max int) string {
	s = strings.TrimSpace(s)
	if len(s) <= max {
		return s
	}
	return s[len(s)-max:]
}

func ceilDiv(a, b int) int {
	if b <= 0 {
		return 0
	}
	return (a + b - 1) / b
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

func hasAssignment(counts []epAssignmentCount, name string) bool {
	for _, c := range counts {
		if c.EPName == name && c.Nodes > 0 {
			return true
		}
	}
	return false
}

func dedupSorted(names []string) []string {
	m := map[string]struct{}{}
	for _, n := range names {
		if n != "" {
			m[n] = struct{}{}
		}
	}
	out := make([]string, 0, len(m))
	for n := range m {
		out = append(out, n)
	}
	sort.Strings(out)
	return out
}

func writeChildJSON(path string, result childResult) error {
	raw, err := json.MarshalIndent(result, "", "  ")
	if err != nil {
		return err
	}
	raw = append(raw, '\n')
	return os.WriteFile(path, raw, 0o644)
}

func runChildMain(scenario, modelDir, ortLib, fixture, outPath, caseID string, repeat, chunk, maxNew int) error {
	if modelDir == "" || ortLib == "" || outPath == "" {
		return errors.New("child requires -child-model, -child-ort-lib, -child-out")
	}
	switch scenario {
	case "session_vision", "session_embed_cpu", "session_decoder", "session_combined":
		return runSessionChild(scenario, modelDir, ortLib, outPath)
	case "engine_load":
		return runEngineLoadChild(modelDir, ortLib, outPath)
	case "memory_case":
		if fixture == "" {
			return errors.New("memory_case requires -child-fixture")
		}
		return runMemoryChild(caseID, modelDir, ortLib, fixture, outPath, repeat, chunk, maxNew)
	default:
		return fmt.Errorf("unknown child scenario %q", scenario)
	}
}

func makeProbeCommonOptions(eng *ort.Engine) (*ort.SessionOptions, error) {
	o, err := eng.NewSessionOptions()
	if err != nil {
		return nil, err
	}
	if err := o.SetIntraOpNumThreads(1); err != nil {
		o.Destroy()
		return nil, err
	}
	if err := o.SetInterOpNumThreads(1); err != nil {
		o.Destroy()
		return nil, err
	}
	if err := o.SetExecutionMode(ort.ExecutionModeSequential); err != nil {
		o.Destroy()
		return nil, err
	}
	if err := o.SetGraphOptimizationLevel(ort.GraphOptimizationLevelAll); err != nil {
		o.Destroy()
		return nil, err
	}
	if err := o.SetMemPattern(false); err != nil {
		o.Destroy()
		return nil, err
	}
	if err := o.SetCpuMemArena(false); err != nil {
		o.Destroy()
		return nil, err
	}
	if err := o.AddConfigEntry("session.use_device_allocator_for_initializers", "1"); err != nil {
		o.Destroy()
		return nil, err
	}
	return o, nil
}

func makeProbeOptions(eng *ort.Engine, dev *ort.EPDevice, profile string, decoderProfilePath string) (*ort.SessionOptions, error) {
	o, err := makeProbeCommonOptions(eng)
	if err != nil {
		return nil, err
	}
	fail := func(err error) (*ort.SessionOptions, error) {
		o.Destroy()
		return nil, err
	}
	if profile == "cpu_common" {
		return o, nil
	}
	if err := o.AppendExecutionProviderV2(dev, map[string]string{
		"arena_extend_strategy":  "kSameAsRequested",
		"cudnn_conv_algo_search": "HEURISTIC",
		"use_tf32":               "0",
	}); err != nil {
		return fail(err)
	}
	if profile == "strict_cuda" {
		if err := o.AddConfigEntry("session.disable_cpu_ep_fallback", "1"); err != nil {
			return fail(err)
		}
		if err := o.AddConfigEntry("session.disable_prepacking", "1"); err != nil {
			return fail(err)
		}
		return o, nil
	}
	if profile == "strict_cuda_decoder_certified" {
		if err := o.AddConfigEntry("session.record_ep_graph_assignment_info", "1"); err != nil {
			return fail(err)
		}
		if err := o.AddConfigEntry("session.disable_prepacking", "1"); err != nil {
			return fail(err)
		}
		if err := o.EnableProfiling(decoderProfilePath); err != nil {
			return fail(err)
		}
		return o, nil
	}
	return fail(fmt.Errorf("unknown options profile %q", profile))
}

func assignmentCounts(sess *ort.Session) ([]epAssignmentCount, error) {
	subs, err := sess.EPGraphAssignmentInfo()
	if err != nil {
		return nil, err
	}
	m := map[string]int{}
	for _, sg := range subs {
		m[sg.EPName] += len(sg.Nodes)
	}
	names := make([]string, 0, len(m))
	for n := range m {
		names = append(names, n)
	}
	sort.Strings(names)
	out := make([]epAssignmentCount, 0, len(names))
	for _, n := range names {
		out = append(out, epAssignmentCount{EPName: n, Nodes: m[n]})
	}
	return out, nil
}

func runSessionChild(scenario, modelDir, ortLib, outPath string) error {
	res := sessionChildResult{Scenario: scenario, Sessions: make([]sessionLoad, 0, 2)}
	childStart, err := queryGPUUsedMiB()
	if err != nil {
		res.Error = err.Error()
		_ = writeChildJSON(outPath, childResult{Session: &res})
		return err
	}
	res.ChildStartMiB = childStart
	eng, err := ort.NewEngine(ortLib)
	if err != nil {
		res.Error = err.Error()
		_ = writeChildJSON(outPath, childResult{Session: &res})
		return err
	}
	res.ORTVersion = eng.GetVersion()
	defer eng.Destroy()
	var dev *ort.EPDevice
	useCUDA := scenario != "session_embed_cpu"
	if useCUDA {
		cudaLib := filepath.Join(filepath.Dir(ortLib), "onnxruntime_providers_cuda.dll")
		if err := eng.RegisterExecutionProviderLibrary("CUDAExecutionProvider", cudaLib); err != nil {
			res.Error = err.Error()
			_ = writeChildJSON(outPath, childResult{Session: &res})
			return err
		}
		defer func() { _ = eng.UnregisterExecutionProviderLibrary("CUDAExecutionProvider") }()
		devs, err := eng.GetEPDevices()
		if err != nil {
			res.Error = err.Error()
			_ = writeChildJSON(outPath, childResult{Session: &res})
			return err
		}
		for _, d := range devs {
			if d.EPName != "CUDAExecutionProvider" || d.HardwareType != 1 {
				continue
			}
			if dev == nil || d.DeviceID < dev.DeviceID {
				dev = d
			}
		}
		if dev == nil {
			res.Error = "no CUDA GPU device"
			_ = writeChildJSON(outPath, childResult{Session: &res})
			return errors.New(res.Error)
		}
	}
	profileRoot, err := os.MkdirTemp("", "vlm57-profile-*")
	if err != nil {
		res.Error = err.Error()
		_ = writeChildJSON(outPath, childResult{Session: &res})
		return err
	}
	defer func() { _ = os.RemoveAll(profileRoot) }()
	var sessions []*ort.Session
	loadOne := func(name, file, profile string) error {
		opts, err := makeProbeOptions(eng, dev, profile, filepath.Join(profileRoot, name))
		if err != nil {
			return err
		}
		start := time.Now()
		sess, err := eng.NewSession(filepath.Join(modelDir, "fp16", file), opts)
		opts.Destroy()
		loadMS := round6(float64(time.Since(start).Microseconds()) / 1000.0)
		if err != nil {
			return fmt.Errorf("load %s: %w", name, err)
		}
		sessions = append(sessions, sess)
		gpuAfter, gerr := queryGPUUsedMiB()
		if gerr != nil {
			return fmt.Errorf("query GPU after %s: %w", name, gerr)
		}
		inEPs, err := sess.EPDeviceNamesForInputs()
		if err != nil {
			return fmt.Errorf("input EP %s: %w", name, err)
		}
		outEPs, err := sess.EPDeviceNamesForOutputs()
		if err != nil {
			return fmt.Errorf("output EP %s: %w", name, err)
		}
		provider := "cpu"
		strictVerified := false
		if profile != "cpu_common" {
			provider = "cuda"
			strictVerified = true
			for _, ep := range inEPs {
				if ep != "CUDAExecutionProvider" {
					strictVerified = false
				}
			}
			for _, ep := range outEPs {
				if ep != "CUDAExecutionProvider" {
					strictVerified = false
				}
			}
		}
		assignments := make([]epAssignmentCount, 0)
		if profile == "strict_cuda_decoder_certified" {
			assignments, err = assignmentCounts(sess)
			if err != nil {
				return fmt.Errorf("assignment %s: %w", name, err)
			}
			if _, err := sess.EndProfiling(); err != nil {
				return fmt.Errorf("end profiling %s: %w", name, err)
			}
		}
		res.Sessions = append(res.Sessions, sessionLoad{
			Name: name, Provider: provider, OptionsProfile: profile, LoadMS: loadMS,
			GPUAfterLoadMiB: gpuAfter, InputEPNames: dedupSorted(inEPs), OutputEPNames: dedupSorted(outEPs),
			StrictEPVerified: strictVerified, GraphAssignment: assignments,
		})
		return nil
	}

	switch scenario {
	case "session_vision":
		err = loadOne("vision", "vision.onnx", "strict_cuda")
	case "session_embed_cpu":
		err = loadOne("embed_tokens", "embed_tokens.onnx", "cpu_common")
	case "session_decoder":
		err = loadOne("decoder", "decoder.onnx", "strict_cuda_decoder_certified")
	case "session_combined":
		if err = loadOne("vision", "vision.onnx", "strict_cuda"); err == nil {
			err = loadOne("decoder", "decoder.onnx", "strict_cuda_decoder_certified")
		}
	default:
		err = fmt.Errorf("unknown session scenario %q", scenario)
	}
	if err != nil {
		res.Error = err.Error()
		for i := len(sessions) - 1; i >= 0; i-- {
			sessions[i].Destroy()
		}
		_ = writeChildJSON(outPath, childResult{Session: &res})
		return err
	}
	time.Sleep(200 * time.Millisecond)
	afterLoad, err := queryGPUUsedMiB()
	if err != nil {
		res.Error = err.Error()
		for i := len(sessions) - 1; i >= 0; i-- {
			sessions[i].Destroy()
		}
		_ = writeChildJSON(outPath, childResult{Session: &res})
		return err
	}
	res.AfterLoadMiB = afterLoad
	time.Sleep(100 * time.Millisecond)
	destroyStart := time.Now()
	for i := len(sessions) - 1; i >= 0; i-- {
		sessions[i].Destroy()
	}
	res.DestroyMS = round6(float64(time.Since(destroyStart).Microseconds()) / 1000.0)
	time.Sleep(400 * time.Millisecond)
	postDestroy, err := queryGPUUsedMiB()
	if err != nil {
		res.Error = err.Error()
		_ = writeChildJSON(outPath, childResult{Session: &res})
		return err
	}
	res.PostDestroyMiB = postDestroy
	res.Success = true
	return writeChildJSON(outPath, childResult{Session: &res})
}

func default4BConfig(modelDir, ortLib string, chunk int) qwen3vl.Config {
	cfg := qwen3vl.DefaultConfig()
	cfg.ModelDir = modelDir
	cfg.OnnxRuntimeLibPath = ortLib
	cfg.Policy = vlm.ExecutionRequireGPU
	cfg.Variant = "fp16"
	cfg.PrefillChunkTokens = chunk
	cfg.SystemPrompt = ""
	cfg.MaxTextLen = 8192
	cfg.MaxNewTokens = 64
	return cfg
}

func executionFromInfo(info vlm.ExecutionInfo) executionRecord {
	return executionRecord{
		Provider: info.Provider, ORTVersion: info.ORTReportedVersion, CUDAInitialized: info.CUDAInitialized,
		StrictEP: info.StrictEP, VisionProvider: info.VisionProvider, EmbedProvider: info.EmbedProvider,
		DecoderProvider: info.DecoderProvider, FallbackReason: info.FallbackReason,
		ModelArtifactID: info.ModelArtifactID, GraphContractVersion: info.GraphContractVersion,
		Variant: info.Variant, ActivationDType: info.ActivationDType,
	}
}

func runEngineLoadChild(modelDir, ortLib, outPath string) error {
	res := engineChildResult{}
	childStart, err := queryGPUUsedMiB()
	if err != nil {
		res.Error = err.Error()
		_ = writeChildJSON(outPath, childResult{Engine: &res})
		return err
	}
	res.ChildStartMiB = childStart
	start := time.Now()
	eng, err := qwen3vl.New(default4BConfig(modelDir, ortLib, 1024))
	res.InitMS = round6(float64(time.Since(start).Microseconds()) / 1000.0)
	if err != nil {
		res.Error = err.Error()
		_ = writeChildJSON(outPath, childResult{Engine: &res})
		return err
	}
	info := eng.ExecutionInfo()
	res.ORTVersion = info.ORTReportedVersion
	res.Execution = executionFromInfo(info)
	afterLoad, err := queryGPUUsedMiB()
	if err != nil {
		res.Error = err.Error()
		_ = eng.Destroy()
		_ = writeChildJSON(outPath, childResult{Engine: &res})
		return err
	}
	res.AfterLoadMiB = afterLoad
	time.Sleep(100 * time.Millisecond)
	destroyStart := time.Now()
	destroyErr := eng.Destroy()
	res.DestroyMS = round6(float64(time.Since(destroyStart).Microseconds()) / 1000.0)
	if destroyErr != nil {
		res.Error = destroyErr.Error()
		_ = writeChildJSON(outPath, childResult{Engine: &res})
		return destroyErr
	}
	time.Sleep(400 * time.Millisecond)
	postDestroy, err := queryGPUUsedMiB()
	if err != nil {
		res.Error = err.Error()
		_ = writeChildJSON(outPath, childResult{Engine: &res})
		return err
	}
	res.PostDestroyMiB = postDestroy
	res.Success = true
	return writeChildJSON(outPath, childResult{Engine: &res})
}

func loadFixtureImage(path string) (image.Image, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	img, _, err := image.Decode(bytes.NewReader(raw))
	if err != nil {
		return nil, err
	}
	return img, nil
}

func buildUserPrompt(repeat int) string {
	return strings.Repeat(longPrefix, repeat) + longSuffix
}

func runMemoryChild(caseID, modelDir, ortLib, fixture, outPath string, repeat, chunk, maxNew int) error {
	res := memoryChildResult{
		ID: caseID, Repeat: repeat, PrefillChunkTokens: chunk, MaxNewTokens: maxNew,
		MaxTextLen: 8192, SystemPromptEmpty: true, HashVerifyEnabled: true,
	}
	childStart, err := queryGPUUsedMiB()
	if err != nil {
		res.Error = err.Error()
		_ = writeChildJSON(outPath, childResult{Memory: &res})
		return err
	}
	res.ChildStartMiB = childStart
	start := time.Now()
	eng, err := qwen3vl.New(default4BConfig(modelDir, ortLib, chunk))
	res.InitMS = round6(float64(time.Since(start).Microseconds()) / 1000.0)
	if err != nil {
		res.Error = err.Error()
		_ = writeChildJSON(outPath, childResult{Memory: &res})
		return err
	}
	info := eng.ExecutionInfo()
	res.ORTVersion = info.ORTReportedVersion
	res.Execution = executionFromInfo(info)
	afterLoad, err := queryGPUUsedMiB()
	if err != nil {
		res.Error = err.Error()
		_ = eng.Destroy()
		_ = writeChildJSON(outPath, childResult{Memory: &res})
		return err
	}
	res.AfterLoadMiB = afterLoad
	img, err := loadFixtureImage(fixture)
	if err != nil {
		res.Error = err.Error()
		_ = eng.Destroy()
		_ = writeChildJSON(outPath, childResult{Memory: &res})
		return err
	}
	ctx, cancel := context.WithTimeout(context.Background(), childTimeout)
	defer cancel()
	runStart := time.Now()
	gen, runErr := eng.Chat(ctx, img, qwen3vl.ChatRequest{
		UserPrompt: buildUserPrompt(repeat),
		Generation: vlm.Request{MaxNewTokens: maxNew, Temperature: 0},
	})
	res.TotalMS = round6(float64(time.Since(runStart).Microseconds()) / 1000.0)
	postRun, gpuErr := queryGPUUsedMiB()
	if gpuErr == nil {
		res.PostRunMiB = postRun
	}
	if runErr != nil {
		res.Error = runErr.Error()
		_ = eng.Destroy()
		_ = writeChildJSON(outPath, childResult{Memory: &res})
		return runErr
	}
	res.PromptTokens = gen.Usage.PromptTokens
	res.ImageTokens = gen.Usage.ImageTokens
	res.TextPromptTokens = gen.Usage.PromptTokens - gen.Usage.ImageTokens
	res.GeneratedTokens = gen.Usage.GeneratedTokens
	res.PrefillChunks = gen.Usage.PrefillChunks
	res.FinishReason = string(gen.FinishReason)
	res.Tokens = append([]int(nil), gen.TokenIDs...)
	res.TokensSHA256 = intsSHA256(gen.TokenIDs)
	res.PrefillMS = round6(float64(gen.Usage.PrefillDuration.Microseconds()) / 1000.0)
	res.DecodeMS = round6(float64(gen.Usage.DecodeDuration.Microseconds()) / 1000.0)
	destroyStart := time.Now()
	destroyErr := eng.Destroy()
	res.DestroyMS = round6(float64(time.Since(destroyStart).Microseconds()) / 1000.0)
	if destroyErr != nil {
		res.Error = destroyErr.Error()
		_ = writeChildJSON(outPath, childResult{Memory: &res})
		return destroyErr
	}
	time.Sleep(400 * time.Millisecond)
	postDestroy, err := queryGPUUsedMiB()
	if err != nil {
		res.Error = err.Error()
		_ = writeChildJSON(outPath, childResult{Memory: &res})
		return err
	}
	res.PostDestroyMiB = postDestroy
	res.Success = true
	return writeChildJSON(outPath, childResult{Memory: &res})
}
