// Command qwen3vl4bcudacheck validates the frozen Phase 35 Qwen3-VL-4B CUDA
// validation report in pure Go (no Python/ONNX/ORT dependency) and binds it to
// the updated Qwen3-VL-4B manifest when available.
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
	"reflect"
	"sort"
	"strings"
	"time"
)

const (
	defaultReportPath = "tools/vlm_m35/out/cuda-report-fp16-L5-e2e.json"
	reportSchema      = "m35-qwen3vl-4b-cuda-report-v1"
	reportType        = "vlm_m35_qwen3vl_4b_cuda_validation"
	reportMethod      = "live_go_runtime_cpu_and_cuda_inference_on_phase34_fp16_artifact"

	baseManifestSHA256 = "dfdd92258192bd83660586d080a5904a5bdd64b41fb481673ae359f47adb0531"
	baseManifestBytes  = 13528
	phase34ReportSHA   = "c1eb99ec3dbdf4aafa49d35e3972a7b8f83b07a20df3baa2bd42b792bd807cff"
	phase34ReportBytes = 211798
	exportRecordSHA    = "d5946abea1d683044f597859c62a414ba1c34c8cac788d423e2d38f20e250263"
	weightsSHA256      = "0b6fede7f8ae1facb47bac46b1e1e68189aa9a5dacce38a6ce12ddf0966d3209"
	modelFamily        = "qwen3-vl"
	modelRevision      = "Qwen/Qwen3-VL-4B-Instruct@ebb281ec70b05090aa6165b016eac8ec08e71b17"
	exporterVersion    = "raven-vlm-onnx-exporter/1.0.0"
	graphContract      = "3"
	graphContractInt   = 3
	thresholdVersion   = "m4-fp16-thresholds-v2"
	ortVersion         = "1.32.0"
	expectedManifestV  = "1.1.0"

	fixtureRawRGBSHA = "68610c152ba70d29e1dae1e9ac192f191612870d31cbb97e81fa226b35112bbc"
	fixturePNGSHA    = "c5d4fa12c6cbdd8d6b005c2d1cce889ff589decfe3979760a34de2c5106beb3e"
)

type modelInfo struct {
	ModelFamily           string `json:"model_family"`
	ModelRevision         string `json:"model_revision"`
	WeightsSHA256         string `json:"weights_sha256"`
	SourceExportRecordSHA string `json:"source_export_record_sha256"`
	GraphContractVersion  string `json:"graph_contract_version"`
	Variant               string `json:"variant"`
	Precision             string `json:"precision"`
	ThresholdVersion      string `json:"threshold_version"`
	BaseManifestSHA256    string `json:"base_manifest_sha256"`
	BaseManifestBytes     int64  `json:"base_manifest_bytes"`
}

type fixtureInfo struct {
	Name                   string  `json:"name"`
	Seed                   int     `json:"seed"`
	Height                 int     `json:"height"`
	Width                  int     `json:"width"`
	Prompt                 string  `json:"prompt"`
	ImageRawRGBSHA256      string  `json:"image_raw_rgb_sha256"`
	FixturePNGSHA256       string  `json:"fixture_png_sha256"`
	FrozenInputIDsShape    []int   `json:"frozen_input_ids_shape"`
	FrozenImageGridTHW     [][]int `json:"frozen_image_grid_thw"`
	FrozenPixelValuesShape []int   `json:"frozen_pixel_values_shape"`
	FrozenE2ETokens        []int   `json:"frozen_e2e_tokens"`
}

type executionInfo struct {
	Policy               string  `json:"policy"`
	Provider             string  `json:"provider"`
	ORTReportedVersion   string  `json:"ort_reported_version"`
	CUDAInitialized      bool    `json:"cuda_initialized"`
	StrictEP             bool    `json:"strict_ep"`
	VisionProvider       string  `json:"vision_provider"`
	EmbedProvider        string  `json:"embed_provider"`
	DecoderProvider      string  `json:"decoder_provider"`
	Variant              string  `json:"variant"`
	ActivationDType      string  `json:"activation_dtype"`
	GraphContractVersion string  `json:"graph_contract_version"`
	ModelArtifactID      string  `json:"model_artifact_id"`
	SessionInitSeconds   float64 `json:"session_init_seconds"`
	HashVerifyEnabled    bool    `json:"hash_verify_enabled"`
}

type validationInfo struct {
	Tokens            []int   `json:"tokens"`
	FrozenTokens      []int   `json:"frozen_tokens"`
	ExactMatch        bool    `json:"exact_match"`
	PromptTokens      int     `json:"prompt_tokens"`
	ImageTokens       int     `json:"image_tokens"`
	GeneratedTokens   int     `json:"generated_tokens"`
	PrefillChunks     int     `json:"prefill_chunks"`
	FinishReason      string  `json:"finish_reason"`
	PrefillDurationMS float64 `json:"prefill_duration_ms"`
	DecodeDurationMS  float64 `json:"decode_duration_ms"`
	WallSeconds       float64 `json:"wall_seconds"`
	Pass              bool    `json:"pass"`
}

type benchRun struct {
	Tokens            []int   `json:"tokens"`
	WallSeconds       float64 `json:"wall_seconds"`
	PrefillDurationMS float64 `json:"prefill_duration_ms"`
	DecodeDurationMS  float64 `json:"decode_duration_ms"`
}

type benchmarkInfo struct {
	Repeat                  int        `json:"repeat"`
	Runs                    []benchRun `json:"runs"`
	MedianWallSeconds       float64    `json:"median_wall_seconds"`
	MedianPrefillDurationMS float64    `json:"median_prefill_duration_ms"`
	MedianDecodeDurationMS  float64    `json:"median_decode_duration_ms"`
}

type providerReport struct {
	Execution  executionInfo  `json:"execution"`
	Validation validationInfo `json:"validation"`
	Benchmark  benchmarkInfo  `json:"benchmark"`
}

type report struct {
	Schema             string         `json:"schema"`
	ReportType         string         `json:"report_type"`
	GeneratedAt        string         `json:"generated_at"`
	Method             string         `json:"method"`
	BaseManifestSHA256 string         `json:"base_manifest_sha256"`
	Model              modelInfo      `json:"model"`
	Fixture            fixtureInfo    `json:"fixture"`
	CUDA               providerReport `json:"cuda"`
	CPUBaseline        providerReport `json:"cpu_baseline"`
	Pass               bool           `json:"pass"`
	Limitations        []string       `json:"limitations"`
}

type phase34ReportEntry struct {
	Path              string   `json:"path"`
	SHA256            string   `json:"sha256"`
	Bytes             int64    `json:"bytes"`
	Levels            []string `json:"levels"`
	Precision         string   `json:"precision"`
	Pass              bool     `json:"pass"`
	ThresholdVersion  string   `json:"threshold_version"`
	Script            string   `json:"script"`
	Schema            string   `json:"schema"`
	ReportType        string   `json:"report_type"`
	SourceExportSHA   string   `json:"source_export_record_sha256"`
	ExecutionProvider string   `json:"execution_provider"`
	ORTVersion        string   `json:"onnxruntime_version"`
}

type manifestFile struct {
	FormatVersion string            `json:"format_version"`
	ModelType     string            `json:"model_type"`
	ModelVersion  string            `json:"model_version"`
	SubModels     map[string]string `json:"sub_models"`
	Params        struct {
		Precision string `json:"precision"`
	} `json:"params"`
	VLM struct {
		SchemaVersion        int    `json:"schema_version"`
		ModelFamily          string `json:"model_family"`
		ModelRevision        string `json:"model_revision"`
		WeightsSHA256        string `json:"weights_sha256"`
		GraphContractVersion int    `json:"graph_contract_version"`
		ExporterVersion      string `json:"exporter_version"`
		Quantization         struct {
			ActiveVariant string `json:"active_variant"`
			Variants      map[string]struct {
				Profile          string   `json:"profile"`
				WeightDtype      string   `json:"weight_dtype"`
				ActivationDtype  string   `json:"activation_dtype"`
				Quantized        bool     `json:"quantized"`
				Verified         bool     `json:"verified"`
				VerifiedEPs      []string `json:"verified_execution_providers"`
				ValidationReport string   `json:"validation_report"`
			} `json:"variants"`
		} `json:"quantization"`
		RuntimeCompat struct {
			MinORTVersion            string   `json:"min_ort_version"`
			ORTApiVersion            int      `json:"ort_api_version"`
			Platforms                []string `json:"platforms"`
			EPsVerified              []string `json:"eps_verified"`
			StrictEPFallbackDisabled bool     `json:"strict_ep_fallback_disabled"`
			EPNotes                  string   `json:"ep_notes"`
		} `json:"runtime_compat"`
		Capabilities struct {
			Tasks               []string            `json:"tasks"`
			TaskEvidence        map[string][]string `json:"task_evidence"`
			SingleImageOnly     bool                `json:"single_image_only"`
			Video               bool                `json:"video"`
			MultiTurn           bool                `json:"multi_turn"`
			MaskDecoder         bool                `json:"mask_decoder"`
			ObjectHiddenPreNorm bool                `json:"object_hidden_pre_norm"`
			VerifiedPrecisions  []string            `json:"verified_precisions"`
			GraphLayouts        []string            `json:"graph_layouts"`
		} `json:"capabilities"`
		Text struct {
			HiddenSize   int `json:"hidden_size"`
			NumLayers    int `json:"num_layers"`
			VocabSize    int `json:"vocab_size"`
			PadTokenID   int `json:"pad_token_id"`
			ImageTokenID int `json:"image_token_id"`
			ObjTokenID   int `json:"obj_token_id"`
		} `json:"text"`
		Graphs struct {
			EmbeddingMode string                       `json:"embedding_mode"`
			Variants      map[string]map[string]string `json:"variants"`
		} `json:"graphs"`
		Validation struct {
			ThresholdVersion         string                     `json:"threshold_version"`
			VariantThresholdVersions map[string]string          `json:"variant_threshold_versions"`
			Reports                  map[string]json.RawMessage `json:"reports"`
		} `json:"validation"`
		Files map[string]struct {
			SHA256 string `json:"sha256"`
			Bytes  int64  `json:"bytes"`
		} `json:"files"`
		SourceFiles map[string]json.RawMessage `json:"source_files"`
	} `json:"vlm"`
}

func main() {
	reportPath := flag.String("report", defaultReportPath, "frozen Phase 35 CUDA validation report path")
	expectedSHA := flag.String("expected-sha256", "", "expected report SHA-256 (optional but recommended)")
	manifestPath := flag.String("manifest", "", "updated Qwen3-VL-4B manifest path (optional)")
	expectedManifestSHA := flag.String("expected-manifest-sha256", "", "expected manifest SHA-256 (requires -manifest)")
	flag.Parse()
	if err := run(*reportPath, *expectedSHA, *manifestPath, *expectedManifestSHA); err != nil {
		fmt.Fprintf(os.Stderr, "qwen3vl4bcudacheck: %v\n", err)
		os.Exit(1)
	}
}

func run(reportPath, expectedSHA, manifestPath, expectedManifestSHA string) error {
	rep, raw, sha, err := loadReport(reportPath)
	if err != nil {
		return err
	}
	if expectedSHA != "" && sha != expectedSHA {
		return fmt.Errorf("report sha256=%s want %s", sha, expectedSHA)
	}
	if expectedManifestSHA != "" && strings.TrimSpace(manifestPath) == "" {
		return errors.New("-expected-manifest-sha256 requires -manifest")
	}
	if err := validateReport(rep); err != nil {
		return err
	}
	manifestSHA := ""
	if strings.TrimSpace(manifestPath) != "" {
		mraw, err := os.ReadFile(manifestPath)
		if err != nil {
			return fmt.Errorf("read manifest: %w", err)
		}
		manifestSHA = sha256Hex(mraw)
		if expectedManifestSHA != "" && manifestSHA != expectedManifestSHA {
			return fmt.Errorf("manifest sha256=%s want %s", manifestSHA, expectedManifestSHA)
		}
		m, err := parseManifest(mraw)
		if err != nil {
			return err
		}
		if err := bindManifest(rep, sha, int64(len(raw)), m); err != nil {
			return err
		}
	}
	fmt.Printf("OK schema=%s report_type=%s report_sha256=%s bytes=%d base_manifest_sha256=%s",
		rep.Schema, rep.ReportType, sha, len(raw), rep.BaseManifestSHA256)
	if manifestSHA != "" {
		fmt.Printf(" manifest_sha256=%s", manifestSHA)
	}
	fmt.Printf(" cuda_tokens=%v cpu_tokens=%v cuda_median_wall_s=%.6f cpu_median_wall_s=%.6f\n",
		rep.CUDA.Validation.Tokens, rep.CPUBaseline.Validation.Tokens,
		rep.CUDA.Benchmark.MedianWallSeconds, rep.CPUBaseline.Benchmark.MedianWallSeconds)
	return nil
}

func loadReport(path string) (*report, []byte, string, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, nil, "", fmt.Errorf("read report %s: %w", path, err)
	}
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.DisallowUnknownFields()
	var rep report
	if err := dec.Decode(&rep); err != nil {
		return nil, nil, "", fmt.Errorf("decode report: %w", err)
	}
	var extra any
	if err := dec.Decode(&extra); err != io.EOF {
		if err == nil {
			return nil, nil, "", errors.New("trailing JSON value after report object")
		}
		return nil, nil, "", fmt.Errorf("trailing JSON or decode error: %w", err)
	}
	return &rep, raw, sha256Hex(raw), nil
}

func parseManifest(raw []byte) (*manifestFile, error) {
	dec := json.NewDecoder(bytes.NewReader(raw))
	var m manifestFile
	if err := dec.Decode(&m); err != nil {
		return nil, fmt.Errorf("decode manifest: %w", err)
	}
	var extra any
	if err := dec.Decode(&extra); err != io.EOF {
		return nil, errors.New("trailing JSON value after manifest object")
	}
	return &m, nil
}

func validateReport(rep *report) error {
	if rep.Schema != reportSchema || rep.ReportType != reportType {
		return fmt.Errorf("schema/report_type=%q/%q unexpected", rep.Schema, rep.ReportType)
	}
	if rep.Method != reportMethod {
		return fmt.Errorf("method=%q unexpected", rep.Method)
	}
	if _, err := time.Parse(time.RFC3339, rep.GeneratedAt); err != nil {
		return fmt.Errorf("generated_at %q is not RFC3339: %w", rep.GeneratedAt, err)
	}
	if rep.BaseManifestSHA256 != baseManifestSHA256 {
		return fmt.Errorf("base_manifest_sha256=%s want %s", rep.BaseManifestSHA256, baseManifestSHA256)
	}
	if !rep.Pass {
		return errors.New("pass=false")
	}
	if rep.Model.ModelFamily != modelFamily || rep.Model.ModelRevision != modelRevision || rep.Model.WeightsSHA256 != weightsSHA256 ||
		rep.Model.SourceExportRecordSHA != exportRecordSHA || rep.Model.GraphContractVersion != graphContract ||
		rep.Model.Variant != "fp16" || rep.Model.Precision != "fp16" || rep.Model.ThresholdVersion != thresholdVersion ||
		rep.Model.BaseManifestSHA256 != baseManifestSHA256 || rep.Model.BaseManifestBytes != baseManifestBytes {
		return fmt.Errorf("model block unexpected: %+v", rep.Model)
	}
	fx := rep.Fixture
	if fx.Name != "small_96x64" || fx.Seed != 20261234 || fx.Height != 64 || fx.Width != 96 || fx.Prompt != "What is in this image?" {
		return fmt.Errorf("fixture identity unexpected: %+v", fx)
	}
	if fx.ImageRawRGBSHA256 != fixtureRawRGBSHA || fx.FixturePNGSHA256 != fixturePNGSHA {
		return fmt.Errorf("fixture hashes unexpected: %+v", fx)
	}
	if !reflect.DeepEqual(fx.FrozenInputIDsShape, []int{1, 86}) ||
		!reflect.DeepEqual(fx.FrozenImageGridTHW, [][]int{{1, 14, 20}}) ||
		!reflect.DeepEqual(fx.FrozenPixelValuesShape, []int{280, 1536}) ||
		!reflect.DeepEqual(fx.FrozenE2ETokens, []int{1986, 2168, 7952}) {
		return fmt.Errorf("fixture shapes/tokens unexpected: %+v", fx)
	}
	if err := validateProvider("cuda", rep.CUDA, "require_gpu", "cuda", true, true); err != nil {
		return err
	}
	if err := validateProvider("cpu_baseline", rep.CPUBaseline, "cpu_only", "cpu", false, false); err != nil {
		return err
	}
	if len(rep.Limitations) != 5 {
		return fmt.Errorf("limitations entries=%d want 5", len(rep.Limitations))
	}
	for i, lim := range rep.Limitations {
		if strings.TrimSpace(lim) == "" {
			return fmt.Errorf("limitations[%d] empty", i)
		}
	}
	if !strings.Contains(strings.Join(rep.Limitations, " "), "INT8/INT4") {
		return errors.New("limitations must disclose INT8/INT4 remain unimplemented")
	}
	return nil
}

func validateProvider(name string, p providerReport, wantPolicy, wantProvider string, wantCUDA, wantStrictEP bool) error {
	ex := p.Execution
	if ex.Policy != wantPolicy || ex.Provider != wantProvider || ex.ORTReportedVersion != ortVersion ||
		ex.CUDAInitialized != wantCUDA || ex.StrictEP != wantStrictEP ||
		ex.VisionProvider != wantProvider || ex.EmbedProvider != "cpu" || ex.DecoderProvider != wantProvider ||
		ex.Variant != "fp16" || ex.ActivationDType != "float16" || ex.GraphContractVersion != graphContract ||
		!strings.HasSuffix(ex.ModelArtifactID, "#manifest-sha256:"+baseManifestSHA256) ||
		!ex.HashVerifyEnabled || !positiveFinite(ex.SessionInitSeconds) {
		return fmt.Errorf("%s execution block unexpected: %+v", name, ex)
	}
	v := p.Validation
	if !reflect.DeepEqual(v.Tokens, []int{1986, 2168, 7952}) || !reflect.DeepEqual(v.FrozenTokens, []int{1986, 2168, 7952}) || !v.ExactMatch {
		return fmt.Errorf("%s validation tokens/exact=%v/%v want [1986 2168 7952]/true", name, v.Tokens, v.ExactMatch)
	}
	if v.PromptTokens != 86 || v.ImageTokens != 70 || v.GeneratedTokens != 3 || v.PrefillChunks != 1 ||
		v.FinishReason != "max_new_tokens" || !positiveFinite(v.PrefillDurationMS) || !positiveFinite(v.DecodeDurationMS) ||
		!positiveFinite(v.WallSeconds) || !v.Pass {
		return fmt.Errorf("%s validation block unexpected: %+v", name, v)
	}
	b := p.Benchmark
	if b.Repeat < 1 || len(b.Runs) != b.Repeat {
		return fmt.Errorf("%s benchmark repeat/runs=%d/%d invalid", name, b.Repeat, len(b.Runs))
	}
	for i, r := range b.Runs {
		if !reflect.DeepEqual(r.Tokens, []int{1986, 2168, 7952}) || !positiveFinite(r.WallSeconds) ||
			!positiveFinite(r.PrefillDurationMS) || !positiveFinite(r.DecodeDurationMS) {
			return fmt.Errorf("%s benchmark run %d unexpected: %+v", name, i, r)
		}
	}
	if !closeTo(b.MedianWallSeconds, medianRuns(b.Runs, func(r benchRun) float64 { return r.WallSeconds })) ||
		!closeTo(b.MedianPrefillDurationMS, medianRuns(b.Runs, func(r benchRun) float64 { return r.PrefillDurationMS })) ||
		!closeTo(b.MedianDecodeDurationMS, medianRuns(b.Runs, func(r benchRun) float64 { return r.DecodeDurationMS })) {
		return fmt.Errorf("%s benchmark medians inconsistent with runs: %+v", name, b)
	}
	return nil
}

func bindManifest(rep *report, reportSHA string, reportBytes int64, m *manifestFile) error {
	if m.FormatVersion != "1.0" || m.ModelType != "vlm" {
		return fmt.Errorf("manifest format/model_type=%q/%q invalid", m.FormatVersion, m.ModelType)
	}
	if m.ModelVersion != expectedManifestV {
		return fmt.Errorf("manifest model_version=%q want %s", m.ModelVersion, expectedManifestV)
	}
	if m.Params.Precision != "fp16" || m.SubModels["vision"] != "fp16/vision.onnx" ||
		m.SubModels["embed_tokens"] != "fp16/embed_tokens.onnx" || m.SubModels["decoder"] != "fp16/decoder.onnx" {
		return fmt.Errorf("manifest params/sub_models unexpected: %+v/%+v", m.Params, m.SubModels)
	}
	if _, ok := m.SubModels["mask_decoder"]; ok {
		return errors.New("manifest must not declare mask_decoder for 4B")
	}
	v := &m.VLM
	if v.SchemaVersion != 1 || v.GraphContractVersion != graphContractInt ||
		v.ModelFamily != modelFamily || v.ModelRevision != modelRevision || v.WeightsSHA256 != weightsSHA256 ||
		v.ExporterVersion != exporterVersion {
		return errors.New("manifest model identity/graph contract disagrees with report")
	}
	if v.Quantization.ActiveVariant != "fp16" {
		return fmt.Errorf("manifest active_variant=%q want fp16", v.Quantization.ActiveVariant)
	}
	qv, ok := v.Quantization.Variants["fp16"]
	if !ok || !qv.Verified || qv.Profile != "fp16" || qv.WeightDtype != "float16" ||
		qv.ActivationDtype != "float16" || qv.Quantized || qv.ValidationReport != "validation-report-fp16-L5-e2e.json" {
		return fmt.Errorf("manifest fp16 variant invalid: %+v", qv)
	}
	if !reflect.DeepEqual(qv.VerifiedEPs, []string{"cpu", "cuda"}) {
		return fmt.Errorf("manifest fp16 verified_execution_providers=%v want [cpu cuda]", qv.VerifiedEPs)
	}
	rc := v.RuntimeCompat
	if !reflect.DeepEqual(rc.EPsVerified, []string{"cpu", "cuda"}) || rc.MinORTVersion != ortVersion || rc.ORTApiVersion != 32 ||
		!contains(rc.Platforms, "windows-x64") || !rc.StrictEPFallbackDisabled {
		return fmt.Errorf("manifest runtime_compat unexpected: %+v", rc)
	}
	if !strings.Contains(rc.EPNotes, "CUDAExecutionProvider") || !strings.Contains(rc.EPNotes, "INT8/INT4") {
		return errors.New("manifest runtime_compat.ep_notes must document CUDA validation and remaining INT8/INT4 gap")
	}
	c := v.Capabilities
	if !reflect.DeepEqual(c.Tasks, []string{"image_qa"}) || !c.SingleImageOnly || c.Video || c.MultiTurn ||
		c.MaskDecoder || c.ObjectHiddenPreNorm || !reflect.DeepEqual(c.VerifiedPrecisions, []string{"fp16"}) ||
		!reflect.DeepEqual(c.GraphLayouts, []string{"separate-embedding"}) {
		return fmt.Errorf("manifest capabilities unexpected: %+v", c)
	}
	if c.TaskEvidence["image_qa"] == nil || len(c.TaskEvidence["image_qa"]) == 0 {
		return errors.New("manifest capabilities.task_evidence[image_qa] empty")
	}
	if v.Text.HiddenSize != 2560 || v.Text.NumLayers != 36 || v.Text.VocabSize != 151936 ||
		v.Text.PadTokenID != 151643 || v.Text.ImageTokenID != 151655 || v.Text.ObjTokenID != -1 {
		return fmt.Errorf("manifest text geometry/token contract unexpected: %+v", v.Text)
	}
	if v.Graphs.EmbeddingMode != "separate" {
		return fmt.Errorf("manifest graphs.embedding_mode=%q want separate", v.Graphs.EmbeddingMode)
	}
	gv := v.Graphs.Variants["fp16"]
	if gv["vision"] != "fp16/vision.onnx" || gv["embed"] != "fp16/embed_tokens.onnx" || gv["decoder"] != "fp16/decoder.onnx" {
		return fmt.Errorf("manifest fp16 graph variant invalid: %v", gv)
	}
	if v.Validation.ThresholdVersion != thresholdVersion || v.Validation.VariantThresholdVersions["fp16"] != thresholdVersion {
		return errors.New("manifest validation threshold version mismatch")
	}

	oldRaw, ok := v.Validation.Reports["fp16_L5_e2e"]
	if !ok {
		return errors.New("manifest validation.reports missing fp16_L5_e2e")
	}
	var old phase34ReportEntry
	if err := json.Unmarshal(oldRaw, &old); err != nil {
		return fmt.Errorf("decode fp16_L5_e2e report entry: %w", err)
	}
	if old.Path != "validation-report-fp16-L5-e2e.json" || old.SHA256 != phase34ReportSHA || old.Bytes != phase34ReportBytes ||
		!reflect.DeepEqual(old.Levels, []string{"L1", "L2", "L3", "L4", "L5"}) || old.Precision != "fp16" || !old.Pass ||
		old.ThresholdVersion != thresholdVersion || old.Script != "tools/vlm_m34/qwen3vl4b/03_validate.py" ||
		old.Schema != "m34-qwen3vl-4b-validation-report-v1" || old.ReportType != "vlm_m34_qwen3vl_4b_validation" ||
		old.SourceExportSHA != exportRecordSHA || old.ExecutionProvider != "CPUExecutionProvider" || old.ORTVersion != ortVersion {
		return fmt.Errorf("manifest fp16_L5_e2e entry unexpected: %+v", old)
	}

	newRaw, ok := v.Validation.Reports["fp16_L5_e2e_cuda"]
	if !ok {
		return errors.New("manifest validation.reports missing fp16_L5_e2e_cuda")
	}
	var ne phase34ReportEntry
	if err := json.Unmarshal(newRaw, &ne); err != nil {
		return fmt.Errorf("decode fp16_L5_e2e_cuda report entry: %w", err)
	}
	var newEntry struct {
		phase34ReportEntry
		GeneratedAt     string  `json:"generated_at"`
		CUDAGreedyExact float64 `json:"cuda_greedy_exact"`
		CUDAE2ESteps    int     `json:"cuda_e2e_steps"`
		CPUGreedyExact  float64 `json:"cpu_greedy_exact"`
	}
	if err := json.Unmarshal(newRaw, &newEntry); err != nil {
		return fmt.Errorf("decode fp16_L5_e2e_cuda extended entry: %w", err)
	}
	ne = newEntry.phase34ReportEntry
	if ne.Path != "validation-report-fp16-cuda-L5-e2e.json" || ne.SHA256 != reportSHA || ne.Bytes != reportBytes ||
		!reflect.DeepEqual(ne.Levels, []string{"L5"}) || ne.Precision != "fp16" || !ne.Pass ||
		ne.ThresholdVersion != thresholdVersion || ne.Script != "tools/vlm_m35/qwen3vl4bcuda" ||
		ne.Schema != reportSchema || ne.ReportType != reportType || ne.SourceExportSHA != exportRecordSHA ||
		ne.ExecutionProvider != "CUDAExecutionProvider" || ne.ORTVersion != ortVersion {
		return fmt.Errorf("manifest fp16_L5_e2e_cuda entry unexpected: %+v", ne)
	}
	if newEntry.GeneratedAt != rep.GeneratedAt || newEntry.CUDAGreedyExact != 1.0 ||
		newEntry.CUDAE2ESteps != 3 || newEntry.CPUGreedyExact != 1.0 {
		return fmt.Errorf("manifest fp16_L5_e2e_cuda extended fields unexpected: %+v", newEntry)
	}

	files := v.Files
	checks := map[string]struct {
		sha   string
		bytes int64
	}{
		"validation-report-fp16-L5-e2e.json":      {phase34ReportSHA, phase34ReportBytes},
		"validation-report-fp16-cuda-L5-e2e.json": {reportSHA, reportBytes},
		"export_record_fp16.json":                 {exportRecordSHA, 0},
	}
	for name, want := range checks {
		got, ok := files[name]
		if !ok {
			return fmt.Errorf("manifest vlm.files missing %s", name)
		}
		if got.SHA256 != want.sha || (want.bytes != 0 && got.Bytes != want.bytes) {
			return fmt.Errorf("manifest vlm.files[%s]=%+v want sha=%s bytes=%d", name, got, want.sha, want.bytes)
		}
	}
	for _, name := range []string{"vision.onnx", "vision.onnx.data", "embed_tokens.onnx", "embed_tokens.onnx.data", "decoder.onnx", "decoder.onnx.data"} {
		if _, ok := files["fp16/"+name]; !ok {
			return fmt.Errorf("manifest vlm.files missing fp16/%s", name)
		}
	}
	if len(files) != 18 {
		return fmt.Errorf("manifest vlm.files entries=%d want 18", len(files))
	}
	if _, ok := v.SourceFiles["config.json"]; !ok {
		return errors.New("manifest vlm.source_files missing config.json")
	}
	if len(v.SourceFiles) != 10 {
		return fmt.Errorf("manifest vlm.source_files entries=%d want 10", len(v.SourceFiles))
	}
	return nil
}

func medianRuns(runs []benchRun, pick func(benchRun) float64) float64 {
	vals := make([]float64, len(runs))
	for i, r := range runs {
		vals[i] = pick(r)
	}
	sort.Float64s(vals)
	n := len(vals)
	if n%2 == 1 {
		return round6(vals[n/2])
	}
	return round6((vals[n/2-1] + vals[n/2]) / 2)
}

func round6(v float64) float64  { return math.Round(v*1e6) / 1e6 }
func closeTo(a, b float64) bool { return math.Abs(a-b) <= 1e-6 }
func positiveFinite(v float64) bool {
	return v > 0 && !math.IsNaN(v) && !math.IsInf(v, 0)
}
func contains(list []string, want string) bool {
	for _, v := range list {
		if v == want {
			return true
		}
	}
	return false
}
func sha256Hex(b []byte) string {
	sum := sha256.Sum256(b)
	return hex.EncodeToString(sum[:])
}
