// Command qwen3vl4bcheck validates the frozen Phase 34 Qwen3-VL-4B L1-L5
// validation report in pure Go (no Python/ONNX/ORT dependency) and can bind
// report provenance to the standalone 4B artifact manifest when present.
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
	"os"
	"reflect"
)

const (
	defaultReportPath  = "tools/vlm_m34/out/validation-report-fp16-L5-e2e.json"
	reportSchema       = "m34-qwen3vl-4b-validation-report-v1"
	reportType         = "vlm_m34_qwen3vl_4b_validation"
	thresholdVersion   = "m4-fp16-thresholds-v2"
	modelID            = "Qwen/Qwen3-VL-4B-Instruct"
	modelRevision      = "Qwen/Qwen3-VL-4B-Instruct@ebb281ec70b05090aa6165b016eac8ec08e71b17"
	modelFamily        = "qwen3-vl"
	exporterVersion    = "raven-vlm-onnx-exporter/1.0.0"
	graphContractVer   = 3
	weightsSHA256      = "0b6fede7f8ae1facb47bac46b1e1e68189aa9a5dacce38a6ce12ddf0966d3209"
	exportRecordHash   = "d5946abea1d683044f597859c62a414ba1c34c8cac788d423e2d38f20e250263"
	reportExecProvider = "CPUExecutionProvider"
	reportORTVersion   = "1.32.0"
	reportFixtureName  = "small_96x64"
	reportE2ESteps     = 3
	reportE2EGreedyMin = 0.95
)

type report struct {
	Schema                string                    `json:"schema"`
	ReportType            string                    `json:"report_type"`
	Levels                []string                  `json:"levels"`
	LevelPass             map[string]bool           `json:"level_pass"`
	Pass                  bool                      `json:"pass"`
	ThresholdVersion      string                    `json:"threshold_version"`
	Thresholds            json.RawMessage           `json:"thresholds"`
	Precision             string                    `json:"precision"`
	ExpectedDType         string                    `json:"expected_dtype"`
	ReferencePrecision    string                    `json:"reference_precision"`
	ReferenceMethod       string                    `json:"reference_method"`
	ReferenceDevice       string                    `json:"reference_device"`
	ExecutionProvider     string                    `json:"execution_provider"`
	ONNXRuntimeVersion    string                    `json:"onnxruntime_version"`
	ModelID               string                    `json:"model_id"`
	ModelRevision         string                    `json:"model_revision"`
	ModelFamily           string                    `json:"model_family"`
	GraphContractVersion  int                       `json:"graph_contract_version"`
	ExporterVersion       string                    `json:"exporter_version"`
	GitHead               string                    `json:"git_head"`
	GitWorktreeDirty      bool                      `json:"git_worktree_dirty"`
	ToolHashes            map[string]string         `json:"tool_hashes"`
	SourceExportRecord    string                    `json:"source_export_record"`
	SourceExportRecordSHA string                    `json:"source_export_record_sha256"`
	WeightsSHA256         string                    `json:"weights_sha256"`
	SourceFiles           map[string]sourceFileMeta `json:"source_files"`
	DebugRecord           json.RawMessage           `json:"debug_record"`
	FixtureReport         json.RawMessage           `json:"fixture_report"`
	Stages                json.RawMessage           `json:"stages"`
	Limitations           []string                  `json:"limitations"`
	GeneratedAtUnix       int64                     `json:"generated_at_unix"`
	GeneratedAt           string                    `json:"generated_at"`
	TotalSeconds          float64                   `json:"total_seconds"`
	Env                   json.RawMessage           `json:"env"`
}

type sourceFileMeta struct {
	SHA256           string  `json:"sha256"`
	Bytes            int64   `json:"bytes"`
	HFBlobID         *string `json:"hf_blob_id"`
	Present          bool    `json:"present"`
	VerifiedAtExport bool    `json:"verified_at_export"`
	Provenance       string  `json:"provenance"`
}

type stageSummary struct {
	Pass bool `json:"pass"`
}

type visionStage struct {
	L1 stageSummary `json:"L1"`
	L2 stageSummary `json:"L2"`
}

type decoderStage struct {
	L1DecoderDebug stageSummary `json:"L1_decoder_debug"`
	L3             stageSummary `json:"L3"`
	L4             stageSummary `json:"L4"`
}

type e2eStage struct {
	Method                  string  `json:"method"`
	Fixture                 string  `json:"fixture"`
	SequenceLen             int     `json:"sequence_len"`
	Steps                   int     `json:"steps"`
	ORTTokens               []int   `json:"ort_tokens"`
	ReferenceTokens         []int   `json:"reference_tokens"`
	GreedyExact             float64 `json:"greedy_exact"`
	ThresholdGreedyExactMin float64 `json:"threshold_greedy_exact_min"`
	Pass                    bool    `json:"pass"`
	StepRecords             []struct {
		Step       int  `json:"step"`
		TokenID    int  `json:"token_id"`
		RefTokenID int  `json:"ref_token_id"`
		Match      bool `json:"match"`
	} `json:"step_records"`
}

type stages struct {
	Vision  visionStage  `json:"vision"`
	Decoder decoderStage `json:"decoder"`
	E2E     e2eStage     `json:"e2e"`
}

type manifestFile struct {
	FormatVersion string `json:"format_version"`
	ModelType     string `json:"model_type"`
	SubModels     struct {
		Vision      string `json:"vision"`
		EmbedTokens string `json:"embed_tokens"`
		Decoder     string `json:"decoder"`
		MaskDecoder string `json:"mask_decoder"`
	} `json:"sub_models"`
	Params struct {
		Precision string `json:"precision"`
		MinPixels int64  `json:"min_pixels"`
		MaxPixels int64  `json:"max_pixels"`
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
			MinORTVersion string   `json:"min_ort_version"`
			ORTApiVersion int      `json:"ort_api_version"`
			Platforms     []string `json:"platforms"`
			EPsVerified   []string `json:"eps_verified"`
			EPsM0Probe    []string `json:"eps_m0_probe_verified"`
		} `json:"runtime_compat"`
		Capabilities struct {
			Tasks               []string `json:"tasks"`
			SingleImageOnly     bool     `json:"single_image_only"`
			Video               bool     `json:"video"`
			MultiTurn           bool     `json:"multi_turn"`
			MaskDecoder         bool     `json:"mask_decoder"`
			ObjectHiddenPreNorm bool     `json:"object_hidden_pre_norm"`
			VerifiedPrecisions  []string `json:"verified_precisions"`
			GraphLayouts        []string `json:"graph_layouts"`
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
			EmbeddingMode string `json:"embedding_mode"`
			Variants      map[string]struct {
				Vision  string `json:"vision"`
				Embed   string `json:"embed"`
				Decoder string `json:"decoder"`
			} `json:"variants"`
		} `json:"graphs"`
		SourceFiles map[string]json.RawMessage `json:"source_files"`
		Validation  struct {
			ThresholdVersion        string            `json:"threshold_version"`
			VariantThresholdVersion map[string]string `json:"variant_threshold_versions"`
			Reports                 map[string]struct {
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
				ExportRecordSHA   string   `json:"source_export_record_sha256"`
				ExecutionProvider string   `json:"execution_provider"`
				ORTVersion        string   `json:"onnxruntime_version"`
			} `json:"reports"`
		} `json:"validation"`
		Files map[string]struct {
			SHA256 string `json:"sha256"`
			Bytes  int64  `json:"bytes"`
		} `json:"files"`
	} `json:"vlm"`
}

func main() {
	reportPath := flag.String("report", defaultReportPath, "frozen Qwen3-VL-4B validation report path")
	expectedSHA := flag.String("expected-sha256", "", "optional expected report SHA-256 override")
	manifestPath := flag.String("manifest", "", "optional 4B manifest.json to bind report provenance")
	expectedManifest := flag.String("expected-manifest-sha256", "", "optional expected manifest SHA-256 override")
	flag.Parse()
	if err := run(*reportPath, *expectedSHA, *manifestPath, *expectedManifest); err != nil {
		fmt.Fprintf(os.Stderr, "qwen3vl4bcheck: %v\n", err)
		os.Exit(1)
	}
}

func run(reportPath, expectedSHA, manifestPath, expectedManifest string) error {
	rep, raw, err := loadReport(reportPath)
	if err != nil {
		return err
	}
	if err := validateReport(rep); err != nil {
		return fmt.Errorf("%s: %w", reportPath, err)
	}
	gotSHA := sha256Hex(raw)
	if expectedSHA != "" && gotSHA != expectedSHA {
		return fmt.Errorf("report sha256=%s (want %s)", gotSHA, expectedSHA)
	}
	if manifestPath != "" {
		manifestRaw, err := os.ReadFile(manifestPath)
		if err != nil {
			return fmt.Errorf("read manifest: %w", err)
		}
		manifestSHA := sha256Hex(manifestRaw)
		if expectedManifest != "" && manifestSHA != expectedManifest {
			return fmt.Errorf("manifest sha256=%s (want %s)", manifestSHA, expectedManifest)
		}
		man, err := parseManifest(manifestRaw)
		if err != nil {
			return fmt.Errorf("%s: %w", manifestPath, err)
		}
		if err := bindManifest(rep, gotSHA, int64(len(raw)), man); err != nil {
			return err
		}
		fmt.Printf("OK %s manifest_sha256=%s\n", reportPath, manifestSHA)
	} else if expectedManifest != "" {
		return errors.New("-expected-manifest-sha256 requires -manifest")
	}
	fmt.Printf("OK %s schema=%s precision=%s levels=%v weights=%s sha256=%s\n",
		reportPath, rep.Schema, rep.Precision, rep.Levels, rep.WeightsSHA256, gotSHA)
	fmt.Printf("  e2e greedy_exact=%.3f steps=%d tokens=%v\n",
		rep.stagesMetrics.E2E.GreedyExact, rep.stagesMetrics.E2E.Steps, rep.stagesMetrics.E2E.ORTTokens)
	return nil
}

// The report struct stores stages as raw JSON for strict top-level decoding;
// validated stage data is retained here after validateReport for summary output.
type validatedReport struct {
	*report
	stagesMetrics *stages
}

func loadReport(path string) (*validatedReport, []byte, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, nil, fmt.Errorf("read report: %w", err)
	}
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.DisallowUnknownFields()
	var rep report
	if err := dec.Decode(&rep); err != nil {
		return nil, raw, fmt.Errorf("decode report: %w", err)
	}
	var extra any
	if err := dec.Decode(&extra); err != io.EOF {
		if err == nil {
			return nil, raw, errors.New("decode report: trailing JSON value")
		}
		return nil, raw, fmt.Errorf("decode report trailing: %w", err)
	}
	return &validatedReport{report: &rep}, raw, nil
}

func validateReport(r *validatedReport) error {
	rep := r.report
	if rep.Schema != reportSchema || rep.ReportType != reportType {
		return fmt.Errorf("report schema/report_type=%q/%q mismatch", rep.Schema, rep.ReportType)
	}
	wantLevels := []string{"L1", "L2", "L3", "L4", "L5"}
	if !reflect.DeepEqual(rep.Levels, wantLevels) {
		return fmt.Errorf("levels=%v want %v", rep.Levels, wantLevels)
	}
	if len(rep.LevelPass) != len(wantLevels) {
		return fmt.Errorf("level_pass entries=%d want %d", len(rep.LevelPass), len(wantLevels))
	}
	for _, lv := range wantLevels {
		pass, ok := rep.LevelPass[lv]
		if !ok || !pass {
			return fmt.Errorf("level_pass[%s]=%v present=%v want true", lv, pass, ok)
		}
	}
	if !rep.Pass {
		return errors.New("report pass=false")
	}
	if rep.ThresholdVersion != thresholdVersion {
		return fmt.Errorf("threshold_version=%q want %q", rep.ThresholdVersion, thresholdVersion)
	}
	if len(rep.Thresholds) == 0 {
		return errors.New("thresholds missing")
	}
	if rep.Precision != "fp16" || rep.ExpectedDType != "float16" || rep.ReferencePrecision != "fp32" {
		return fmt.Errorf("precision/dtype reference=%s/%s/%s mismatch", rep.Precision, rep.ExpectedDType, rep.ReferencePrecision)
	}
	if rep.ReferenceMethod == "" || rep.ReferenceDevice == "" {
		return errors.New("reference_method/reference_device missing")
	}
	if rep.ExecutionProvider != reportExecProvider || rep.ONNXRuntimeVersion != reportORTVersion {
		return fmt.Errorf("execution provider/ORT=%s/%s want %s/%s", rep.ExecutionProvider, rep.ONNXRuntimeVersion, reportExecProvider, reportORTVersion)
	}
	if rep.ModelID != modelID || rep.ModelRevision != modelRevision || rep.ModelFamily != modelFamily {
		return fmt.Errorf("model identity=%s/%s/%s mismatch", rep.ModelID, rep.ModelRevision, rep.ModelFamily)
	}
	if rep.GraphContractVersion != graphContractVer {
		return fmt.Errorf("graph_contract_version=%d want %d", rep.GraphContractVersion, graphContractVer)
	}
	if rep.ExporterVersion != exporterVersion {
		return fmt.Errorf("exporter_version=%q want %q", rep.ExporterVersion, exporterVersion)
	}
	if rep.WeightsSHA256 != weightsSHA256 {
		return fmt.Errorf("weights_sha256=%s want %s", rep.WeightsSHA256, weightsSHA256)
	}
	if rep.SourceExportRecordSHA != exportRecordHash {
		return fmt.Errorf("source_export_record_sha256=%s want %s", rep.SourceExportRecordSHA, exportRecordHash)
	}
	if rep.SourceExportRecord == "" || rep.GitHead == "" || rep.GeneratedAt == "" || rep.GeneratedAtUnix <= 0 || rep.TotalSeconds <= 0 {
		return errors.New("report provenance fields missing/invalid")
	}
	for _, name := range []string{"spec.py", "01_export_onnx.py", "reference4b.py", "02_build_debug.py", "build_decoder_4b.py", "03_validate.py"} {
		if rep.ToolHashes[name] == "" {
			return fmt.Errorf("tool_hashes missing %s", name)
		}
	}
	if len(rep.SourceFiles) != 10 {
		return fmt.Errorf("source_files entries=%d want 10", len(rep.SourceFiles))
	}
	for name, meta := range rep.SourceFiles {
		if len(meta.SHA256) != 64 || meta.Bytes <= 0 {
			return fmt.Errorf("source_files[%s] invalid sha256/bytes", name)
		}
	}
	if len(rep.DebugRecord) == 0 || len(rep.FixtureReport) == 0 || len(rep.Env) == 0 {
		return errors.New("debug_record/fixture_report/env missing")
	}
	if len(rep.Limitations) == 0 {
		return errors.New("limitations must be documented")
	}
	rawStages := rep.Stages
	if len(rawStages) == 0 {
		return errors.New("stages missing")
	}
	// Decode only the fields we validate; full report decoding remains closed
	// at the top level, while the large nested tensor maps stay opaque.
	var st stages
	if err := json.Unmarshal(rawStages, &st); err != nil {
		return fmt.Errorf("decode stages: %w", err)
	}
	if !st.Vision.L1.Pass || !st.Vision.L2.Pass {
		return errors.New("vision L1/L2 pass must be true")
	}
	if !st.Decoder.L1DecoderDebug.Pass || !st.Decoder.L3.Pass || !st.Decoder.L4.Pass {
		return errors.New("decoder L1_debug/L3/L4 pass must be true")
	}
	e := st.E2E
	if e.Method == "" || e.Fixture != reportFixtureName || e.Steps != reportE2ESteps || !e.Pass {
		return fmt.Errorf("e2e stage method/fixture/steps/pass=%q/%q/%d/%v invalid", e.Method, e.Fixture, e.Steps, e.Pass)
	}
	if e.SequenceLen <= 0 || e.GreedyExact != 1.0 || e.ThresholdGreedyExactMin != reportE2EGreedyMin {
		return fmt.Errorf("e2e sequence_len/greedy_exact/threshold=%d/%g/%g invalid", e.SequenceLen, e.GreedyExact, e.ThresholdGreedyExactMin)
	}
	if len(e.ORTTokens) != reportE2ESteps || len(e.ReferenceTokens) != reportE2ESteps || len(e.StepRecords) != reportE2ESteps {
		return fmt.Errorf("e2e token/step counts=%d/%d/%d want %d", len(e.ORTTokens), len(e.ReferenceTokens), len(e.StepRecords), reportE2ESteps)
	}
	for i := 0; i < reportE2ESteps; i++ {
		if e.ORTTokens[i] != e.ReferenceTokens[i] {
			return fmt.Errorf("e2e step %d token mismatch ort=%v ref=%v", i, e.ORTTokens[i], e.ReferenceTokens[i])
		}
		rec := e.StepRecords[i]
		if rec.Step != i || !rec.Match || rec.TokenID != e.ORTTokens[i] || rec.RefTokenID != e.ReferenceTokens[i] {
			return fmt.Errorf("e2e step record %d inconsistent: %+v", i, rec)
		}
	}
	r.stagesMetrics = &st
	return nil
}

func parseManifest(raw []byte) (*manifestFile, error) {
	var m manifestFile
	if err := json.Unmarshal(raw, &m); err != nil {
		return nil, fmt.Errorf("decode manifest: %w", err)
	}
	return &m, nil
}

func bindManifest(rep *validatedReport, reportSHA string, reportBytes int64, m *manifestFile) error {
	if m.FormatVersion != "1.0" || m.ModelType != "vlm" {
		return fmt.Errorf("manifest format/model_type=%q/%q invalid", m.FormatVersion, m.ModelType)
	}
	if m.Params.Precision != "fp16" {
		return fmt.Errorf("manifest params.precision=%q want fp16", m.Params.Precision)
	}
	if m.SubModels.Vision != "fp16/vision.onnx" || m.SubModels.EmbedTokens != "fp16/embed_tokens.onnx" || m.SubModels.Decoder != "fp16/decoder.onnx" {
		return fmt.Errorf("manifest sub_models=%+v unexpected", m.SubModels)
	}
	if m.SubModels.MaskDecoder != "" {
		return fmt.Errorf("manifest sub_models.mask_decoder=%q but 4B artifact has no mask decoder", m.SubModels.MaskDecoder)
	}
	v := m.VLM
	if v.SchemaVersion != 1 || v.GraphContractVersion != graphContractVer {
		return fmt.Errorf("manifest vlm schema/graph contract=%d/%d unexpected", v.SchemaVersion, v.GraphContractVersion)
	}
	if v.ModelFamily != rep.ModelFamily || v.ModelRevision != rep.ModelRevision || v.WeightsSHA256 != rep.WeightsSHA256 || v.ExporterVersion != rep.ExporterVersion {
		return errors.New("manifest model identity disagrees with report")
	}
	if v.Quantization.ActiveVariant != "fp16" {
		return fmt.Errorf("manifest active_variant=%q want fp16", v.Quantization.ActiveVariant)
	}
	qv, ok := v.Quantization.Variants["fp16"]
	if !ok || !qv.Verified || qv.Profile != "fp16" || qv.WeightDtype != "float16" || qv.ActivationDtype != "float16" || qv.Quantized {
		return fmt.Errorf("manifest fp16 variant invalid: %+v", qv)
	}
	if !validVerifiedEPs(qv.VerifiedEPs) {
		return fmt.Errorf("manifest fp16 verified_execution_providers=%v want [cpu] (Phase 34) or [cpu cuda] (Phase 35)", qv.VerifiedEPs)
	}
	if !validVerifiedEPs(v.RuntimeCompat.EPsVerified) || v.RuntimeCompat.MinORTVersion != reportORTVersion || v.RuntimeCompat.ORTApiVersion != 32 {
		return fmt.Errorf("manifest runtime_compat EP/ORT mismatch: eps=%v min=%q api=%d", v.RuntimeCompat.EPsVerified, v.RuntimeCompat.MinORTVersion, v.RuntimeCompat.ORTApiVersion)
	}
	if !contains(v.RuntimeCompat.Platforms, "windows-x64") {
		return fmt.Errorf("manifest runtime_compat.platforms=%v missing windows-x64", v.RuntimeCompat.Platforms)
	}
	if len(v.Capabilities.Tasks) == 0 || len(v.Capabilities.Tasks) != 1 || v.Capabilities.Tasks[0] != "image_qa" {
		return fmt.Errorf("manifest capabilities.tasks=%v want [image_qa]", v.Capabilities.Tasks)
	}
	if !v.Capabilities.SingleImageOnly || v.Capabilities.Video || v.Capabilities.MultiTurn || v.Capabilities.MaskDecoder || v.Capabilities.ObjectHiddenPreNorm {
		return fmt.Errorf("manifest 4B capability flags unexpected: %+v", v.Capabilities)
	}
	if !reflect.DeepEqual(v.Capabilities.VerifiedPrecisions, []string{"fp16"}) || !reflect.DeepEqual(v.Capabilities.GraphLayouts, []string{"separate-embedding"}) {
		return fmt.Errorf("manifest verified_precisions/graph_layouts=%v/%v unexpected", v.Capabilities.VerifiedPrecisions, v.Capabilities.GraphLayouts)
	}
	if v.Text.HiddenSize != 2560 || v.Text.NumLayers != 36 || v.Text.VocabSize != 151936 || v.Text.PadTokenID != 151643 || v.Text.ImageTokenID != 151655 || v.Text.ObjTokenID != -1 {
		return fmt.Errorf("manifest text geometry/token contract unexpected: %+v", v.Text)
	}
	if v.Graphs.EmbeddingMode != "separate" {
		return fmt.Errorf("manifest graphs.embedding_mode=%q want separate", v.Graphs.EmbeddingMode)
	}
	gv, ok := v.Graphs.Variants["fp16"]
	if !ok || gv.Vision != "fp16/vision.onnx" || gv.Embed != "fp16/embed_tokens.onnx" || gv.Decoder != "fp16/decoder.onnx" {
		return fmt.Errorf("manifest fp16 graph variant=%+v invalid", gv)
	}
	if v.Validation.ThresholdVersion != thresholdVersion || v.Validation.VariantThresholdVersion["fp16"] != thresholdVersion {
		return fmt.Errorf("manifest validation threshold version mismatch")
	}
	repEntry, ok := v.Validation.Reports["fp16_L5_e2e"]
	if !ok {
		return errors.New("manifest validation.reports missing fp16_L5_e2e")
	}
	if repEntry.Path != "validation-report-fp16-L5-e2e.json" || repEntry.Schema != reportSchema || repEntry.ReportType != reportType ||
		repEntry.Precision != "fp16" || !repEntry.Pass || repEntry.ThresholdVersion != thresholdVersion ||
		repEntry.ExecutionProvider != reportExecProvider || repEntry.ORTVersion != reportORTVersion ||
		!reflect.DeepEqual(repEntry.Levels, []string{"L1", "L2", "L3", "L4", "L5"}) {
		return fmt.Errorf("manifest validation report summary unexpected: %+v", repEntry)
	}
	if repEntry.SHA256 != reportSHA || repEntry.Bytes != reportBytes {
		return fmt.Errorf("manifest report sha/bytes=%s/%d report file=%s/%d", repEntry.SHA256, repEntry.Bytes, reportSHA, reportBytes)
	}
	if repEntry.ExportRecordSHA != rep.SourceExportRecordSHA {
		return fmt.Errorf("manifest report export record sha=%s report=%s", repEntry.ExportRecordSHA, rep.SourceExportRecordSHA)
	}
	files := v.Files
	if len(files) == 0 {
		return errors.New("manifest vlm.files is empty")
	}
	checks := map[string]string{
		"validation-report-fp16-L5-e2e.json": repEntry.SHA256,
		"export_record_fp16.json":            rep.SourceExportRecordSHA,
	}
	for name, want := range checks {
		got, ok := files[name]
		if !ok {
			return fmt.Errorf("manifest vlm.files missing %s", name)
		}
		if got.SHA256 != want {
			return fmt.Errorf("manifest vlm.files[%s].sha256=%s want %s", name, got.SHA256, want)
		}
	}
	for _, name := range []string{"vision.onnx", "vision.onnx.data", "embed_tokens.onnx", "embed_tokens.onnx.data", "decoder.onnx", "decoder.onnx.data"} {
		if _, ok := files["fp16/"+name]; !ok {
			return fmt.Errorf("manifest vlm.files missing fp16/%s", name)
		}
	}
	if len(v.SourceFiles) != len(rep.SourceFiles) {
		return fmt.Errorf("manifest vlm.source_files entries=%d report=%d", len(v.SourceFiles), len(rep.SourceFiles))
	}
	for name, repMeta := range rep.SourceFiles {
		raw, ok := v.SourceFiles[name]
		if !ok {
			return fmt.Errorf("manifest vlm.source_files missing %s", name)
		}
		var m meta
		if err := json.Unmarshal(raw, &m); err != nil {
			return fmt.Errorf("manifest vlm.source_files[%s]: %w", name, err)
		}
		if m.SHA256 != repMeta.SHA256 || m.Bytes != repMeta.Bytes {
			return fmt.Errorf("manifest vlm.source_files[%s] disagrees with report", name)
		}
	}
	return nil
}

type meta struct {
	SHA256 string `json:"sha256"`
	Bytes  int64  `json:"bytes"`
}

func validVerifiedEPs(eps []string) bool {
	return reflect.DeepEqual(eps, []string{"cpu"}) || reflect.DeepEqual(eps, []string{"cpu", "cuda"})
}

func contains(list []string, want string) bool {
	for _, v := range list {
		if v == want {
			return true
		}
	}
	return false
}

func sha256Hex(data []byte) string {
	sum := sha256.Sum256(data)
	return hex.EncodeToString(sum[:])
}
