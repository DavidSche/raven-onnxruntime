package main

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

const frozenReportRel = "../out/validation-report-fp16-L5-e2e.json"

func loadFrozenReport(t *testing.T) (*validatedReport, []byte, string) {
	t.Helper()
	rep, raw, err := loadReport(frozenReportRel)
	if err != nil {
		t.Fatalf("loadReport: %v", err)
	}
	return rep, raw, sha256Hex(raw)
}

func TestFrozenReportPassesAndSHA(t *testing.T) {
	rep, _, got := loadFrozenReport(t)
	if err := validateReport(rep); err != nil {
		t.Fatalf("validateReport: %v", err)
	}
	const wantSHA = "c1eb99ec3dbdf4aafa49d35e3972a7b8f83b07a20df3baa2bd42b792bd807cff"
	if got != wantSHA {
		t.Fatalf("frozen report sha256=%s want %s", got, wantSHA)
	}
	if rep.stagesMetrics == nil || rep.stagesMetrics.E2E.GreedyExact != 1.0 {
		t.Fatalf("stages not parsed: %+v", rep.stagesMetrics)
	}
}

func mutateReport(t *testing.T, mutate func(map[string]any)) []byte {
	t.Helper()
	raw, err := os.ReadFile(frozenReportRel)
	if err != nil {
		t.Fatal(err)
	}
	var doc map[string]any
	if err := json.Unmarshal(raw, &doc); err != nil {
		t.Fatal(err)
	}
	mutate(doc)
	out, err := json.Marshal(doc)
	if err != nil {
		t.Fatal(err)
	}
	return out
}

func TestReportMutations(t *testing.T) {
	cases := []struct {
		name   string
		mutate func(map[string]any)
		want   string
	}{
		{"schema", func(d map[string]any) { d["schema"] = "bad" }, "schema/report_type"},
		{"pass", func(d map[string]any) { d["pass"] = false }, "pass=false"},
		{"level", func(d map[string]any) { d["level_pass"].(map[string]any)["L3"] = false }, "level_pass[L3]"},
		{"precision", func(d map[string]any) { d["precision"] = "fp32" }, "precision/dtype"},
		{"weights", func(d map[string]any) { d["weights_sha256"] = strings.Repeat("0", 64) }, "weights_sha256"},
		{"graph_contract", func(d map[string]any) { d["graph_contract_version"] = 2 }, "graph_contract_version"},
		{"provider", func(d map[string]any) { d["execution_provider"] = "CUDAExecutionProvider" }, "execution provider"},
		{"export_record", func(d map[string]any) { d["source_export_record_sha256"] = strings.Repeat("a", 64) }, "source_export_record_sha256"},
		{"limitations", func(d map[string]any) { d["limitations"] = []any{} }, "limitations"},
		{"tool_hash", func(d map[string]any) { d["tool_hashes"].(map[string]any)["spec.py"] = "" }, "tool_hashes missing spec.py"},
		{"source_file", func(d map[string]any) {
			d["source_files"].(map[string]any)["config.json"].(map[string]any)["bytes"] = 0
		}, "source_files[config.json] invalid"},
		{"e2e_pass", func(d map[string]any) {
			d["stages"].(map[string]any)["e2e"].(map[string]any)["pass"] = false
		}, "e2e stage"},
		{"e2e_tokens", func(d map[string]any) {
			d["stages"].(map[string]any)["e2e"].(map[string]any)["ort_tokens"] = []any{1986, 2168, 1}
		}, "token mismatch"},
		{"e2e_steps", func(d map[string]any) {
			e := d["stages"].(map[string]any)["e2e"].(map[string]any)
			e["step_records"].([]any)[1].(map[string]any)["match"] = false
		}, "step record 1 inconsistent"},
		{"vision_pass", func(d map[string]any) {
			d["stages"].(map[string]any)["vision"].(map[string]any)["L2"].(map[string]any)["pass"] = false
		}, "vision L1/L2"},
		{"decoder_pass", func(d map[string]any) {
			d["stages"].(map[string]any)["decoder"].(map[string]any)["L4"].(map[string]any)["pass"] = false
		}, "decoder L1_debug/L3/L4"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			raw := mutateReport(t, tc.mutate)
			path := filepath.Join(t.TempDir(), "report.json")
			if err := os.WriteFile(path, raw, 0o644); err != nil {
				t.Fatal(err)
			}
			rep, _, err := loadReport(path)
			if err != nil {
				t.Fatalf("loadReport: %v", err)
			}
			err = validateReport(rep)
			if err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("error=%v want substring %q", err, tc.want)
			}
		})
	}
}

func TestReportClosedSchemaAndTrailingJSON(t *testing.T) {
	raw := mutateReport(t, func(d map[string]any) { d["unexpected"] = true })
	path := filepath.Join(t.TempDir(), "extra.json")
	if err := os.WriteFile(path, raw, 0o644); err != nil {
		t.Fatal(err)
	}
	if _, _, err := loadReport(path); err == nil || !strings.Contains(err.Error(), `unknown field "unexpected"`) {
		t.Fatalf("extra field error=%v", err)
	}
	base := mutateReport(t, func(map[string]any) {})
	trail := filepath.Join(t.TempDir(), "trail.json")
	if err := os.WriteFile(trail, append(append([]byte(nil), base...), []byte(` {"x":1}`)...), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, _, err := loadReport(trail); err == nil || !strings.Contains(err.Error(), "trailing") {
		t.Fatalf("trailing JSON error=%v", err)
	}
}

func buildManifest(t *testing.T, rep *validatedReport, reportSHA string, reportBytes int64) *manifestFile {
	t.Helper()
	var m manifestFile
	m.FormatVersion = "1.0"
	m.ModelType = "vlm"
	m.SubModels.Vision = "fp16/vision.onnx"
	m.SubModels.EmbedTokens = "fp16/embed_tokens.onnx"
	m.SubModels.Decoder = "fp16/decoder.onnx"
	m.Params.Precision = "fp16"
	m.Params.MinPixels = 65536
	m.Params.MaxPixels = 16777216
	m.VLM.SchemaVersion = 1
	m.VLM.ModelFamily = modelFamily
	m.VLM.ModelRevision = modelRevision
	m.VLM.WeightsSHA256 = weightsSHA256
	m.VLM.GraphContractVersion = graphContractVer
	m.VLM.ExporterVersion = exporterVersion
	m.VLM.Quantization.ActiveVariant = "fp16"
	m.VLM.Quantization.Variants = map[string]struct {
		Profile          string   `json:"profile"`
		WeightDtype      string   `json:"weight_dtype"`
		ActivationDtype  string   `json:"activation_dtype"`
		Quantized        bool     `json:"quantized"`
		Verified         bool     `json:"verified"`
		VerifiedEPs      []string `json:"verified_execution_providers"`
		ValidationReport string   `json:"validation_report"`
	}{
		"fp16": {Profile: "fp16", WeightDtype: "float16", ActivationDtype: "float16", Verified: true, VerifiedEPs: []string{"cpu"}, ValidationReport: "validation-report-fp16-L5-e2e.json"},
	}
	m.VLM.RuntimeCompat.MinORTVersion = reportORTVersion
	m.VLM.RuntimeCompat.ORTApiVersion = 32
	m.VLM.RuntimeCompat.Platforms = []string{"windows-x64"}
	m.VLM.RuntimeCompat.EPsVerified = []string{"cpu"}
	m.VLM.Capabilities.Tasks = []string{"image_qa"}
	m.VLM.Capabilities.SingleImageOnly = true
	m.VLM.Capabilities.VerifiedPrecisions = []string{"fp16"}
	m.VLM.Capabilities.GraphLayouts = []string{"separate-embedding"}
	m.VLM.Text.HiddenSize = 2560
	m.VLM.Text.NumLayers = 36
	m.VLM.Text.VocabSize = 151936
	m.VLM.Text.PadTokenID = 151643
	m.VLM.Text.ImageTokenID = 151655
	m.VLM.Text.ObjTokenID = -1
	m.VLM.Graphs.EmbeddingMode = "separate"
	m.VLM.Graphs.Variants = map[string]struct {
		Vision  string `json:"vision"`
		Embed   string `json:"embed"`
		Decoder string `json:"decoder"`
	}{
		"fp16": {Vision: "fp16/vision.onnx", Embed: "fp16/embed_tokens.onnx", Decoder: "fp16/decoder.onnx"},
	}
	m.VLM.Validation.ThresholdVersion = thresholdVersion
	m.VLM.Validation.VariantThresholdVersion = map[string]string{"fp16": thresholdVersion}
	m.VLM.Validation.Reports = map[string]struct {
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
	}{
		"fp16_L5_e2e": {
			Path: "validation-report-fp16-L5-e2e.json", SHA256: reportSHA, Bytes: reportBytes,
			Levels: []string{"L1", "L2", "L3", "L4", "L5"}, Precision: "fp16", Pass: true,
			ThresholdVersion: thresholdVersion, Script: "tools/vlm_m34/qwen3vl4b/03_validate.py",
			Schema: reportSchema, ReportType: reportType, ExportRecordSHA: rep.SourceExportRecordSHA,
			ExecutionProvider: reportExecProvider, ORTVersion: reportORTVersion,
		},
	}
	m.VLM.Files = map[string]struct {
		SHA256 string `json:"sha256"`
		Bytes  int64  `json:"bytes"`
	}{}
	for _, name := range []string{"validation-report-fp16-L5-e2e.json", "export_record_fp16.json"} {
		sha := reportSHA
		if name == "export_record_fp16.json" {
			sha = rep.SourceExportRecordSHA
		}
		m.VLM.Files[name] = struct {
			SHA256 string `json:"sha256"`
			Bytes  int64  `json:"bytes"`
		}{SHA256: sha, Bytes: 1}
	}
	for _, name := range []string{"vision.onnx", "vision.onnx.data", "embed_tokens.onnx", "embed_tokens.onnx.data", "decoder.onnx", "decoder.onnx.data"} {
		m.VLM.Files["fp16/"+name] = struct {
			SHA256 string `json:"sha256"`
			Bytes  int64  `json:"bytes"`
		}{SHA256: strings.Repeat("b", 64), Bytes: 1}
	}
	m.VLM.SourceFiles = map[string]json.RawMessage{}
	for name, meta := range rep.SourceFiles {
		raw, err := json.Marshal(map[string]any{"sha256": meta.SHA256, "bytes": meta.Bytes})
		if err != nil {
			t.Fatal(err)
		}
		m.VLM.SourceFiles[name] = raw
	}
	return &m
}

func TestManifestBinding(t *testing.T) {
	rep, raw, sha := loadFrozenReport(t)
	if err := validateReport(rep); err != nil {
		t.Fatal(err)
	}
	m := buildManifest(t, rep, sha, int64(len(raw)))
	if err := bindManifest(rep, sha, int64(len(raw)), m); err != nil {
		t.Fatalf("bindManifest: %v", err)
	}
	mutations := []struct {
		name string
		mod  func(*manifestFile)
		want string
	}{
		{"format", func(m *manifestFile) { m.FormatVersion = "2.0" }, "format/model_type"},
		{"precision", func(m *manifestFile) { m.Params.Precision = "fp32" }, "params.precision"},
		{"mask_path", func(m *manifestFile) { m.SubModels.MaskDecoder = "fp16/mask.onnx" }, "mask_decoder"},
		{"family", func(m *manifestFile) { m.VLM.ModelFamily = "other" }, "model identity"},
		{"weights", func(m *manifestFile) { m.VLM.WeightsSHA256 = strings.Repeat("0", 64) }, "model identity"},
		{"active_variant", func(m *manifestFile) { m.VLM.Quantization.ActiveVariant = "fp32" }, "active_variant"},
		{"variant_eps", func(m *manifestFile) {
			v := m.VLM.Quantization.Variants["fp16"]
			v.VerifiedEPs = []string{"cuda"}
			m.VLM.Quantization.Variants["fp16"] = v
		}, "verified_execution_providers"},
		{"eps_verified", func(m *manifestFile) { m.VLM.RuntimeCompat.EPsVerified = []string{"cuda"} }, "runtime_compat"},
		{"tasks", func(m *manifestFile) { m.VLM.Capabilities.Tasks = []string{"detection"} }, "capabilities.tasks"},
		{"mask_cap", func(m *manifestFile) { m.VLM.Capabilities.MaskDecoder = true }, "capability flags"},
		{"obj_token", func(m *manifestFile) { m.VLM.Text.ObjTokenID = 151657 }, "text geometry"},
		{"graph_path", func(m *manifestFile) {
			v := m.VLM.Graphs.Variants["fp16"]
			v.Decoder = "fp16/other.onnx"
			m.VLM.Graphs.Variants["fp16"] = v
		}, "graph variant"},
		{"report_sha", func(m *manifestFile) {
			v := m.VLM.Validation.Reports["fp16_L5_e2e"]
			v.SHA256 = strings.Repeat("0", 64)
			m.VLM.Validation.Reports["fp16_L5_e2e"] = v
		}, "report sha/bytes"},
		{"report_export_sha", func(m *manifestFile) {
			v := m.VLM.Validation.Reports["fp16_L5_e2e"]
			v.ExportRecordSHA = strings.Repeat("a", 64)
			m.VLM.Validation.Reports["fp16_L5_e2e"] = v
		}, "export record sha"},
		{"files_report_sha", func(m *manifestFile) {
			v := m.VLM.Files["validation-report-fp16-L5-e2e.json"]
			v.SHA256 = strings.Repeat("c", 64)
			m.VLM.Files["validation-report-fp16-L5-e2e.json"] = v
		}, "files[validation-report"},
		{"files_missing_graph", func(m *manifestFile) { delete(m.VLM.Files, "fp16/decoder.onnx.data") }, "files missing fp16/decoder.onnx.data"},
		{"source_files_missing", func(m *manifestFile) { delete(m.VLM.SourceFiles, "config.json") }, "source_files entries"},
	}
	for _, tc := range mutations {
		t.Run(tc.name, func(t *testing.T) {
			clone := buildManifest(t, rep, sha, int64(len(raw)))
			tc.mod(clone)
			err := bindManifest(rep, sha, int64(len(raw)), clone)
			if err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("error=%v want substring %q", err, tc.want)
			}
		})
	}
}

func TestRunChecksExpectedSHA(t *testing.T) {
	if err := run(frozenReportRel, "deadbeef", "", ""); err == nil || !strings.Contains(err.Error(), "want deadbeef") {
		t.Fatalf("expected sha mismatch error=%v", err)
	}
	if err := run(frozenReportRel, "", "", "deadbeef"); err == nil || !strings.Contains(err.Error(), "requires -manifest") {
		t.Fatalf("manifest expectation without manifest error=%v", err)
	}
}
