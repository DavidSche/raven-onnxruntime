package eval

import (
	"encoding/json"
	"strings"
	"testing"
)

func artifactTestFields() map[string]any {
	sha := func(c string) string { return strings.Repeat(c, 64) }
	return map[string]any{
		"report_type":            M1ValidationReportType,
		"schema_version":         1,
		"script":                 m1VisionValidationScript,
		"script_sha256":          sha("c"),
		"exporter_version":       "raven-vlm-onnx-exporter/test",
		"git_head":               strings.Repeat("a", 40),
		"model_id":               "org/model",
		"model_commit":           strings.Repeat("b", 40),
		"model_revision":         "org/model@" + strings.Repeat("b", 40),
		"model_weights_sha256":   sha("d"),
		"weights_sha256":         sha("d"),
		"ort_version":            "1.32.0",
		"execution_provider":     "CPUExecutionProvider",
		"precision":              "fp32",
		"variant":                "fp32",
		"reference_precision":    "fp32",
		"reference_device":       "cpu",
		"graph_contract_version": 3,
		"validation_seed":        7,
		"generated_at_unix":      1766966400,
		"fixture_version":        "vlm-test-fixture-v1",
		"levels":                 []string{"L1", "L2"},
		"sample_ids":             []string{"sample_a", "sample_b"},
		"threshold_version":      "test-thresholds-v1",
		"thresholds": map[string]any{
			"threshold_version": "test-thresholds-v1",
			"L1":                map[string]any{},
		},
		"tokenizer_hashes": map[string]any{"tokenizer.json": sha("e")},
		"processor_hashes": map[string]any{"config.json": sha("f")},
		"source_files": map[string]any{
			"model.safetensors": map[string]any{"sha256": sha("d"), "bytes": nil, "present": false},
			"tokenizer.json":    map[string]any{"sha256": sha("e"), "bytes": 10},
			"config.json":       map[string]any{"sha256": sha("f"), "bytes": 20},
		},
		"env":  map[string]any{"onnxruntime": "1.32.0", "python": "3.10"},
		"pass": true,
		"summary": map[string]any{
			"L1_pass":                             true,
			"L2_pass":                             true,
			"vision_debug_L1_pass":                true,
			"vision_debug_L2_pass":                true,
			"vision_delivery_L1_diagnostics_pass": true,
			"vision_delivery_L2_pass":             true,
		},
	}
}

func artifactTestFieldsFor(reportType string, levels []string) map[string]any {
	fields := artifactTestFields()
	fields["report_type"] = reportType
	fields["levels"] = levels
	switch reportType {
	case M1ValidationReportType:
		switch strings.Join(levels, ",") {
		case "L1,L2":
			fields["script"] = m1VisionValidationScript
		case "L3,L4":
			fields["script"] = m1TextValidationScript
			fields["summary"] = map[string]any{
				"L3_pass":                  true,
				"L4_pass":                  true,
				"embed_tokens_pass":        true,
				"decoder_debug_L3_pass":    true,
				"decoder_debug_L4_pass":    true,
				"decoder_delivery_L3_pass": true,
				"decoder_delivery_L4_pass": true,
				"L3_failed":                []any{},
				"L4_failed":                []any{},
			}
		case "L5":
			fields["script"] = m1E2EValidationScript
			fields["summary"] = map[string]any{
				"checks":        map[string]any{"parse": true, "stop": true},
				"failed_checks": []any{},
				"metrics":       map[string]any{"parse_success": 1.0},
				"thresholds":    map[string]any{"parse_success_min": 1.0},
			}
		}
	case MaskDecoderValidationReportType:
		fields["script"] = maskValidationScript
		fields["cases"] = map[string]any{
			"single": map[string]any{"pass": true, "max_abs": 1e-5},
			"multi":  map[string]any{"pass": true, "max_abs": 2e-5},
		}
		fields["summary"] = map[string]any{
			"pass":          true,
			"failed_cases":  []any{},
			"case_count":    2,
			"max_abs_error": 2e-5,
		}
	}
	return fields
}

func artifactTestRaw(t *testing.T, fields map[string]any) []byte {
	t.Helper()
	raw, err := json.Marshal(fields)
	if err != nil {
		t.Fatalf("marshal artifact report: %v", err)
	}
	return raw
}

func TestValidateReportAcceptsArtifactValidationReports(t *testing.T) {
	cases := []struct {
		reportType string
		levels     []string
		wantScript string
		wantSample int
		wantCases  int
	}{
		{M1ValidationReportType, []string{"L1", "L2"}, m1VisionValidationScript, 2, 0},
		{M1ValidationReportType, []string{"L3", "L4"}, m1TextValidationScript, 2, 0},
		{M1ValidationReportType, []string{"L5"}, m1E2EValidationScript, 2, 0},
		{MaskDecoderValidationReportType, []string{"M6"}, maskValidationScript, 2, 0},
	}
	for _, tc := range cases {
		t.Run(tc.reportType+"/"+strings.Join(tc.levels, ","), func(t *testing.T) {
			fields := artifactTestFieldsFor(tc.reportType, tc.levels)
			for _, opts := range []ReportValidationOptions{{RequireEnvelope: true}, {RequireEnvelope: false}} {
				res, err := ValidateReport(artifactTestRaw(t, fields), opts)
				if err != nil {
					t.Fatalf("valid artifact report rejected (opts=%+v): %v", opts, err)
				}
				if res.ReportType != tc.reportType || res.SchemaVersion != "1" || res.Tool != tc.wantScript ||
					res.HasEnvelope || !res.Pass || res.Precision != "fp32" || res.Samples != tc.wantSample {
					t.Fatalf("summary=%+v", res)
				}
				if strings.Join(res.Levels, ",") != strings.Join(tc.levels, ",") {
					t.Fatalf("levels=%v want %v", res.Levels, tc.levels)
				}
			}
		})
	}
}

func TestValidateReportRejectsArtifactValidationProvenance(t *testing.T) {
	sha := func(c string) string { return strings.Repeat(c, 64) }
	cases := []struct {
		name   string
		mutate func(map[string]any)
		want   string
	}{
		{"unsupported-report-type", func(f map[string]any) { f["report_type"] = "unknown" }, "unsupported report_type"},
		{"schema-version", func(f map[string]any) { f["schema_version"] = 2 }, "schema_version=2"},
		{"missing-script-sha", func(f map[string]any) { delete(f, "script_sha256") }, "script_sha256"},
		{"bad-script-sha", func(f map[string]any) { f["script_sha256"] = "not-a-sha" }, "script_sha256"},
		{"missing-exporter", func(f map[string]any) { delete(f, "exporter_version") }, "exporter_version"},
		{"bad-git-head", func(f map[string]any) { f["git_head"] = "ABC" }, "git_head"},
		{"model-revision-mismatch", func(f map[string]any) { f["model_revision"] = "org/model@wrong" }, "model_revision"},
		{"bad-model-commit", func(f map[string]any) { f["model_commit"] = "xyz" }, "model_commit"},
		{"weights-mismatch", func(f map[string]any) { f["weights_sha256"] = sha("1") }, "does not match model_weights_sha256"},
		{"missing-tokenizer-hashes", func(f map[string]any) { delete(f, "tokenizer_hashes") }, "tokenizer_hashes"},
		{"empty-tokenizer-hashes", func(f map[string]any) { f["tokenizer_hashes"] = map[string]any{} }, ""},
		{"bad-tokenizer-hash", func(f map[string]any) {
			f["tokenizer_hashes"] = map[string]any{"tokenizer.json": "bad"}
		}, "tokenizer_hashes.tokenizer.json"},
		{"missing-processor-hashes", func(f map[string]any) { delete(f, "processor_hashes") }, "processor_hashes"},
		{"missing-source-files", func(f map[string]any) { delete(f, "source_files") }, "source_files"},
		{"source-missing-weights", func(f map[string]any) {
			delete(f["source_files"].(map[string]any), "model.safetensors")
		}, "missing model.safetensors"},
		{"source-weights-mismatch", func(f map[string]any) {
			f["source_files"].(map[string]any)["model.safetensors"] = map[string]any{"sha256": sha("2")}
		}, "source_files.model.safetensors.sha256"},
		{"source-tokenizer-mismatch", func(f map[string]any) {
			f["source_files"].(map[string]any)["tokenizer.json"] = map[string]any{"sha256": sha("3")}
		}, "source_files.tokenizer.json.sha256"},
		{"source-processor-missing", func(f map[string]any) {
			delete(f["source_files"].(map[string]any), "config.json")
		}, "missing processor file"},
		{"unsupported-precision", func(f map[string]any) {
			f["precision"] = "bf16"
			f["variant"] = "bf16"
		}, "unsupported precision"},
		{"variant-mismatch", func(f map[string]any) { f["variant"] = "fp16" }, "does not match precision"},
		{"missing-variant-fp16", func(f map[string]any) {
			f["precision"] = "fp16"
			delete(f, "variant")
		}, "variant"},
		{"graph-contract", func(f map[string]any) { f["graph_contract_version"] = 0 }, "graph_contract_version"},
		{"missing-seed", func(f map[string]any) { delete(f, "validation_seed") }, "validation_seed"},
		{"bad-generated-at", func(f map[string]any) { f["generated_at_unix"] = -1 }, "generated_at_unix"},
		{"missing-fixture-version", func(f map[string]any) { delete(f, "fixture_version") }, "fixture_version"},
		{"missing-levels", func(f map[string]any) { delete(f, "levels") }, "levels"},
		{"empty-levels", func(f map[string]any) { f["levels"] = []any{} }, "levels is empty"},
		{"duplicate-levels", func(f map[string]any) { f["levels"] = []string{"L1", "L1"} }, "duplicate level"},
		{"missing-sample-ids", func(f map[string]any) { delete(f, "sample_ids") }, "sample_ids"},
		{"empty-sample-ids", func(f map[string]any) { f["sample_ids"] = []any{} }, "sample_ids is empty"},
		{"duplicate-sample-ids", func(f map[string]any) { f["sample_ids"] = []string{"a", "a"} }, "duplicate id"},
		{"empty-sample-id", func(f map[string]any) { f["sample_ids"] = []string{""} }, "sample_ids[0] is empty"},
		{"missing-thresholds", func(f map[string]any) { delete(f, "thresholds") }, "thresholds"},
		{"threshold-version-mismatch", func(f map[string]any) {
			f["thresholds"] = map[string]any{"threshold_version": "other"}
		}, "thresholds.threshold_version"},
		{"missing-env", func(f map[string]any) { delete(f, "env") }, "env"},
		{"env-ort-mismatch", func(f map[string]any) {
			f["env"] = map[string]any{"onnxruntime": "1.31.0"}
		}, "env.onnxruntime"},
		{"pass-false", func(f map[string]any) { f["pass"] = false }, "pass is false"},
		{"pass-missing", func(f map[string]any) { delete(f, "pass") }, "pass"},
		{"envelope-field", func(f map[string]any) { f["envelope_version"] = ReportEnvelopeVersion }, "must not include evaluation report envelope fields"},
		{"missing-reference-device", func(f map[string]any) { delete(f, "reference_device") }, "reference_device"},
		{"levels-script-mismatch", func(f map[string]any) { f["script"] = m1TextValidationScript }, "does not match levels"},
		{"levels-unsupported", func(f map[string]any) { f["levels"] = []string{"L1"} }, "unsupported levels"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			fields := artifactTestFields()
			tc.mutate(fields)
			_, err := ValidateReport(artifactTestRaw(t, fields), ReportValidationOptions{RequireEnvelope: true})
			if err == nil {
				t.Fatal("expected validation error")
			}
			if tc.want != "" && !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("err=%v want substring %q", err, tc.want)
			}
		})
	}
}

func TestValidateReportRejectsArtifactValidationSummaryContradictions(t *testing.T) {
	cases := []struct {
		name       string
		reportType string
		levels     []string
		mutate     func(map[string]any)
		want       string
	}{
		{"vision-l1-failed", M1ValidationReportType, []string{"L1", "L2"}, func(f map[string]any) {
			f["summary"].(map[string]any)["L1_pass"] = false
		}, "L1_pass is false"},
		{"vision-missing-subpass", M1ValidationReportType, []string{"L1", "L2"}, func(f map[string]any) {
			delete(f["summary"].(map[string]any), "vision_delivery_L2_pass")
		}, "vision_delivery_L2_pass"},
		{"text-failed-cases", M1ValidationReportType, []string{"L3", "L4"}, func(f map[string]any) {
			f["summary"].(map[string]any)["L3_failed"] = []any{"case1"}
		}, "L3_failed must be empty"},
		{"text-missing-embed", M1ValidationReportType, []string{"L3", "L4"}, func(f map[string]any) {
			delete(f["summary"].(map[string]any), "embed_tokens_pass")
		}, "embed_tokens_pass"},
		{"e2e-check-failed", M1ValidationReportType, []string{"L5"}, func(f map[string]any) {
			f["summary"].(map[string]any)["checks"].(map[string]any)["stop"] = false
		}, "checks.stop is false"},
		{"e2e-failed-checks-nonempty", M1ValidationReportType, []string{"L5"}, func(f map[string]any) {
			f["summary"].(map[string]any)["failed_checks"] = []any{"parse"}
		}, "failed_checks must be empty"},
		{"e2e-empty-metrics", M1ValidationReportType, []string{"L5"}, func(f map[string]any) {
			f["summary"].(map[string]any)["metrics"] = map[string]any{}
		}, "metrics is empty"},
		{"e2e-empty-checks", M1ValidationReportType, []string{"L5"}, func(f map[string]any) {
			f["summary"].(map[string]any)["checks"] = map[string]any{}
		}, "checks is empty"},
		{"mask-wrong-levels", MaskDecoderValidationReportType, []string{"L5"}, func(f map[string]any) {}, "unsupported levels"},
		{"mask-case-failed", MaskDecoderValidationReportType, []string{"M6"}, func(f map[string]any) {
			f["cases"].(map[string]any)["single"].(map[string]any)["pass"] = false
		}, "cases.single.pass is false"},
		{"mask-case-missing-pass", MaskDecoderValidationReportType, []string{"M6"}, func(f map[string]any) {
			delete(f["cases"].(map[string]any)["single"].(map[string]any), "pass")
		}, "cases.single.pass is missing"},
		{"mask-summary-failed", MaskDecoderValidationReportType, []string{"M6"}, func(f map[string]any) {
			f["summary"].(map[string]any)["pass"] = false
		}, "summary.pass is false"},
		{"mask-failed-cases", MaskDecoderValidationReportType, []string{"M6"}, func(f map[string]any) {
			f["summary"].(map[string]any)["failed_cases"] = []any{"single"}
		}, "failed_cases must be empty"},
		{"mask-case-count", MaskDecoderValidationReportType, []string{"M6"}, func(f map[string]any) {
			f["summary"].(map[string]any)["case_count"] = 3
		}, "does not match cases length"},
		{"mask-empty-cases", MaskDecoderValidationReportType, []string{"M6"}, func(f map[string]any) {
			f["cases"] = map[string]any{}
			f["summary"].(map[string]any)["case_count"] = 0
		}, "cases is empty"},
		{"mask-script-mismatch", MaskDecoderValidationReportType, []string{"M6"}, func(f map[string]any) {
			f["script"] = m1VisionValidationScript
		}, "does not match report type"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			fields := artifactTestFieldsFor(tc.reportType, tc.levels)
			tc.mutate(fields)
			_, err := ValidateReport(artifactTestRaw(t, fields), ReportValidationOptions{RequireEnvelope: true})
			if err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("err=%v want substring %q", err, tc.want)
			}
		})
	}
}
