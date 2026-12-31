package main

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

const (
	frozenReportRel   = "../out/cuda-report-fp16-L5-e2e.json"
	frozenReportSHA   = "671b352fc28c3cbb63c23a6f2b136549e7a95f67d5df5ff39dacd1c85c9e4306"
	frozenManifestRel = "../../../models/vlm/qwen3-vl-4b-onnx/manifest.json"
	frozenManifestSHA = "5d71b0191a5333f1ddebdee2f28aa631abf7ce353706dd0ac662e4ab58f3d782"
)

func loadFrozen(t *testing.T) (*report, []byte, string) {
	t.Helper()
	rep, raw, sha, err := loadReport(frozenReportRel)
	if err != nil {
		t.Fatalf("loadReport: %v", err)
	}
	return rep, raw, sha
}

func TestFrozenReportPassesAndSHA(t *testing.T) {
	rep, _, sha := loadFrozen(t)
	if err := validateReport(rep); err != nil {
		t.Fatalf("validateReport: %v", err)
	}
	if sha != frozenReportSHA {
		t.Fatalf("frozen report sha256=%s want %s", sha, frozenReportSHA)
	}
	if rep.CUDA.Benchmark.Repeat != 3 || rep.CPUBaseline.Benchmark.Repeat != 3 {
		t.Fatalf("benchmark repeat unexpected: %+v", rep)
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
		{"report_type", func(d map[string]any) { d["report_type"] = "bad" }, "schema/report_type"},
		{"method", func(d map[string]any) { d["method"] = "offline" }, "method="},
		{"generated_at", func(d map[string]any) { d["generated_at"] = "not-a-time" }, "generated_at"},
		{"base_manifest", func(d map[string]any) { d["base_manifest_sha256"] = strings.Repeat("0", 64) }, "base_manifest_sha256"},
		{"pass", func(d map[string]any) { d["pass"] = false }, "pass=false"},
		{"model_weights", func(d map[string]any) { d["model"].(map[string]any)["weights_sha256"] = strings.Repeat("a", 64) }, "model block"},
		{"model_export", func(d map[string]any) {
			d["model"].(map[string]any)["source_export_record_sha256"] = strings.Repeat("a", 64)
		}, "model block"},
		{"fixture_raw", func(d map[string]any) {
			d["fixture"].(map[string]any)["image_raw_rgb_sha256"] = strings.Repeat("b", 64)
		}, "fixture hashes"},
		{"fixture_png", func(d map[string]any) { d["fixture"].(map[string]any)["fixture_png_sha256"] = strings.Repeat("b", 64) }, "fixture hashes"},
		{"fixture_tokens", func(d map[string]any) { d["fixture"].(map[string]any)["frozen_e2e_tokens"] = []any{1, 2, 3} }, "fixture shapes/tokens"},
		{"fixture_shape", func(d map[string]any) { d["fixture"].(map[string]any)["frozen_input_ids_shape"] = []any{1, 87} }, "fixture shapes/tokens"},
		{"cuda_tokens", func(d map[string]any) {
			d["cuda"].(map[string]any)["validation"].(map[string]any)["tokens"] = []any{1986, 2168, 1}
		}, "cuda validation tokens"},
		{"cuda_exact", func(d map[string]any) {
			d["cuda"].(map[string]any)["validation"].(map[string]any)["exact_match"] = false
		}, "cuda validation tokens"},
		{"cuda_prompt_tokens", func(d map[string]any) {
			d["cuda"].(map[string]any)["validation"].(map[string]any)["prompt_tokens"] = 97
		}, "cuda validation block"},
		{"cuda_image_tokens", func(d map[string]any) {
			d["cuda"].(map[string]any)["validation"].(map[string]any)["image_tokens"] = 71
		}, "cuda validation block"},
		{"cuda_finish", func(d map[string]any) {
			d["cuda"].(map[string]any)["validation"].(map[string]any)["finish_reason"] = "eos"
		}, "cuda validation block"},
		{"cuda_pass", func(d map[string]any) {
			d["cuda"].(map[string]any)["validation"].(map[string]any)["pass"] = false
		}, "cuda validation block"},
		{"cuda_provider", func(d map[string]any) {
			d["cuda"].(map[string]any)["execution"].(map[string]any)["provider"] = "cpu"
		}, "cuda execution block"},
		{"cuda_strict", func(d map[string]any) {
			d["cuda"].(map[string]any)["execution"].(map[string]any)["strict_ep"] = false
		}, "cuda execution block"},
		{"cuda_cuda_init", func(d map[string]any) {
			d["cuda"].(map[string]any)["execution"].(map[string]any)["cuda_initialized"] = false
		}, "cuda execution block"},
		{"cuda_embed_provider", func(d map[string]any) {
			d["cuda"].(map[string]any)["execution"].(map[string]any)["embed_provider"] = "cuda"
		}, "cuda execution block"},
		{"cuda_artifact_id", func(d map[string]any) {
			d["cuda"].(map[string]any)["execution"].(map[string]any)["model_artifact_id"] = "bad"
		}, "cuda execution block"},
		{"cuda_hash_verify", func(d map[string]any) {
			d["cuda"].(map[string]any)["execution"].(map[string]any)["hash_verify_enabled"] = false
		}, "cuda execution block"},
		{"cuda_init_seconds", func(d map[string]any) {
			d["cuda"].(map[string]any)["execution"].(map[string]any)["session_init_seconds"] = 0.0
		}, "cuda execution block"},
		{"cuda_wall", func(d map[string]any) {
			d["cuda"].(map[string]any)["validation"].(map[string]any)["wall_seconds"] = -1.0
		}, "cuda validation block"},
		{"cuda_bench_repeat", func(d map[string]any) {
			d["cuda"].(map[string]any)["benchmark"].(map[string]any)["repeat"] = 2
		}, "benchmark repeat/runs"},
		{"cuda_bench_tokens", func(d map[string]any) {
			d["cuda"].(map[string]any)["benchmark"].(map[string]any)["runs"].([]any)[0].(map[string]any)["tokens"] = []any{1, 2, 3}
		}, "benchmark run 0"},
		{"cuda_bench_median", func(d map[string]any) {
			d["cuda"].(map[string]any)["benchmark"].(map[string]any)["median_wall_seconds"] = 99.0
		}, "benchmark medians"},
		{"cpu_provider", func(d map[string]any) {
			d["cpu_baseline"].(map[string]any)["execution"].(map[string]any)["provider"] = "cuda"
		}, "cpu_baseline execution block"},
		{"cpu_cuda_init", func(d map[string]any) {
			d["cpu_baseline"].(map[string]any)["execution"].(map[string]any)["cuda_initialized"] = true
		}, "cpu_baseline execution block"},
		{"cpu_strict", func(d map[string]any) {
			d["cpu_baseline"].(map[string]any)["execution"].(map[string]any)["strict_ep"] = true
		}, "cpu_baseline execution block"},
		{"cpu_tokens", func(d map[string]any) {
			d["cpu_baseline"].(map[string]any)["validation"].(map[string]any)["tokens"] = []any{1986, 2168, 7951}
		}, "cpu_baseline validation tokens"},
		{"limitations_empty", func(d map[string]any) { d["limitations"] = []any{} }, "limitations entries"},
		{"limitations_disclosure", func(d map[string]any) {
			d["limitations"] = []any{"a", "b", "c", "d", "e"}
		}, "INT8/INT4"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			raw := mutateReport(t, tc.mutate)
			path := filepath.Join(t.TempDir(), "report.json")
			if err := os.WriteFile(path, raw, 0o644); err != nil {
				t.Fatal(err)
			}
			rep, _, _, err := loadReport(path)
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
	if _, _, _, err := loadReport(path); err == nil || !strings.Contains(err.Error(), `unknown field "unexpected"`) {
		t.Fatalf("extra field error=%v", err)
	}
	base := mutateReport(t, func(map[string]any) {})
	trail := filepath.Join(t.TempDir(), "trail.json")
	if err := os.WriteFile(trail, append(append([]byte(nil), base...), []byte(` {"x":1}`)...), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, _, _, err := loadReport(trail); err == nil || !strings.Contains(err.Error(), "trailing") {
		t.Fatalf("trailing JSON error=%v", err)
	}
}

func manifestDoc(rep *report, reportSHA string, reportBytes int64) map[string]any {
	files := map[string]any{
		"validation-report-fp16-L5-e2e.json":      map[string]any{"sha256": phase34ReportSHA, "bytes": phase34ReportBytes},
		"validation-report-fp16-cuda-L5-e2e.json": map[string]any{"sha256": reportSHA, "bytes": reportBytes},
		"export_record_fp16.json":                 map[string]any{"sha256": exportRecordSHA, "bytes": 240144},
	}
	for _, name := range []string{"vision.onnx", "vision.onnx.data", "embed_tokens.onnx", "embed_tokens.onnx.data", "decoder.onnx", "decoder.onnx.data"} {
		files["fp16/"+name] = map[string]any{"sha256": strings.Repeat("1", 64), "bytes": 1}
	}
	for i := 0; i < 9; i++ {
		files["filler_"+string(rune('a'+i))+".json"] = map[string]any{"sha256": strings.Repeat("2", 64), "bytes": 1}
	}
	sourceFiles := map[string]any{"config.json": map[string]any{"sha256": strings.Repeat("3", 64), "bytes": 1}}
	for i := 1; i < 10; i++ {
		sourceFiles["src_"+string(rune('a'+i))+".json"] = map[string]any{"sha256": strings.Repeat("4", 64), "bytes": 1}
	}
	return map[string]any{
		"format_version": "1.0",
		"model_type":     "vlm",
		"model_version":  expectedManifestV,
		"sub_models": map[string]any{
			"vision": "fp16/vision.onnx", "embed_tokens": "fp16/embed_tokens.onnx", "decoder": "fp16/decoder.onnx",
		},
		"params": map[string]any{"precision": "fp16"},
		"vlm": map[string]any{
			"schema_version":         1,
			"model_family":           modelFamily,
			"model_revision":         modelRevision,
			"weights_sha256":         weightsSHA256,
			"graph_contract_version": graphContractInt,
			"exporter_version":       exporterVersion,
			"quantization": map[string]any{
				"active_variant": "fp16",
				"variants": map[string]any{
					"fp16": map[string]any{
						"profile": "fp16", "weight_dtype": "float16", "activation_dtype": "float16",
						"quantized": false, "verified": true,
						"verified_execution_providers": []string{"cpu", "cuda"},
						"validation_report":            "validation-report-fp16-L5-e2e.json",
					},
				},
			},
			"runtime_compat": map[string]any{
				"min_ort_version": "1.32.0", "ort_api_version": 32,
				"platforms": []string{"windows-x64"}, "eps_verified": []string{"cpu", "cuda"},
				"strict_ep_fallback_disabled": true,
				"ep_notes":                    "CPU and CUDAExecutionProvider validated; INT8/INT4 remain unverified.",
			},
			"capabilities": map[string]any{
				"tasks": []string{"image_qa"}, "task_evidence": map[string]any{"image_qa": []string{"small_96x64_e2e_greedy_3_tokens"}},
				"single_image_only": true, "video": false, "multi_turn": false,
				"mask_decoder": false, "object_hidden_pre_norm": false,
				"verified_precisions": []string{"fp16"}, "graph_layouts": []string{"separate-embedding"},
			},
			"text": map[string]any{
				"hidden_size": 2560, "num_layers": 36, "vocab_size": 151936,
				"pad_token_id": 151643, "image_token_id": 151655, "obj_token_id": -1,
			},
			"graphs": map[string]any{
				"embedding_mode": "separate",
				"variants": map[string]any{"fp16": map[string]any{
					"vision": "fp16/vision.onnx", "embed": "fp16/embed_tokens.onnx", "decoder": "fp16/decoder.onnx",
				}},
			},
			"validation": map[string]any{
				"threshold_version":          thresholdVersion,
				"variant_threshold_versions": map[string]any{"fp16": thresholdVersion},
				"reports": map[string]any{
					"fp16_L5_e2e": map[string]any{
						"path": "validation-report-fp16-L5-e2e.json", "sha256": phase34ReportSHA, "bytes": phase34ReportBytes,
						"levels": []string{"L1", "L2", "L3", "L4", "L5"}, "precision": "fp16", "pass": true,
						"threshold_version": thresholdVersion, "script": "tools/vlm_m34/qwen3vl4b/03_validate.py",
						"schema": "m34-qwen3vl-4b-validation-report-v1", "report_type": "vlm_m34_qwen3vl_4b_validation",
						"source_export_record_sha256": exportRecordSHA, "execution_provider": "CPUExecutionProvider",
						"onnxruntime_version": ortVersion,
					},
					"fp16_L5_e2e_cuda": map[string]any{
						"path": "validation-report-fp16-cuda-L5-e2e.json", "sha256": reportSHA, "bytes": reportBytes,
						"levels": []string{"L5"}, "precision": "fp16", "pass": true,
						"threshold_version": thresholdVersion, "script": "tools/vlm_m35/qwen3vl4bcuda",
						"schema": reportSchema, "report_type": reportType,
						"source_export_record_sha256": exportRecordSHA, "execution_provider": "CUDAExecutionProvider",
						"onnxruntime_version": ortVersion, "generated_at": rep.GeneratedAt,
						"cuda_greedy_exact": 1.0, "cuda_e2e_steps": 3, "cpu_greedy_exact": 1.0,
					},
				},
			},
			"files":        files,
			"source_files": sourceFiles,
		},
	}
}

func buildManifest(t *testing.T, rep *report, reportSHA string, reportBytes int64) *manifestFile {
	t.Helper()
	raw, err := json.Marshal(manifestDoc(rep, reportSHA, reportBytes))
	if err != nil {
		t.Fatal(err)
	}
	m, err := parseManifest(raw)
	if err != nil {
		t.Fatal(err)
	}
	return m
}

func mutateManifestEntry(t *testing.T, m *manifestFile, key string, mutate func(map[string]any)) {
	t.Helper()
	raw := m.VLM.Validation.Reports[key]
	var doc map[string]any
	if err := json.Unmarshal(raw, &doc); err != nil {
		t.Fatal(err)
	}
	mutate(doc)
	out, err := json.Marshal(doc)
	if err != nil {
		t.Fatal(err)
	}
	m.VLM.Validation.Reports[key] = out
}

func TestManifestBinding(t *testing.T) {
	rep, raw, sha := loadFrozen(t)
	if err := validateReport(rep); err != nil {
		t.Fatal(err)
	}
	size := int64(len(raw))
	m := buildManifest(t, rep, sha, size)
	if err := bindManifest(rep, sha, size, m); err != nil {
		t.Fatalf("bindManifest: %v", err)
	}
	mutations := []struct {
		name string
		mod  func(*manifestFile, *testing.T)
		want string
	}{
		{"format", func(m *manifestFile, _ *testing.T) { m.FormatVersion = "2.0" }, "format/model_type"},
		{"model_version", func(m *manifestFile, _ *testing.T) { m.ModelVersion = "1.0.0" }, "model_version"},
		{"precision", func(m *manifestFile, _ *testing.T) { m.Params.Precision = "fp32" }, "params/sub_models"},
		{"mask_decoder", func(m *manifestFile, _ *testing.T) { m.SubModels["mask_decoder"] = "fp16/mask.onnx" }, "mask_decoder"},
		{"family", func(m *manifestFile, _ *testing.T) { m.VLM.ModelFamily = "other" }, "model identity"},
		{"active_variant", func(m *manifestFile, _ *testing.T) { m.VLM.Quantization.ActiveVariant = "fp32" }, "active_variant"},
		{"variant_eps", func(m *manifestFile, _ *testing.T) {
			v := m.VLM.Quantization.Variants["fp16"]
			v.VerifiedEPs = []string{"cpu"}
			m.VLM.Quantization.Variants["fp16"] = v
		}, "verified_execution_providers"},
		{"runtime_eps", func(m *manifestFile, _ *testing.T) { m.VLM.RuntimeCompat.EPsVerified = []string{"cpu"} }, "runtime_compat"},
		{"ep_notes", func(m *manifestFile, _ *testing.T) { m.VLM.RuntimeCompat.EPNotes = "no cuda note" }, "ep_notes"},
		{"tasks", func(m *manifestFile, _ *testing.T) { m.VLM.Capabilities.Tasks = []string{"detection"} }, "capabilities"},
		{"mask_cap", func(m *manifestFile, _ *testing.T) { m.VLM.Capabilities.MaskDecoder = true }, "capabilities"},
		{"obj_token", func(m *manifestFile, _ *testing.T) { m.VLM.Text.ObjTokenID = 151657 }, "text geometry"},
		{"graph_path", func(m *manifestFile, _ *testing.T) { m.VLM.Graphs.Variants["fp16"]["decoder"] = "fp16/other.onnx" }, "graph variant"},
		{"old_report_missing", func(m *manifestFile, _ *testing.T) { delete(m.VLM.Validation.Reports, "fp16_L5_e2e") }, "missing fp16_L5_e2e"},
		{"old_report_sha", func(m *manifestFile, t *testing.T) {
			mutateManifestEntry(t, m, "fp16_L5_e2e", func(d map[string]any) { d["sha256"] = strings.Repeat("0", 64) })
		}, "fp16_L5_e2e entry unexpected"},
		{"new_report_missing", func(m *manifestFile, _ *testing.T) { delete(m.VLM.Validation.Reports, "fp16_L5_e2e_cuda") }, "missing fp16_L5_e2e_cuda"},
		{"new_report_sha", func(m *manifestFile, t *testing.T) {
			mutateManifestEntry(t, m, "fp16_L5_e2e_cuda", func(d map[string]any) { d["sha256"] = strings.Repeat("0", 64) })
		}, "fp16_L5_e2e_cuda entry unexpected"},
		{"new_report_levels", func(m *manifestFile, t *testing.T) {
			mutateManifestEntry(t, m, "fp16_L5_e2e_cuda", func(d map[string]any) { d["levels"] = []any{"L1", "L5"} })
		}, "fp16_L5_e2e_cuda entry unexpected"},
		{"new_report_provider", func(m *manifestFile, t *testing.T) {
			mutateManifestEntry(t, m, "fp16_L5_e2e_cuda", func(d map[string]any) { d["execution_provider"] = "CPUExecutionProvider" })
		}, "fp16_L5_e2e_cuda entry unexpected"},
		{"new_report_generated_at", func(m *manifestFile, t *testing.T) {
			mutateManifestEntry(t, m, "fp16_L5_e2e_cuda", func(d map[string]any) { d["generated_at"] = "2026-01-01T00:00:00Z" })
		}, "extended fields"},
		{"new_report_cuda_exact", func(m *manifestFile, t *testing.T) {
			mutateManifestEntry(t, m, "fp16_L5_e2e_cuda", func(d map[string]any) { d["cuda_greedy_exact"] = 0.999 })
		}, "extended fields"},
		{"files_count", func(m *manifestFile, _ *testing.T) { delete(m.VLM.Files, "filler_a.json") }, "files entries=17"},
		{"files_old_report_sha", func(m *manifestFile, _ *testing.T) {
			v := m.VLM.Files["validation-report-fp16-L5-e2e.json"]
			v.SHA256 = strings.Repeat("c", 64)
			m.VLM.Files["validation-report-fp16-L5-e2e.json"] = v
		}, "files[validation-report-fp16-L5-e2e.json]"},
		{"files_new_report_missing", func(m *manifestFile, _ *testing.T) {
			delete(m.VLM.Files, "validation-report-fp16-cuda-L5-e2e.json")
		}, "files missing validation-report-fp16-cuda-L5-e2e.json"},
		{"files_new_report_bytes", func(m *manifestFile, _ *testing.T) {
			v := m.VLM.Files["validation-report-fp16-cuda-L5-e2e.json"]
			v.Bytes = 1
			m.VLM.Files["validation-report-fp16-cuda-L5-e2e.json"] = v
		}, "files[validation-report-fp16-cuda-L5-e2e.json]"},
		{"files_missing_graph", func(m *manifestFile, _ *testing.T) { delete(m.VLM.Files, "fp16/decoder.onnx.data") }, "files missing fp16/decoder.onnx.data"},
		{"source_files_missing", func(m *manifestFile, _ *testing.T) { delete(m.VLM.SourceFiles, "config.json") }, "source_files missing config.json"},
	}
	for _, tc := range mutations {
		t.Run(tc.name, func(t *testing.T) {
			clone := buildManifest(t, rep, sha, size)
			tc.mod(clone, t)
			err := bindManifest(rep, sha, size, clone)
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

func TestFrozenManifestBindingIfPresent(t *testing.T) {
	raw, err := os.ReadFile(frozenManifestRel)
	if os.IsNotExist(err) {
		t.Skip("local 4B artifact manifest not present")
	}
	if err != nil {
		t.Fatal(err)
	}
	gotSHA := sha256Hex(raw)
	if frozenManifestSHA != "5d71b0191a5333f1ddebdee2f28aa631abf7ce353706dd0ac662e4ab58f3d782" && gotSHA != frozenManifestSHA {
		t.Fatalf("frozen updated manifest sha256=%s want %s", gotSHA, frozenManifestSHA)
	}
	rep, repRaw, repSHA := loadFrozen(t)
	if repSHA != frozenReportSHA {
		t.Fatalf("report sha=%s want %s", repSHA, frozenReportSHA)
	}
	m, err := parseManifest(raw)
	if err != nil {
		t.Fatal(err)
	}
	if err := bindManifest(rep, repSHA, int64(len(repRaw)), m); err != nil {
		t.Fatalf("bindManifest(actual): %v", err)
	}
}
