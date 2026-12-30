package main

import (
	"encoding/json"
	"os"
	"path/filepath"
	"testing"
)

func loadReportMap(t *testing.T) map[string]any {
	t.Helper()
	data, err := os.ReadFile(filepath.Join("..", "out", "phase25_vlm_preprocess_parity.json"))
	if err != nil {
		t.Fatalf("read frozen report: %v", err)
	}
	var raw map[string]any
	if err := json.Unmarshal(data, &raw); err != nil {
		t.Fatalf("parse frozen report: %v", err)
	}
	return raw
}

func decodeReport(t *testing.T, raw map[string]any) *parityReport {
	t.Helper()
	data, err := json.Marshal(raw)
	if err != nil {
		t.Fatalf("marshal mutated report: %v", err)
	}
	var r parityReport
	if err := json.Unmarshal(data, &r); err != nil {
		t.Fatalf("unmarshal mutated report: %v", err)
	}
	return &r
}

func TestFrozenReportPasses(t *testing.T) {
	r := decodeReport(t, loadReportMap(t))
	if err := validateReport(r, defaultMaxHFMeanAbs, defaultMinHFCosine, defaultMaxHFIsolatedAbs); err != nil {
		t.Fatalf("frozen report rejected: %v", err)
	}
}

func TestRejectsMutations(t *testing.T) {
	tests := []struct {
		name   string
		mutate func(map[string]any)
	}{
		{
			name: "schema flip",
			mutate: func(m map[string]any) {
				m["schema_version"] = "m25-vlm-preprocess-parity-v0"
			},
		},
		{
			name: "summary cases mismatch",
			mutate: func(m map[string]any) {
				m["summary"].(map[string]any)["cases"] = 19
			},
		},
		{
			name: "summary metric mismatch",
			mutate: func(m map[string]any) {
				m["summary"].(map[string]any)["hf_default_whole_pipeline_max_mean_abs"] = 0.0036
			},
		},
		{
			name: "decision flip",
			mutate: func(m map[string]any) {
				m["decision"].(map[string]any)["go_pipeline_changed"] = true
			},
		},
		{
			name: "pillow contract not exact",
			mutate: func(m map[string]any) {
				cases := m["cases"].([]any)
				cases[0].(map[string]any)["pillow_contract_exact_match"] = false
			},
		},
		{
			name: "decode-isolated residual",
			mutate: func(m map[string]any) {
				cases := m["cases"].([]any)
				diff := cases[0].(map[string]any)["go_decode_isolated_diff_vs_pillow_contract"].(map[string]any)
				diff["max_abs"] = 0.0001
			},
		},
		{
			name: "fixture hf mismatch",
			mutate: func(m map[string]any) {
				cases := m["cases"].([]any)
				for _, c := range cases {
					cm := c.(map[string]any)
					if cm["is_fixture"].(bool) {
						cm["hf_default_byte_match"] = false
						break
					}
				}
			},
		},
		{
			name: "invalid manifest sha",
			mutate: func(m map[string]any) {
				m["manifest_sha256"] = "not-a-sha"
			},
		},
		{
			name: "fixture list count mismatch",
			mutate: func(m map[string]any) {
				f := m["fixtures"].([]any)
				m["fixtures"] = f[:len(f)-1]
			},
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			raw := loadReportMap(t)
			tc.mutate(raw)
			r := decodeReport(t, raw)
			if err := validateReport(r, defaultMaxHFMeanAbs, defaultMinHFCosine, defaultMaxHFIsolatedAbs); err == nil {
				t.Fatalf("expected rejection for %s", tc.name)
			}
		})
	}
}
