package main

import (
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/DavidSche/raven-onnxruntime/vision/protocoleval"
)

func repoRoot(t *testing.T) string {
	t.Helper()
	root, err := filepath.Abs(filepath.Join("..", "..", ".."))
	if err != nil {
		t.Fatalf("abs repo root: %v", err)
	}
	if _, err := os.Stat(filepath.Join(root, filepath.FromSlash(fixtureRelPath))); err != nil {
		t.Skipf("phase66 fixture not present: %v", err)
	}
	return root
}

func realEvidence(t *testing.T, root string) ([]byte, []byte) {
	t.Helper()
	fixtureRaw, err := os.ReadFile(filepath.Join(root, filepath.FromSlash(fixtureRelPath)))
	if err != nil {
		t.Fatalf("read fixture: %v", err)
	}
	reportRaw, err := os.ReadFile(filepath.Join(root, filepath.FromSlash(reportRelPath)))
	if err != nil {
		t.Fatalf("read report: %v", err)
	}
	return fixtureRaw, reportRaw
}

func writeTempRepo(t *testing.T, fixtureRaw, reportRaw []byte) string {
	t.Helper()
	root := t.TempDir()
	writeTempFile(t, root, fixtureRelPath, fixtureRaw)
	writeTempFile(t, root, reportRelPath, reportRaw)
	return root
}

func writeTempFile(t *testing.T, root, rel string, raw []byte) {
	t.Helper()
	path := filepath.Join(root, filepath.FromSlash(rel))
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		t.Fatalf("mkdir: %v", err)
	}
	if err := os.WriteFile(path, raw, 0o644); err != nil {
		t.Fatalf("write %s: %v", rel, err)
	}
}

func TestValidateRealFrozenEvidence(t *testing.T) {
	root := repoRoot(t)
	stats, err := validateRepo(root)
	if err != nil {
		t.Fatalf("validateRepo: %v", err)
	}
	if stats.Cases != 5 || stats.GTRegionCount != 11 || stats.PredRegionCount != 10 {
		t.Fatalf("stats cases=%d gt=%d pred=%d", stats.Cases, stats.GTRegionCount, stats.PredRegionCount)
	}
	if stats.PolygonTP05 != 10 || stats.PolygonFP05 != 0 || stats.PolygonFN05 != 1 {
		t.Fatalf("polygon@0.5=%d/%d/%d", stats.PolygonTP05, stats.PolygonFP05, stats.PolygonFN05)
	}
	if stats.PolygonTP075 != 9 || stats.PolygonFP075 != 1 || stats.PolygonFN075 != 2 {
		t.Fatalf("polygon@0.75=%d/%d/%d", stats.PolygonTP075, stats.PolygonFP075, stats.PolygonFN075)
	}
	if stats.BoxTP05 != 10 || stats.BoxTP075 != 10 {
		t.Fatalf("box tp=%d/%d want 10/10", stats.BoxTP05, stats.BoxTP075)
	}
	if stats.OrderExactCases != 3 || stats.LineExactLines != 9 || stats.WordModes != 3 {
		t.Fatalf("order=%d lines=%d modes=%d", stats.OrderExactCases, stats.LineExactLines, stats.WordModes)
	}
	if stats.FixtureSHA256 != frozenFixtureSHA256 || stats.ReportSHA256 != frozenReportSHA256 {
		t.Fatalf("sha=%s/%s", stats.FixtureSHA256, stats.ReportSHA256)
	}
}

func TestValidateRepoRejectsMutatedFrozenFile(t *testing.T) {
	root := repoRoot(t)
	fixtureRaw, reportRaw := realEvidence(t, root)
	tmp := writeTempRepo(t, fixtureRaw, reportRaw)
	if _, err := validateRepo(tmp); err != nil {
		t.Fatalf("valid temp repo rejected: %v", err)
	}
	reportPath := filepath.Join(tmp, filepath.FromSlash(reportRelPath))
	if err := os.WriteFile(reportPath, append(append([]byte(nil), reportRaw...), '\n'), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := validateRepo(tmp); err == nil {
		t.Fatal("expected appended report byte to be rejected")
	}
	writeTempFile(t, tmp, reportRelPath, reportRaw)
	tampered := append([]byte(nil), reportRaw...)
	tampered[len(tampered)-2] = ' '
	if err := os.WriteFile(reportPath, tampered, 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := validateRepo(tmp); err == nil {
		t.Fatal("expected same-size report mutation to be rejected")
	}
	writeTempFile(t, tmp, reportRelPath, reportRaw)
	fixturePath := filepath.Join(tmp, filepath.FromSlash(fixtureRelPath))
	if err := os.WriteFile(fixturePath, append(append([]byte(nil), fixtureRaw...), ' '), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := validateRepo(tmp); err == nil {
		t.Fatal("expected mutated fixture to be rejected")
	}
}

func TestValidateEvidenceRejectsSemanticMutations(t *testing.T) {
	root := repoRoot(t)
	fixtureRaw, reportRaw := realEvidence(t, root)
	if _, err := validateEvidence(fixtureRaw, reportRaw); err != nil {
		t.Fatalf("baseline evidence rejected: %v", err)
	}
	reportMutations := []struct {
		name   string
		mutate func(map[string]any)
	}{
		{"wrong_schema", func(m map[string]any) { m["schema_version"] = "x" }},
		{"wrong_tool", func(m map[string]any) { m["tool"] = "x" }},
		{"wrong_fixture_path", func(m map[string]any) { m["fixture"] = "x" }},
		{"wrong_fixture_sha", func(m map[string]any) { m["fixture_sha256"] = strings.Repeat("0", 64) }},
		{"invalid_generated_at", func(m map[string]any) { m["generated_at"] = "not-rfc3339" }},
		{"unknown_field", func(m map[string]any) { m["unexpected"] = true }},
		{"missing_summary", func(m map[string]any) { delete(m, "summary") }},
		{"tampered_summary", func(m map[string]any) {
			m["summary"].(map[string]any)["polygon_metrics"].([]any)[0].(map[string]any)["tp"] = 99
		}},
		{"tampered_case", func(m map[string]any) {
			m["cases"].([]any)[0].(map[string]any)["reading_order"].(map[string]any)["order_exact"] = false
		}},
		{"tampered_config", func(m map[string]any) {
			m["config"].(map[string]any)["line_match_iou_threshold"] = 0.6
		}},
		{"tampered_word_mode", func(m map[string]any) {
			m["summary"].(map[string]any)["text"].(map[string]any)["word_modes"].([]any)[0].(map[string]any)["mode"] = "word"
		}},
	}
	for _, tc := range reportMutations {
		t.Run(tc.name, func(t *testing.T) {
			raw := mutateJSON(t, reportRaw, tc.mutate)
			if _, err := validateEvidence(fixtureRaw, raw); err == nil {
				t.Fatalf("expected mutation %s to be rejected", tc.name)
			}
		})
	}
	t.Run("trailing_data", func(t *testing.T) {
		raw := append(append([]byte(nil), reportRaw...), []byte("{}")...)
		if _, err := validateEvidence(fixtureRaw, raw); err == nil {
			t.Fatal("expected trailing JSON to be rejected")
		}
	})
	t.Run("malformed_json", func(t *testing.T) {
		if _, err := validateEvidence(fixtureRaw, []byte(`{"schema_version":`)); err == nil {
			t.Fatal("expected malformed JSON to be rejected")
		}
	})
	t.Run("fixture_mutated", func(t *testing.T) {
		raw := mutateJSON(t, fixtureRaw, func(m map[string]any) {
			m["cases"].([]any)[0].(map[string]any)["gt_regions"].([]any)[0].(map[string]any)["text"] = "x"
		})
		if _, err := validateEvidence(raw, reportRaw); err == nil {
			t.Fatal("expected mutated fixture to be rejected")
		}
	})
}

func TestValidateShapeRejectsThinFixture(t *testing.T) {
	sq := protocoleval.OCRPolygon{{0.1, 0.1}, {0.5, 0.1}, {0.5, 0.5}, {0.1, 0.5}}
	cases := []protocoleval.OCRGeometryCase{{
		ID: "only", ImageWidth: 100, ImageHeight: 100,
		GTRegions: []protocoleval.OCRRegion{{Text: "a", Line: 1, Polygon: sq}},
	}}
	res, err := protocoleval.EvaluateOCRExtended(cases, protocoleval.DefaultOCRExtendedConfig())
	if err != nil {
		t.Fatalf("EvaluateOCRExtended: %v", err)
	}
	if err := validateShape(res); err == nil {
		t.Fatal("expected thin fixture coverage to fail shape validation")
	}
}

func TestRunExitCodes(t *testing.T) {
	root := repoRoot(t)
	var stdout, stderr bytes.Buffer
	if code := run([]string{"-repo-root", root}, &stdout, &stderr); code != 0 {
		t.Fatalf("run code=%d stderr=%q", code, stderr.String())
	}
	if !strings.Contains(stdout.String(), "vlm66ocrprotocheck: OK cases=5") {
		t.Fatalf("unexpected stdout=%q", stdout.String())
	}
	stdout.Reset()
	stderr.Reset()
	if code := run([]string{"-repo-root", t.TempDir()}, &stdout, &stderr); code != 1 {
		t.Fatalf("missing repo code=%d want 1", code)
	}
	stdout.Reset()
	stderr.Reset()
	if code := run([]string{"extra"}, &stdout, &stderr); code != 2 {
		t.Fatalf("extra arg code=%d want 2", code)
	}
}

func mutateJSON(t *testing.T, raw []byte, fn func(map[string]any)) []byte {
	t.Helper()
	var m map[string]any
	if err := json.Unmarshal(raw, &m); err != nil {
		t.Fatalf("unmarshal JSON: %v", err)
	}
	fn(m)
	out, err := json.Marshal(m)
	if err != nil {
		t.Fatalf("marshal JSON: %v", err)
	}
	return out
}
