package main

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func TestRunWritesEvaluatedReport(t *testing.T) {
	fixturePath := filepath.Join("..", "fixtures", "ocr_extended_cases.json")
	raw, err := os.ReadFile(fixturePath)
	if err != nil {
		t.Fatalf("read fixture: %v", err)
	}
	outPath := filepath.Join(t.TempDir(), "report.json")
	var stdout, stderr bytes.Buffer
	if code := run([]string{"-fixture", fixturePath, "-out", outPath}, &stdout, &stderr); code != 0 {
		t.Fatalf("run code=%d stderr=%q", code, stderr.String())
	}
	if !strings.Contains(stdout.String(), "cases=5") {
		t.Fatalf("stdout=%q", stdout.String())
	}
	reportRaw, err := os.ReadFile(outPath)
	if err != nil {
		t.Fatalf("read report: %v", err)
	}
	var rep reportFile
	dec := json.NewDecoder(bytes.NewReader(reportRaw))
	dec.DisallowUnknownFields()
	if err := dec.Decode(&rep); err != nil {
		t.Fatalf("decode report: %v", err)
	}
	if rep.SchemaVersion != reportSchemaVersion || rep.Tool != reportTool {
		t.Fatalf("schema/tool=%q/%q", rep.SchemaVersion, rep.Tool)
	}
	if rep.Fixture == "" || len(rep.FixtureSHA256) != 64 {
		t.Fatalf("fixture provenance=%q/%q", rep.Fixture, rep.FixtureSHA256)
	}
	if rep.FixtureSHA256 != sha256Hex(raw) {
		t.Fatalf("fixture sha=%s want %s", rep.FixtureSHA256, sha256Hex(raw))
	}
	if _, err := time.Parse(time.RFC3339, rep.GeneratedAt); err != nil {
		t.Fatalf("generated_at=%q: %v", rep.GeneratedAt, err)
	}
	if len(rep.Cases) != 5 || rep.Summary.Cases != 5 {
		t.Fatalf("cases=%d summary=%d", len(rep.Cases), rep.Summary.Cases)
	}
	if len(rep.Summary.PolygonMetrics) != 2 || len(rep.Summary.Text.WordModes) != 3 {
		t.Fatalf("polygon=%d word_modes=%d", len(rep.Summary.PolygonMetrics), len(rep.Summary.Text.WordModes))
	}
}

func TestRunRejectsInvalidArgumentsAndFixture(t *testing.T) {
	var stdout, stderr bytes.Buffer
	if code := run([]string{"only-one"}, &stdout, &stderr); code != 2 {
		t.Fatalf("missing args code=%d want 2", code)
	}
	stdout.Reset()
	stderr.Reset()
	if code := run([]string{"-fixture", filepath.Join(t.TempDir(), "missing.json"), "-out", filepath.Join(t.TempDir(), "out.json")}, &stdout, &stderr); code != 1 {
		t.Fatalf("missing fixture code=%d want 1", code)
	}
	if _, err := decodeFixture([]byte(`{"schema_version":"m66-vlm-ocr-extended-cases-v1"}`)); err == nil {
		t.Fatal("empty cases accepted")
	}
	if _, err := decodeFixture([]byte(`{"schema_version":"wrong","cases":[{}]}`)); err == nil {
		t.Fatal("wrong schema accepted")
	}
	if _, err := decodeFixture([]byte(`{"schema_version":"m66-vlm-ocr-extended-cases-v1","cases":[{}],"extra":1}`)); err == nil {
		t.Fatal("unknown field accepted")
	}
}

func sha256Hex(raw []byte) string {
	sum := sha256.Sum256(raw)
	return hex.EncodeToString(sum[:])
}
