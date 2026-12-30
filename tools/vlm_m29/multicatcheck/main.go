// Command multicatcheck validates the frozen m29-coco-multicat-val-v1 report
// in pure Go: closed schema decode, envelope/dataset/protocol invariants,
// per-record consistency and full per-category summary recomputation. An
// optional -manifest binds the report provenance SHA to a checked-out manifest.
package main

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"os"

	"github.com/DavidSche/raven-onnxruntime/tools/vlm_m29/internal/multicat"
)

const frozenManifestSHA256 = "671924b98d4f6452078e2c08802f9340ac5efd7e1a947e78ce5b8ddd1bb75188"

// frozenCategories pins the deterministic >=20 non-person instance selection
// result for the decodable staged COCO val2017 subset. A report with a
// different category set must not pass this frozen gate.
var frozenCategories = []struct {
	ID   int
	Name string
}{
	{3, "car"},
	{16, "bird"},
	{60, "donut"},
	{84, "book"},
}

func main() {
	reportPath := flag.String("report", "tools/vlm_m29/out/coco_multicat_val_staged96.json", "frozen COCO multi-category evaluation report path")
	manifestPath := flag.String("manifest", "", "optional manifest.json to bind report manifest_sha256")
	expectedManifest := flag.String("expected-manifest-sha256", "", "optional expected manifest SHA-256 override")
	flag.Parse()

	report, raw, err := loadReport(*reportPath)
	if err != nil {
		fmt.Fprintf(os.Stderr, "multicatcheck: %v\n", err)
		os.Exit(1)
	}
	if err := validateReport(report); err != nil {
		fmt.Fprintf(os.Stderr, "multicatcheck: %s: %v\n", *reportPath, err)
		os.Exit(1)
	}
	if *manifestPath != "" {
		data, err := os.ReadFile(*manifestPath)
		if err != nil {
			fmt.Fprintf(os.Stderr, "multicatcheck: read manifest: %v\n", err)
			os.Exit(1)
		}
		sum := sha256.Sum256(data)
		got := hex.EncodeToString(sum[:])
		if got != report.ManifestSHA256 {
			fmt.Fprintf(os.Stderr, "multicatcheck: manifest sha256=%s report manifest_sha256=%s\n", got, report.ManifestSHA256)
			os.Exit(1)
		}
	}
	if *expectedManifest != "" && *expectedManifest != report.ManifestSHA256 {
		fmt.Fprintf(os.Stderr, "multicatcheck: expected manifest sha256=%s report manifest_sha256=%s\n", *expectedManifest, report.ManifestSHA256)
		os.Exit(1)
	}
	fmt.Printf("OK %s schema=%s tool=%s images=%d categories=%d manifest=%s sha256=%s\n",
		*reportPath, report.SchemaVersion, report.Tool, report.Dataset.Images, len(report.Categories),
		report.ManifestSHA256, sha256Hex(raw))
	for i := range report.Categories {
		c := &report.Categories[i]
		fmt.Printf("  category=%s(%d) gt=%d det_f1=%.6f count_exact=%.6f count_mae=%.6f\n",
			c.CategoryName, c.CategoryID, c.GTInstances, c.Summary.Detection.F1, c.Summary.Count.ExactRate, c.Summary.Count.MAE)
	}
}

func loadReport(path string) (*multicat.Report, []byte, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, nil, fmt.Errorf("read report: %w", err)
	}
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.DisallowUnknownFields()
	var report multicat.Report
	if err := dec.Decode(&report); err != nil {
		return nil, raw, fmt.Errorf("decode report: %w", err)
	}
	var extra any
	if err := dec.Decode(&extra); err != io.EOF {
		if err == nil {
			return nil, raw, fmt.Errorf("decode report: trailing JSON value")
		}
		return nil, raw, fmt.Errorf("decode report trailing: %w", err)
	}
	return &report, raw, nil
}

func validateReport(report *multicat.Report) error {
	if err := multicat.ValidateFull(report); err != nil {
		return err
	}
	if report.ManifestSHA256 != frozenManifestSHA256 {
		return fmt.Errorf("report manifest_sha256=%s does not match frozen Phase 24 manifest %s", report.ManifestSHA256, frozenManifestSHA256)
	}
	if report.Model.GraphContractVersion != "3" {
		return fmt.Errorf("model.graph_contract_version=%q want \"3\"", report.Model.GraphContractVersion)
	}
	if len(report.Categories) != len(frozenCategories) {
		return fmt.Errorf("categories=%d want frozen %d", len(report.Categories), len(frozenCategories))
	}
	for i, want := range frozenCategories {
		got := report.Categories[i]
		if got.CategoryID != want.ID || got.CategoryName != want.Name {
			return fmt.Errorf("category %d=%d/%q want frozen %d/%q", i, got.CategoryID, got.CategoryName, want.ID, want.Name)
		}
	}
	return nil
}

func sha256Hex(data []byte) string {
	sum := sha256.Sum256(data)
	return hex.EncodeToString(sum[:])
}
