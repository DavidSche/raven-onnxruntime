// Command wholeauditcheck validates the frozen m30-coco-whole-image-audit-v1
// report in pure Go: closed schema decode, envelope/source pins/guard/category
// invariants and exact deterministic recomputation from the frozen Phase 27
// and Phase 29 source reports. An optional -manifest binds provenance SHA.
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

	"github.com/DavidSche/raven-onnxruntime/tools/vlm_m30/internal/wholeaudit"
)

const (
	defaultReportPath = "tools/vlm_m30/out/coco_whole_image_guard_audit.json"
	defaultM27Path    = wholeaudit.SourceM27Path
	defaultM29Path    = wholeaudit.SourceM29Path
)

func main() {
	reportPath := flag.String("report", defaultReportPath, "frozen whole-image guard audit report path")
	m27Path := flag.String("m27", defaultM27Path, "frozen Phase 27 report path")
	m29Path := flag.String("m29", defaultM29Path, "frozen Phase 29 report path")
	manifestPath := flag.String("manifest", "", "optional manifest.json to bind report manifest_sha256")
	expectedManifest := flag.String("expected-manifest-sha256", "", "optional expected manifest SHA-256 override")
	flag.Parse()

	if err := run(*reportPath, *m27Path, *m29Path, *manifestPath, *expectedManifest); err != nil {
		fmt.Fprintf(os.Stderr, "wholeauditcheck: %v\n", err)
		os.Exit(1)
	}
}

func run(reportPath, m27Path, m29Path, manifestPath, expectedManifest string) error {
	report, raw, err := loadReport(reportPath)
	if err != nil {
		return err
	}
	m27, m27Raw, err := wholeaudit.LoadSourceReport(m27Path)
	if err != nil {
		return err
	}
	m29, m29Raw, err := wholeaudit.LoadSourceReport(m29Path)
	if err != nil {
		return err
	}
	m27SHA := sha256Hex(m27Raw)
	m29SHA := sha256Hex(m29Raw)
	if err := validateReport(report, m27, m29, m27SHA, m29SHA); err != nil {
		return fmt.Errorf("%s: %w", reportPath, err)
	}
	if manifestPath != "" {
		data, err := os.ReadFile(manifestPath)
		if err != nil {
			return fmt.Errorf("read manifest: %w", err)
		}
		got := sha256Hex(data)
		if got != report.ManifestSHA256 {
			return fmt.Errorf("manifest sha256=%s report manifest_sha256=%s", got, report.ManifestSHA256)
		}
	}
	if expectedManifest != "" && expectedManifest != report.ManifestSHA256 {
		return fmt.Errorf("expected manifest sha256=%s report manifest_sha256=%s", expectedManifest, report.ManifestSHA256)
	}
	totalWhole := 0
	for i := range report.Categories {
		totalWhole += len(report.Categories[i].WholeImageBoxes)
	}
	fmt.Printf("OK %s schema=%s tool=%s images=%d categories=%d whole_boxes=%d manifest=%s sha256=%s\n",
		reportPath, report.SchemaVersion, report.Tool, report.Categories[0].Images, len(report.Categories), totalWhole,
		report.ManifestSHA256, sha256Hex(raw))
	for i := range report.Categories {
		c := &report.Categories[i]
		fmt.Printf("  category=%s(%d) whole_boxes=%d default_f1=%.6f reject_f1=%.6f default_count_exact=%d reject_count_exact=%d\n",
			c.CategoryName, c.CategoryID, len(c.WholeImageBoxes), c.Default.Detection.F1, c.RejectWholeImageBoxes.Detection.F1,
			c.Default.Count.ExactImages, c.RejectWholeImageBoxes.Count.ExactImages)
	}
	return nil
}

func loadReport(path string) (*wholeaudit.Report, []byte, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, nil, fmt.Errorf("read report: %w", err)
	}
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.DisallowUnknownFields()
	var report wholeaudit.Report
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

func validateReport(report *wholeaudit.Report, m27, m29 *wholeaudit.SourceReport, m27SHA, m29SHA string) error {
	if m27SHA != wholeaudit.SourceM27SHA256 {
		return fmt.Errorf("m27 report sha256=%s want frozen %s", m27SHA, wholeaudit.SourceM27SHA256)
	}
	if m29SHA != wholeaudit.SourceM29SHA256 {
		return fmt.Errorf("m29 report sha256=%s want frozen %s", m29SHA, wholeaudit.SourceM29SHA256)
	}
	if err := wholeaudit.ValidateBasic(report); err != nil {
		return err
	}
	if err := wholeaudit.CompareToSources(report, m27, m29); err != nil {
		return err
	}
	return nil
}

func sha256Hex(data []byte) string {
	sum := sha256.Sum256(data)
	return hex.EncodeToString(sum[:])
}
