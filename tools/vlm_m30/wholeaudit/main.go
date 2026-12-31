// Command wholeaudit builds the frozen m30 COCO whole-image guard audit report
// by deterministically replaying the Phase 27 and Phase 29 frozen reports.
package main

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"time"

	"github.com/DavidSche/raven-onnxruntime/tools/vlm_m30/internal/wholeaudit"
)

const (
	defaultM27Path = "tools/vlm_m27/out/coco_person_val_staged96.json"
	defaultM29Path = "tools/vlm_m29/out/coco_multicat_val_staged96.json"
	defaultOutPath = "tools/vlm_m30/out/coco_whole_image_guard_audit.json"
)

func main() {
	m27Path := flag.String("m27", defaultM27Path, "frozen Phase 27 report path")
	m29Path := flag.String("m29", defaultM29Path, "frozen Phase 29 report path")
	outPath := flag.String("out", defaultOutPath, "output audit report path")
	flag.Parse()

	if err := run(*m27Path, *m29Path, *outPath); err != nil {
		fmt.Fprintf(os.Stderr, "wholeaudit: %v\n", err)
		os.Exit(1)
	}
}

func run(m27Path, m29Path, outPath string) error {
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
	if m27SHA != wholeaudit.SourceM27SHA256 {
		return fmt.Errorf("m27 report sha256=%s want %s", m27SHA, wholeaudit.SourceM27SHA256)
	}
	if m29SHA != wholeaudit.SourceM29SHA256 {
		return fmt.Errorf("m29 report sha256=%s want %s", m29SHA, wholeaudit.SourceM29SHA256)
	}
	if err := wholeaudit.ValidateSourcePair(m27, m29); err != nil {
		return err
	}
	report := wholeaudit.Build(m27.ReportEnvelope, m27, m29, m27SHA, m29SHA, time.Now().UTC().Format(time.RFC3339))
	if report == nil {
		return fmt.Errorf("failed to build audit report")
	}
	if err := wholeaudit.ValidateBasic(report); err != nil {
		return fmt.Errorf("generated report failed validation: %w", err)
	}
	if err := wholeaudit.CompareToSources(report, m27, m29); err != nil {
		return fmt.Errorf("generated report failed source comparison: %w", err)
	}
	data, err := json.MarshalIndent(report, "", "  ")
	if err != nil {
		return fmt.Errorf("marshal report: %w", err)
	}
	data = append(data, '\n')
	if err := os.MkdirAll(filepath.Dir(outPath), 0o755); err != nil {
		return fmt.Errorf("create output dir: %w", err)
	}
	if err := os.WriteFile(outPath, data, 0o644); err != nil {
		return fmt.Errorf("write report: %w", err)
	}
	for i := range report.Categories {
		c := report.Categories[i]
		fmt.Printf("wholeaudit: %-6s images=%d whole_boxes=%d default P/R/F1=%.6f/%.6f/%.6f count_exact=%d mae=%.6f | reject P/R/F1=%.6f/%.6f/%.6f count_exact=%d mae=%.6f\n",
			c.CategoryName, c.Images, len(c.WholeImageBoxes),
			c.Default.Detection.Precision, c.Default.Detection.Recall, c.Default.Detection.F1,
			c.Default.Count.ExactImages, c.Default.Count.MAE,
			c.RejectWholeImageBoxes.Detection.Precision, c.RejectWholeImageBoxes.Detection.Recall, c.RejectWholeImageBoxes.Detection.F1,
			c.RejectWholeImageBoxes.Count.ExactImages, c.RejectWholeImageBoxes.Count.MAE)
	}
	fmt.Printf("wholeaudit: wrote %s sha256=%s sources=[%s,%s]\n", outPath, sha256Hex(data), m27SHA, m29SHA)
	return nil
}

func sha256Hex(data []byte) string {
	sum := sha256.Sum256(data)
	return hex.EncodeToString(sum[:])
}
