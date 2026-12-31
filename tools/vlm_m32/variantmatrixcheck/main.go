// Command variantmatrixcheck validates the frozen m32-vision-variant-matrix-v1
// report in pure Go: closed-schema decode, frozen model/image provenance,
// exact 58-case catalog, ONNX input-shape contract, preprocessing mode and
// task-specific output count invariants. It never loads ONNX Runtime.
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

	"github.com/DavidSche/raven-onnxruntime/tools/vlm_m32/internal/matrix"
)

const defaultReportPath = "tools/vlm_m32/out/yolo_family_variant_matrix.json"

func main() {
	reportPath := flag.String("report", defaultReportPath, "frozen variant matrix report path")
	expectedSHA := flag.String("expected-sha256", "", "optional expected report SHA-256 override")
	flag.Parse()
	if err := run(*reportPath, *expectedSHA); err != nil {
		fmt.Fprintf(os.Stderr, "variantmatrixcheck: %v\n", err)
		os.Exit(1)
	}
}

func run(reportPath, expectedSHA string) error {
	report, raw, err := loadReport(reportPath)
	if err != nil {
		return err
	}
	if err := validateReport(report); err != nil {
		return fmt.Errorf("%s: %w", reportPath, err)
	}
	got := sha256Hex(raw)
	if expectedSHA != "" && got != expectedSHA {
		return fmt.Errorf("report sha256=%s (want %s)", got, expectedSHA)
	}
	fmt.Printf("OK %s schema=%s tool=%s method=%s cases=%d sha256=%s\n",
		reportPath, report.SchemaVersion, report.Tool, report.Method, len(report.Cases), got)
	counts := map[string]int{}
	for i := range report.Cases {
		counts[report.Cases[i].Package+"/"+report.Cases[i].Task]++
	}
	for _, key := range []string{
		"vision/yolov11/det", "vision/yolov11/seg", "vision/yolov11/cls", "vision/yolov11/pose", "vision/yolov11/obb",
		"vision/yolo26/det", "vision/yolo26/seg", "vision/yolo26/cls", "vision/yolo26/pose", "vision/yolo26/obb",
		"vision/rfdetr/seg",
	} {
		fmt.Printf("  %s=%d\n", key, counts[key])
	}
	return nil
}

func loadReport(path string) (*matrix.Report, []byte, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, nil, fmt.Errorf("read report: %w", err)
	}
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.DisallowUnknownFields()
	var report matrix.Report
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

func validateReport(report *matrix.Report) error {
	return matrix.ValidateBasic(report)
}

func sha256Hex(data []byte) string {
	sum := sha256.Sum256(data)
	return hex.EncodeToString(sum[:])
}
