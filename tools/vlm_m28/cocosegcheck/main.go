// Command cocosegcheck validates the frozen m28-coco-person-seg-v1 report in
// pure Go: closed schema decode, envelope/protocol invariants, per-record mask
// metric consistency, GT rasterization accounting and full summary
// recomputation. An optional -manifest binds the report provenance SHA to a
// checked-out manifest file.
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

	"github.com/DavidSche/raven-onnxruntime/tools/vlm_m28/internal/cocosegresult"
)

const frozenManifestSHA256 = "671924b98d4f6452078e2c08802f9340ac5efd7e1a947e78ce5b8ddd1bb75188"

func main() {
	reportPath := flag.String("report", "tools/vlm_m28/out/coco_person_seg_staged96.json", "frozen COCO segmentation report path")
	manifestPath := flag.String("manifest", "", "optional manifest.json to bind report manifest_sha256")
	expectedManifest := flag.String("expected-manifest-sha256", "", "optional expected manifest SHA-256 override")
	flag.Parse()

	report, raw, err := loadReport(*reportPath)
	if err != nil {
		fmt.Fprintf(os.Stderr, "cocosegcheck: %v\n", err)
		os.Exit(1)
	}
	if err := validateReport(report); err != nil {
		fmt.Fprintf(os.Stderr, "cocosegcheck: %s: %v\n", *reportPath, err)
		os.Exit(1)
	}
	if *manifestPath != "" {
		data, err := os.ReadFile(*manifestPath)
		if err != nil {
			fmt.Fprintf(os.Stderr, "cocosegcheck: read manifest: %v\n", err)
			os.Exit(1)
		}
		sum := sha256.Sum256(data)
		got := hex.EncodeToString(sum[:])
		if got != report.ManifestSHA256 {
			fmt.Fprintf(os.Stderr, "cocosegcheck: manifest sha256=%s report manifest_sha256=%s\n", got, report.ManifestSHA256)
			os.Exit(1)
		}
	}
	if *expectedManifest != "" && *expectedManifest != report.ManifestSHA256 {
		fmt.Fprintf(os.Stderr, "cocosegcheck: expected manifest sha256=%s report manifest_sha256=%s\n", *expectedManifest, report.ManifestSHA256)
		os.Exit(1)
	}
	fmt.Printf("OK %s schema=%s tool=%s images=%d gt_persons=%d masks P=%.6f R=%.6f F1=%.6f mean_iou=%.6f mean_dice=%.6f mean_boundary_f1=%.6f manifest=%s sha256=%s\n",
		*reportPath, report.SchemaVersion, report.Tool, report.Summary.Images, report.Dataset.GTPersons,
		report.Summary.MaskDetection.Precision, report.Summary.MaskDetection.Recall,
		report.Summary.MaskDetection.F1, report.Summary.MaskDetection.MeanIoU,
		report.Summary.MaskDetection.MeanDice, report.Summary.MaskDetection.MeanBoundaryF1,
		report.ManifestSHA256, sha256Hex(raw))
}

func loadReport(path string) (*cocosegresult.Report, []byte, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, nil, fmt.Errorf("read report: %w", err)
	}
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.DisallowUnknownFields()
	var report cocosegresult.Report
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

func validateReport(report *cocosegresult.Report) error {
	if err := cocosegresult.ValidateFull(report); err != nil {
		return err
	}
	if report.ManifestSHA256 != frozenManifestSHA256 {
		return fmt.Errorf("report manifest_sha256=%s does not match frozen Phase 24 manifest %s", report.ManifestSHA256, frozenManifestSHA256)
	}
	if report.Model.GraphContractVersion != "3" {
		return fmt.Errorf("model.graph_contract_version=%q want \"3\"", report.Model.GraphContractVersion)
	}
	if report.Summary.Errors != 0 {
		return fmt.Errorf("frozen report has %d errors", report.Summary.Errors)
	}
	if report.Summary.MaskDetection.EvaluatedImages != len(report.Records) {
		return fmt.Errorf("evaluated_images=%d records=%d", report.Summary.MaskDetection.EvaluatedImages, len(report.Records))
	}
	return nil
}

func sha256Hex(data []byte) string {
	sum := sha256.Sum256(data)
	return hex.EncodeToString(sum[:])
}
