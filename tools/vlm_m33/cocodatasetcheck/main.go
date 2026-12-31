// Command cocodatasetcheck validates the frozen m33-coco-dataset-pipeline-v1
// report in pure Go: closed-schema decode, envelope/protocol invariants,
// per-record detection/count/segmentation consistency, GT rasterization
// accounting and full summary recomputation. An optional -manifest binds the
// report provenance SHA to a checked-out manifest file.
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

	"github.com/DavidSche/raven-onnxruntime/tools/vlm_m33/internal/pipeline"
)

const (
	defaultReportPath        = "tools/vlm_m33/out/coco_dataset_pipeline_staged96.json"
	frozenManifestSHA256     = "671924b98d4f6452078e2c08802f9340ac5efd7e1a947e78ce5b8ddd1bb75188"
	expectedGraphContractVer = "3"
)

func main() {
	reportPath := flag.String("report", defaultReportPath, "frozen COCO dataset pipeline report path")
	expectedSHA := flag.String("expected-sha256", "", "optional expected report SHA-256 override")
	manifestPath := flag.String("manifest", "", "optional manifest.json to bind report manifest_sha256")
	expectedManifest := flag.String("expected-manifest-sha256", "", "optional expected manifest SHA-256 override")
	flag.Parse()
	if err := run(*reportPath, *expectedSHA, *manifestPath, *expectedManifest); err != nil {
		fmt.Fprintf(os.Stderr, "cocodatasetcheck: %v\n", err)
		os.Exit(1)
	}
}

func run(reportPath, expectedSHA, manifestPath, expectedManifest string) error {
	report, raw, err := loadReport(reportPath)
	if err != nil {
		return err
	}
	if err := validateReport(report); err != nil {
		return fmt.Errorf("%s: %w", reportPath, err)
	}
	if manifestPath != "" {
		data, err := os.ReadFile(manifestPath)
		if err != nil {
			return fmt.Errorf("read manifest: %w", err)
		}
		sum := sha256.Sum256(data)
		got := hex.EncodeToString(sum[:])
		if got != report.ManifestSHA256 {
			return fmt.Errorf("manifest sha256=%s report manifest_sha256=%s", got, report.ManifestSHA256)
		}
	}
	if expectedManifest != "" && expectedManifest != report.ManifestSHA256 {
		return fmt.Errorf("expected manifest sha256=%s report manifest_sha256=%s", expectedManifest, report.ManifestSHA256)
	}
	gotSHA := sha256Hex(raw)
	if expectedSHA != "" && gotSHA != expectedSHA {
		return fmt.Errorf("report sha256=%s (want %s)", gotSHA, expectedSHA)
	}
	fmt.Printf("OK %s schema=%s tool=%s method=%s category=%s images=%d gt=%d errors=%d sha256=%s\n",
		reportPath, report.SchemaVersion, report.Tool, report.Method, report.Dataset.CategoryName,
		report.Summary.Images, report.Dataset.GTInstances, report.Summary.Errors, gotSHA)
	fmt.Printf("  detection P=%.6f R=%.6f F1=%.6f mean_iou=%.6f\n",
		report.Summary.Detection.Precision, report.Summary.Detection.Recall,
		report.Summary.Detection.F1, report.Summary.Detection.MeanIoU)
	fmt.Printf("  count exact_rate=%.6f mae=%.6f pred_total=%d gt_total=%d\n",
		report.Summary.Count.ExactRate, report.Summary.Count.MAE,
		report.Summary.Count.PredTotal, report.Summary.Count.GTTotal)
	fmt.Printf("  mask P=%.6f R=%.6f F1=%.6f mean_iou=%.6f mean_dice=%.6f mean_boundary_f1=%.6f\n",
		report.Summary.MaskDetection.Precision, report.Summary.MaskDetection.Recall,
		report.Summary.MaskDetection.F1, report.Summary.MaskDetection.MeanIoU,
		report.Summary.MaskDetection.MeanDice, report.Summary.MaskDetection.MeanBoundaryF1)
	return nil
}

func loadReport(path string) (*pipeline.Report, []byte, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, nil, fmt.Errorf("read report: %w", err)
	}
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.DisallowUnknownFields()
	var report pipeline.Report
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

func validateReport(report *pipeline.Report) error {
	if err := pipeline.ValidateFull(report); err != nil {
		return err
	}
	if report.ManifestSHA256 != frozenManifestSHA256 {
		return fmt.Errorf("report manifest_sha256=%s does not match frozen Phase 24 manifest %s", report.ManifestSHA256, frozenManifestSHA256)
	}
	if report.Model.GraphContractVersion != expectedGraphContractVer {
		return fmt.Errorf("model.graph_contract_version=%q want %q", report.Model.GraphContractVersion, expectedGraphContractVer)
	}
	if report.Summary.Errors != 0 {
		return fmt.Errorf("frozen report has %d errors", report.Summary.Errors)
	}
	if report.Summary.Detection.EvaluatedImages != len(report.Records) {
		return fmt.Errorf("detection.evaluated_images=%d records=%d", report.Summary.Detection.EvaluatedImages, len(report.Records))
	}
	if report.Summary.MaskDetection.EvaluatedImages != len(report.Records) {
		return fmt.Errorf("mask_detection.evaluated_images=%d records=%d", report.Summary.MaskDetection.EvaluatedImages, len(report.Records))
	}
	return nil
}

func sha256Hex(data []byte) string {
	sum := sha256.Sum256(data)
	return hex.EncodeToString(sum[:])
}
