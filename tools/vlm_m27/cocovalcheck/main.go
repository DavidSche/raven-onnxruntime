// Command cocovalcheck validates the frozen m27-coco-person-val-v1 report in
// pure Go: closed schema decode, envelope/protocol invariants, per-record
// consistency and full summary recomputation. An optional -manifest binds the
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
	"math"
	"os"
	"strings"

	"github.com/DavidSche/raven-onnxruntime/tools/vlm_m27/internal/cocoresult"
	"github.com/DavidSche/raven-onnxruntime/vision/vlm"
	"github.com/DavidSche/raven-onnxruntime/vision/vlm/eval"
)

const frozenManifestSHA256 = "671924b98d4f6452078e2c08802f9340ac5efd7e1a947e78ce5b8ddd1bb75188"

func main() {
	reportPath := flag.String("report", "tools/vlm_m27/out/coco_person_val_staged96.json", "frozen COCO evaluation report path")
	manifestPath := flag.String("manifest", "", "optional manifest.json to bind report manifest_sha256")
	expectedManifest := flag.String("expected-manifest-sha256", "", "optional expected manifest SHA-256 override")
	flag.Parse()

	report, raw, err := loadReport(*reportPath)
	if err != nil {
		fmt.Fprintf(os.Stderr, "cocovalcheck: %v\n", err)
		os.Exit(1)
	}
	if err := validateReport(report); err != nil {
		fmt.Fprintf(os.Stderr, "cocovalcheck: %s: %v\n", *reportPath, err)
		os.Exit(1)
	}
	if *manifestPath != "" {
		data, err := os.ReadFile(*manifestPath)
		if err != nil {
			fmt.Fprintf(os.Stderr, "cocovalcheck: read manifest: %v\n", err)
			os.Exit(1)
		}
		sum := sha256.Sum256(data)
		got := hex.EncodeToString(sum[:])
		if got != report.ManifestSHA256 {
			fmt.Fprintf(os.Stderr, "cocovalcheck: manifest sha256=%s report manifest_sha256=%s\n", got, report.ManifestSHA256)
			os.Exit(1)
		}
	}
	if *expectedManifest != "" && *expectedManifest != report.ManifestSHA256 {
		fmt.Fprintf(os.Stderr, "cocovalcheck: expected manifest sha256=%s report manifest_sha256=%s\n", *expectedManifest, report.ManifestSHA256)
		os.Exit(1)
	}
	fmt.Printf("OK %s schema=%s tool=%s images=%d gt_persons=%d det_f1=%.6f count_exact=%.6f count_mae=%.6f manifest=%s sha256=%s\n",
		*reportPath, report.SchemaVersion, report.Tool, report.Summary.Images, report.Dataset.GTPersons,
		report.Summary.Detection.F1, report.Summary.Count.ExactRate, report.Summary.Count.MAE,
		report.ManifestSHA256, sha256Hex(raw))
}

func loadReport(path string) (*cocoresult.Report, []byte, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, nil, fmt.Errorf("read report: %w", err)
	}
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.DisallowUnknownFields()
	var report cocoresult.Report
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

func validateReport(report *cocoresult.Report) error {
	if err := cocoresult.ValidateBasic(report); err != nil {
		return err
	}
	if report.ManifestSHA256 != frozenManifestSHA256 {
		return fmt.Errorf("report manifest_sha256=%s does not match frozen Phase 24 manifest %s", report.ManifestSHA256, frozenManifestSHA256)
	}
	if report.Model.GraphContractVersion != "3" {
		return fmt.Errorf("model.graph_contract_version=%q want \"3\"", report.Model.GraphContractVersion)
	}
	_, diffs := cocoresult.RecomputeSummary(report)
	if len(diffs) > 0 {
		return fmt.Errorf("summary mismatch: %s", strings.Join(diffs, "; "))
	}
	if report.Summary.Errors != 0 {
		return fmt.Errorf("frozen report has %d errors", report.Summary.Errors)
	}

	excludedSeen := make(map[string]struct{}, len(report.Dataset.ExcludedImages))
	for i, ex := range report.Dataset.ExcludedImages {
		if !isHex64(ex.SHA256) {
			return fmt.Errorf("excluded image %d (%s) sha256=%q is not 64 lowercase hex", i, ex.File, ex.SHA256)
		}
		if _, dup := excludedSeen[ex.File]; dup {
			return fmt.Errorf("excluded image %d duplicate file %q", i, ex.File)
		}
		excludedSeen[ex.File] = struct{}{}
	}
	seen := make(map[string]struct{}, len(report.Records))
	gtImages, emptyImages, gtPersons, maxPersons := 0, 0, 0, 0
	for i := range report.Records {
		rec := &report.Records[i]
		if err := validateRecord(rec); err != nil {
			return fmt.Errorf("record %d (%s): %w", i, rec.File, err)
		}
		if _, dup := seen[rec.File]; dup {
			return fmt.Errorf("record %d duplicate file %q", i, rec.File)
		}
		if _, excluded := excludedSeen[rec.File]; excluded {
			return fmt.Errorf("record %d file %q is both evaluated and excluded", i, rec.File)
		}
		seen[rec.File] = struct{}{}
		gt := len(rec.GTBoxes)
		gtPersons += gt
		if gt > 0 {
			gtImages++
			if gt > maxPersons {
				maxPersons = gt
			}
		} else {
			emptyImages++
		}
	}
	d := &report.Dataset
	if d.GTImages != gtImages || d.EmptyGTImages != emptyImages || d.GTPersons != gtPersons || d.MaxPersonsPerImage != maxPersons {
		return fmt.Errorf("dataset counts recorded=%d/%d/%d/%d recomputed=%d/%d/%d/%d",
			d.GTImages, d.EmptyGTImages, d.GTPersons, d.MaxPersonsPerImage,
			gtImages, emptyImages, gtPersons, maxPersons)
	}
	if report.Summary.Detection.EvaluatedImages != len(report.Records) {
		return fmt.Errorf("evaluated_images=%d records=%d", report.Summary.Detection.EvaluatedImages, len(report.Records))
	}
	return nil
}

func validateRecord(rec *cocoresult.Record) error {
	if strings.TrimSpace(rec.File) == "" {
		return fmt.Errorf("empty file")
	}
	if !isHex64(rec.ImageSHA256) {
		return fmt.Errorf("image_sha256=%q is not 64 lowercase hex", rec.ImageSHA256)
	}
	if rec.ImageBytes <= 0 || rec.SourceWidth <= 0 || rec.SourceHeight <= 0 {
		return fmt.Errorf("invalid image bytes/dimensions %d %dx%d", rec.ImageBytes, rec.SourceWidth, rec.SourceHeight)
	}
	wantW, wantH := eval.BenchTargetSize(rec.SourceWidth, rec.SourceHeight, cocoresult.DefaultMaxWidth)
	if rec.WorkWidth != wantW || rec.WorkHeight != wantH {
		return fmt.Errorf("work=%dx%d want bench target %dx%d for source %dx%d", rec.WorkWidth, rec.WorkHeight, wantW, wantH, rec.SourceWidth, rec.SourceHeight)
	}
	if rec.Resized != (rec.WorkWidth != rec.SourceWidth || rec.WorkHeight != rec.SourceHeight) {
		return fmt.Errorf("resized=%t inconsistent with source/work dimensions", rec.Resized)
	}
	if rec.WorkWidth*rec.WorkHeight > vlm.DefaultSafeMaxImagePixels {
		return fmt.Errorf("work pixels %d exceed runtime envelope %d", rec.WorkWidth*rec.WorkHeight, vlm.DefaultSafeMaxImagePixels)
	}
	if rec.PreprocessMS < 0 || !finite(rec.PreprocessMS) {
		return fmt.Errorf("invalid preprocess_ms=%v", rec.PreprocessMS)
	}
	if rec.GTBoxes == nil {
		return fmt.Errorf("gt_boxes must be [] not null")
	}
	for j, b := range rec.GTBoxes {
		if !validSourceBox(b, rec.SourceWidth, rec.SourceHeight) {
			return fmt.Errorf("gt_boxes[%d]=%v invalid for %dx%d", j, b, rec.SourceWidth, rec.SourceHeight)
		}
	}
	if err := validateRun("detection", &rec.Detection, rec.SourceWidth, rec.SourceHeight); err != nil {
		return err
	}
	if err := validateRun("count", &rec.Count, rec.SourceWidth, rec.SourceHeight); err != nil {
		return err
	}
	if rec.Detection.Error != "" || rec.Count.Error != "" {
		return fmt.Errorf("run error present")
	}
	return nil
}

func validateRun(name string, run *cocoresult.RunRecord, w, h int) error {
	if run.Text == "" {
		return fmt.Errorf("%s text is empty", name)
	}
	if run.FinishReason == "" {
		return fmt.Errorf("%s finish_reason is empty", name)
	}
	if run.PromptTokens <= 0 || run.GeneratedTokens <= 0 || run.ImageTokens <= 0 {
		return fmt.Errorf("%s token usage invalid prompt=%d generated=%d image=%d", name, run.PromptTokens, run.GeneratedTokens, run.ImageTokens)
	}
	if run.DurationMS < 0 || !finite(run.DurationMS) {
		return fmt.Errorf("%s duration_ms=%v invalid", name, run.DurationMS)
	}
	if run.Boxes == nil {
		return fmt.Errorf("%s boxes must be [] not null", name)
	}
	if run.Count != len(run.Boxes) {
		return fmt.Errorf("%s count=%d boxes=%d", name, run.Count, len(run.Boxes))
	}
	if run.ParsedItems != run.Count+run.InvalidBoxes {
		return fmt.Errorf("%s parsed_items=%d count=%d invalid_boxes=%d", name, run.ParsedItems, run.Count, run.InvalidBoxes)
	}
	if run.InvalidBoxes < 0 {
		return fmt.Errorf("%s invalid_boxes=%d", name, run.InvalidBoxes)
	}
	for j, b := range run.Boxes {
		if !validSourceBox(b, w, h) {
			return fmt.Errorf("%s boxes[%d]=%v invalid for %dx%d", name, j, b, w, h)
		}
	}
	return nil
}

func validSourceBox(b [4]float64, w, h int) bool {
	for _, v := range b {
		if math.IsNaN(v) || math.IsInf(v, 0) {
			return false
		}
	}
	if b[0] < 0 || b[1] < 0 || b[2] > float64(w) || b[3] > float64(h) || b[2] <= b[0] || b[3] <= b[1] {
		return false
	}
	return true
}

func isHex64(s string) bool {
	if len(s) != 64 {
		return false
	}
	for _, r := range s {
		if (r < '0' || r > '9') && (r < 'a' || r > 'f') {
			return false
		}
	}
	return true
}

func finite(v float64) bool {
	return !math.IsNaN(v) && !math.IsInf(v, 0)
}

func sha256Hex(data []byte) string {
	sum := sha256.Sum256(data)
	return hex.EncodeToString(sum[:])
}
