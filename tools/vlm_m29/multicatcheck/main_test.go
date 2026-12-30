package main

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"

	"github.com/DavidSche/raven-onnxruntime/tools/vlm_m29/internal/multicat"
	"github.com/DavidSche/raven-onnxruntime/vision/vlm/eval"
)

func syntheticRecord(i int) multicat.Record {
	return multicat.Record{
		File:         fmt.Sprintf("img_%03d.jpg", i),
		ImageSHA256:  strings.Repeat("a", 64),
		ImageBytes:   1000,
		SourceWidth:  640,
		SourceHeight: 480,
		WorkWidth:    640,
		WorkHeight:   480,
		Resized:      false,
		PreprocessMS: 1.0,
		GTBoxes:      [][4]float64{{10, 10, 100, 100}},
		Detection: multicat.RunRecord{
			Text:            "<box><50><50><200><200></box>",
			FinishReason:    "stop",
			PromptTokens:    10,
			GeneratedTokens: 5,
			ImageTokens:     100,
			DurationMS:      12.5,
			ParsedItems:     1,
			Count:           1,
			Boxes:           [][4]float64{{10, 10, 100, 100}},
		},
		Count: multicat.RunRecord{
			Text:            "<box><50><50><200><200></box>",
			FinishReason:    "stop",
			PromptTokens:    10,
			GeneratedTokens: 5,
			ImageTokens:     100,
			DurationMS:      11.5,
			ParsedItems:     1,
			Count:           1,
			Boxes:           [][4]float64{{10, 10, 100, 100}},
		},
	}
}

func syntheticCategory(id int, name string) multicat.CategoryResult {
	records := make([]multicat.Record, 20)
	for i := range records {
		records[i] = syntheticRecord(i)
	}
	gtImages, emptyImages, gtInstances, maxPerImage := multicat.CountGT(records)
	return multicat.CategoryResult{
		CategoryID:           id,
		CategoryName:         name,
		GTImages:             gtImages,
		EmptyGTImages:        emptyImages,
		GTInstances:          gtInstances,
		MaxInstancesPerImage: maxPerImage,
		Records:              records,
		Summary:              multicat.Summarize(records),
	}
}

func validCheckerReport() *multicat.Report {
	cats := make([]multicat.CategoryResult, 0, len(frozenCategories))
	queries := make([]string, 0, len(frozenCategories))
	for _, fc := range frozenCategories {
		cats = append(cats, syntheticCategory(fc.ID, fc.Name))
		queries = append(queries, fc.Name)
	}
	return &multicat.Report{
		ReportEnvelope: eval.ReportEnvelope{
			EnvelopeVersion: eval.ReportEnvelopeVersion,
			ManifestSHA256:  frozenManifestSHA256,
			Model: eval.ModelFingerprint{
				Family:               "wevisone-vl",
				Revision:             "2b",
				ArtifactID:           "wevisone-vl-2b-onnx",
				GraphContractVersion: "3",
			},
			RuntimeFingerprint: eval.RuntimeFingerprint{
				Policy:             "require_gpu",
				Variant:            "fp16",
				ActivationDType:    "float16",
				Provider:           "cuda",
				VisionProvider:     "cuda",
				EmbedProvider:      "cpu",
				DecoderProvider:    "cuda",
				MaskProvider:       "cpu",
				StrictEP:           true,
				CUDAInitialized:    true,
				ORTReportedVersion: "1.32.0",
			},
		},
		SchemaVersion: multicat.SchemaVersion,
		Tool:          multicat.ToolName,
		GeneratedAt:   "2026-12-31T00:00:00Z",
		Dataset: multicat.DatasetInfo{
			Name:              multicat.DatasetName,
			Source:            "COCO",
			ImageDir:          "models/coco/val2017",
			AnnotationsPath:   "models/coco/annotations/instances_val2017.json",
			AnnotationsSHA256: strings.Repeat("a", 64),
			AnnotationFilter:  multicat.AnnotationFilter,
			SelectionRule:     multicat.SelectionRule,
			MinInstances:      multicat.MinCategoryInstances,
			StagedImages:      21,
			Images:            20,
			ExcludedImages: []multicat.ExcludedImage{{
				File:   "bad.jpg",
				SHA256: strings.Repeat("b", 64),
				Bytes:  123,
				Reason: "decode failed",
			}},
		},
		Protocol: multicat.Protocol{
			Tasks:            []string{"detection", "count_box"},
			Queries:          queries,
			MaxNewTokens:     multicat.DefaultMaxNew,
			MaxWidth:         multicat.DefaultMaxWidth,
			JPEGQuality:      multicat.DefaultJPEGQuality,
			Preprocess:       "bench preprocess",
			Temperature:      0,
			Seed:             multicat.DefaultSeed,
			BoxMatchIOU:      multicat.BoxMatchIOU,
			Matcher:          "hungarian",
			ResponseProtocol: multicat.ResponseProtocol,
		},
		Categories:  cats,
		Limitations: []string{"smoke evaluation"},
	}
}

func TestValidateReportPassesSynthetic(t *testing.T) {
	r := validCheckerReport()
	if err := validateReport(r); err != nil {
		t.Fatalf("validateReport: %v", err)
	}
}

func TestValidateReportMutations(t *testing.T) {
	cases := []struct {
		name string
		mut  func(*multicat.Report)
	}{
		{"manifest sha", func(r *multicat.Report) { r.ManifestSHA256 = strings.Repeat("c", 64) }},
		{"graph contract", func(r *multicat.Report) { r.Model.GraphContractVersion = "2" }},
		{"categories count", func(r *multicat.Report) {
			r.Categories = r.Categories[:3]
			r.Protocol.Queries = r.Protocol.Queries[:3]
		}},
		{"category id", func(r *multicat.Report) { r.Categories[1].CategoryID = 17 }},
		{"category name", func(r *multicat.Report) {
			r.Categories[3].CategoryName = "zebra"
			r.Protocol.Queries[3] = "zebra"
		}},
		{"category threshold", func(r *multicat.Report) { r.Categories[0].GTInstances = 19 }},
		{"summary drift", func(r *multicat.Report) { r.Categories[2].Summary.Detection.F1 = 0 }},
		{"count drift", func(r *multicat.Report) { r.Categories[1].Summary.Count.ExactRate = 0.5 }},
		{"bucket drift", func(r *multicat.Report) { r.Categories[0].Summary.CountByGTBucket[1].Images++ }},
		{"record file differs across categories", func(r *multicat.Report) {
			r.Categories[1].Records[0].File = "other.jpg"
		}},
		{"record overlap excluded", func(r *multicat.Report) {
			r.Dataset.ExcludedImages[0].File = r.Categories[0].Records[0].File
		}},
		{"excluded duplicate", func(r *multicat.Report) {
			r.Dataset.StagedImages = 22
			r.Dataset.ExcludedImages = append(r.Dataset.ExcludedImages, r.Dataset.ExcludedImages[0])
		}},
		{"excluded uppercase hash", func(r *multicat.Report) {
			r.Dataset.ExcludedImages[0].SHA256 = strings.ToUpper(r.Dataset.ExcludedImages[0].SHA256)
		}},
		{"record count differs", func(r *multicat.Report) {
			r.Dataset.Images = 19
			r.Dataset.StagedImages = 20
			for i := range r.Categories {
				r.Categories[i].Records = r.Categories[i].Records[:19]
			}
		}},
		{"protocol queries mismatch", func(r *multicat.Report) { r.Protocol.Queries[0] = "x" }},
		{"record duration zero", func(r *multicat.Report) { r.Categories[0].Records[0].Count.DurationMS = 0 }},
		{"record errors", func(r *multicat.Report) {
			r.Categories[0].Records[0].Count.Error = "boom"
			r.Categories[0].Summary = multicat.Summarize(r.Categories[0].Records)
		}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			r := validCheckerReport()
			tc.mut(r)
			if err := validateReport(r); err == nil {
				t.Fatalf("expected validateReport error for %s", tc.name)
			}
		})
	}
}

func TestLoadReportClosedSchema(t *testing.T) {
	r := validCheckerReport()
	data, err := json.Marshal(r)
	if err != nil {
		t.Fatal(err)
	}
	dir := t.TempDir()
	good := filepath.Join(dir, "good.json")
	if err := os.WriteFile(good, data, 0o644); err != nil {
		t.Fatal(err)
	}
	if _, _, err := loadReport(good); err != nil {
		t.Fatalf("load good: %v", err)
	}

	var generic map[string]any
	if err := json.Unmarshal(data, &generic); err != nil {
		t.Fatal(err)
	}
	generic["unknown_field"] = true
	unknownData, err := json.Marshal(generic)
	if err != nil {
		t.Fatal(err)
	}
	unknown := filepath.Join(dir, "unknown.json")
	if err := os.WriteFile(unknown, unknownData, 0o644); err != nil {
		t.Fatal(err)
	}
	if _, _, err := loadReport(unknown); err == nil {
		t.Fatal("expected unknown field error")
	}

	trailing := filepath.Join(dir, "trailing.json")
	if err := os.WriteFile(trailing, append(append([]byte(nil), data...), []byte("{}")...), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, _, err := loadReport(trailing); err == nil || !strings.Contains(err.Error(), "trailing JSON value") {
		t.Fatalf("trailing JSON error=%v", err)
	}
}

func TestFrozenReportPasses(t *testing.T) {
	_, thisFile, _, ok := runtime.Caller(0)
	if !ok {
		t.Fatal("runtime.Caller failed")
	}
	root := filepath.Clean(filepath.Join(filepath.Dir(thisFile), "../../.."))
	reportPath := filepath.Join(root, "tools/vlm_m29/out/coco_multicat_val_staged96.json")
	rep, raw, err := loadReport(reportPath)
	if err != nil {
		t.Fatalf("load frozen report: %v", err)
	}
	if err := validateReport(rep); err != nil {
		t.Fatalf("frozen report failed validation: %v", err)
	}
	if rep.Dataset.StagedImages != 96 || rep.Dataset.Images != 94 || len(rep.Dataset.ExcludedImages) != 2 {
		t.Fatalf("frozen dataset staging=%d images=%d excluded=%d", rep.Dataset.StagedImages, rep.Dataset.Images, len(rep.Dataset.ExcludedImages))
	}
	if len(rep.Categories) != 4 {
		t.Fatalf("frozen categories=%d want 4", len(rep.Categories))
	}
	if rep.ManifestSHA256 != frozenManifestSHA256 {
		t.Fatalf("frozen manifest sha=%s", rep.ManifestSHA256)
	}
	if len(raw) == 0 {
		t.Fatal("empty frozen report bytes")
	}
	if len(rep.Dataset.ExcludedImages) != 2 || rep.Dataset.ExcludedImages[0].File != "000000063154.jpg" || rep.Dataset.ExcludedImages[1].File != "000000142092.jpg" {
		t.Fatalf("frozen excluded_images=%+v", rep.Dataset.ExcludedImages)
	}
	type headline struct {
		name                  string
		gt, tp, fp, fn        int
		detF1, exactRate, mae float64
		exactImages           int
	}
	want := []headline{
		{"car", 36, 25, 13, 11, 0.6756756756756757, 0.06382978723404255, 4.095744680851064, 6},
		{"bird", 21, 8, 4, 13, 0.4848484848484849, 0.13829787234042554, 3.393617021276596, 13},
		{"donut", 36, 29, 40, 7, 0.5523809523809524, 0.6170212765957447, 1.9042553191489362, 58},
		{"book", 23, 3, 14, 20, 0.15, 0.0425531914893617, 4.617021276595745, 4},
	}
	for i, w := range want {
		c := rep.Categories[i]
		d, k := c.Summary.Detection, c.Summary.Count
		if c.CategoryName != w.name || c.GTInstances != w.gt || d.TP != w.tp || d.FP != w.fp || d.FN != w.fn || k.ExactImages != w.exactImages {
			t.Fatalf("frozen %s counts=%d/%d/%d/%d exact=%d want %+v", w.name, c.GTInstances, d.TP, d.FP, d.FN, k.ExactImages, w)
		}
		if math.Abs(d.F1-w.detF1) > 1e-9 || math.Abs(k.ExactRate-w.exactRate) > 1e-9 || math.Abs(k.MAE-w.mae) > 1e-9 {
			t.Fatalf("frozen %s metrics f1=%.12f exact=%.12f mae=%.12f want %+v", w.name, d.F1, k.ExactRate, k.MAE, w)
		}
		if c.Summary.Errors != 0 || d.InvalidBoxes != 0 || c.Records[0].Count.DurationMS <= 0 {
			t.Fatalf("frozen %s errors/invalid/duration invariant failed", w.name)
		}
	}
}
