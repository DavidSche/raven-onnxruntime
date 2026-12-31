package matrix

import (
	"math"
	"strings"
	"testing"
)

func validReport(t *testing.T) *Report {
	t.Helper()
	rep := &Report{
		SchemaVersion:      SchemaVersion,
		Tool:               ToolName,
		GeneratedAt:        "2026-12-31T10:00:00Z",
		Method:             Method,
		ModelsRoot:         "models",
		ExamplesRoot:       "examples",
		ORTLibrary:         "lib/onnxruntime.dll",
		PreprocessContract: PreprocessContract,
		Scope:              Scope,
		KnownLimitations:   ExpectedLimitations(),
	}
	for _, e := range ExpectedCases() {
		modelSHA, ok := ExpectedAssetSHA256(e.ModelRel)
		if !ok {
			t.Fatalf("missing frozen model hash for %s", e.ModelRel)
		}
		imageSHA, ok := ExpectedImageSHA256(e.Image)
		if !ok {
			t.Fatalf("missing frozen image hash for %s", e.Image)
		}
		dims := []int64{1, 3, int64(e.InputSize), int64(e.InputSize)}
		if e.DynamicBatch {
			dims[0] = -1
		}
		if e.DynamicSpatial {
			dims[2], dims[3] = -1, -1
		}
		c := Case{
			Name:                e.Name,
			Package:             e.Package,
			Task:                e.Task,
			Family:              e.Family,
			Variant:             e.Variant,
			AssetScope:          e.AssetScope,
			ModelPath:           e.ModelRel,
			ModelSHA256:         modelSHA,
			ModelBytes:          2_000_000,
			InputSize:           e.InputSize,
			ConfiguredInputSize: e.ConfiguredInputSize,
			DynamicBatch:        e.DynamicBatch,
			DynamicSpatial:      e.DynamicSpatial,
			OnnxInputDims:       dims,
			ResizeMode:          e.ResizeMode,
			Image:               e.Image,
			ImageSHA256:         imageSHA,
			SourceWidth:         e.SourceWidth,
			SourceHeight:        e.SourceHeight,
			PreprocessSHA256:    strings.Repeat("a", 64),
			Predictions:         1,
			OutputSHA256:        strings.Repeat("b", 64),
			PredictMS:           1.5,
		}
		if e.Task == "cls" {
			c.Predictions = ClassificationTopK
		}
		if e.Task == "seg" {
			c.SegMasks = 1
			c.MaskPixels = 10
		}
		rep.Cases = append(rep.Cases, c)
	}
	return rep
}

func TestExpectedCasesCatalog(t *testing.T) {
	cases := ExpectedCases()
	if len(cases) != 57 {
		t.Fatalf("catalog=%d cases (want 57)", len(cases))
	}
	seen := make(map[string]bool, len(cases))
	pkgTask := map[string]int{}
	for _, c := range cases {
		if seen[c.Name] {
			t.Fatalf("duplicate case name %q", c.Name)
		}
		seen[c.Name] = true
		pkgTask[c.Package+"/"+c.Task]++
		if _, ok := ExpectedAssetSHA256(c.ModelRel); !ok {
			t.Fatalf("case %s missing frozen model hash", c.Name)
		}
		if _, ok := ExpectedImageSHA256(c.Image); !ok {
			t.Fatalf("case %s missing frozen image hash", c.Name)
		}
	}
	for _, pkg := range []string{"vision/yolov11", "vision/yolo26"} {
		for _, task := range []string{"det", "seg", "cls", "pose", "obb"} {
			if got := pkgTask[pkg+"/"+task]; got != 5 {
				t.Fatalf("%s/%s=%d (want 5)", pkg, task, got)
			}
		}
	}
	if got := pkgTask["vision/rfdetr/seg"]; got != 7 {
		t.Fatalf("vision/rfdetr/seg=%d (want 7 sizes)", got)
	}
	if _, ok := pkgTask["vision/yolo26/vehicle"]; ok {
		t.Fatalf("unexpected vehicle task in catalog")
	}
	if cases[0].Name != "yolov11_det_n" || cases[len(cases)-1].Name != "rfdetr_seg_xxlarge" {
		t.Fatalf("catalog order start=%q end=%q", cases[0].Name, cases[len(cases)-1].Name)
	}
}

func TestValidateBasicAcceptsValid(t *testing.T) {
	if err := ValidateBasic(validReport(t)); err != nil {
		t.Fatalf("valid report rejected: %v", err)
	}
}

func TestValidateBasicMutations(t *testing.T) {
	base := validReport(t)
	if err := ValidateBasic(base); err != nil {
		t.Fatalf("base invalid: %v", err)
	}
	muts := []struct {
		name string
		mut  func(*Report)
	}{
		{"nil", func(r *Report) {}},
		{"schema", func(r *Report) { r.SchemaVersion = "x" }},
		{"tool", func(r *Report) { r.Tool = "x" }},
		{"method", func(r *Report) { r.Method = "offline_replay" }},
		{"generated_at", func(r *Report) { r.GeneratedAt = "not-a-time" }},
		{"models root", func(r *Report) { r.ModelsRoot = " " }},
		{"examples root", func(r *Report) { r.ExamplesRoot = "" }},
		{"ort library", func(r *Report) { r.ORTLibrary = "" }},
		{"preprocess contract", func(r *Report) { r.PreprocessContract = "x" }},
		{"scope", func(r *Report) { r.Scope = "x" }},
		{"limitations count", func(r *Report) { r.KnownLimitations = r.KnownLimitations[:3] }},
		{"limitations wording", func(r *Report) { r.KnownLimitations[0] = "CPU only" }},
		{"cases missing", func(r *Report) { r.Cases = r.Cases[:56] }},
		{"case order", func(r *Report) { r.Cases[0], r.Cases[1] = r.Cases[1], r.Cases[0] }},
		{"case name", func(r *Report) { r.Cases[0].Name = "x" }},
		{"case package", func(r *Report) { r.Cases[0].Package = "vision/yolo26" }},
		{"case task", func(r *Report) { r.Cases[0].Task = "seg" }},
		{"case family", func(r *Report) { r.Cases[0].Family = "yolo26" }},
		{"case variant", func(r *Report) { r.Cases[0].Variant = "s" }},
		{"case asset scope", func(r *Report) { r.Cases[0].AssetScope = "official_rfdetr_seg" }},
		{"model path", func(r *Report) { r.Cases[0].ModelPath = "models/yolo11/yolo11s.onnx" }},
		{"model sha", func(r *Report) { r.Cases[0].ModelSHA256 = strings.Repeat("0", 64) }},
		{"model bytes", func(r *Report) { r.Cases[0].ModelBytes = 10 }},
		{"input size", func(r *Report) { r.Cases[0].InputSize = 320 }},
		{"configured input size", func(r *Report) { r.Cases[0].ConfiguredInputSize = 320 }},
		{"dynamic batch", func(r *Report) { r.Cases[0].DynamicBatch = true }},
		{"dynamic spatial", func(r *Report) { r.Cases[0].DynamicSpatial = true }},
		{"dims count", func(r *Report) { r.Cases[0].OnnxInputDims = r.Cases[0].OnnxInputDims[:3] }},
		{"dims channel", func(r *Report) { r.Cases[0].OnnxInputDims[1] = 1 }},
		{"dims batch", func(r *Report) { r.Cases[0].OnnxInputDims[0] = -1 }},
		{"dims spatial", func(r *Report) { r.Cases[0].OnnxInputDims[2] = 320 }},
		{"resize mode", func(r *Report) { r.Cases[0].ResizeMode = "torch_bilinear" }},
		{"image", func(r *Report) { r.Cases[0].Image = "ship.jpg" }},
		{"image sha", func(r *Report) { r.Cases[0].ImageSHA256 = strings.Repeat("0", 64) }},
		{"source width", func(r *Report) { r.Cases[0].SourceWidth = 1 }},
		{"source height", func(r *Report) { r.Cases[0].SourceHeight = 1 }},
		{"preprocess sha malformed", func(r *Report) { r.Cases[0].PreprocessSHA256 = "xyz" }},
		{"output sha uppercase", func(r *Report) { r.Cases[0].OutputSHA256 = strings.Repeat("A", 64) }},
		{"predictions zero", func(r *Report) { r.Cases[0].Predictions = 0 }},
		{"cls predictions", func(r *Report) { r.Cases[0].Predictions = 0; r.Cases[2].Predictions = 6 }},
		{"cls masks", func(r *Report) { r.Cases[2].SegMasks = 1 }},
		{"seg masks mismatch", func(r *Report) { r.Cases[1].Predictions = 2 }},
		{"seg mask pixels", func(r *Report) { r.Cases[1].MaskPixels = 0 }},
		{"non-seg masks", func(r *Report) { r.Cases[0].SegMasks = 1 }},
		{"predict ms negative", func(r *Report) { r.Cases[0].PredictMS = -1 }},
		{"predict ms nan", func(r *Report) { r.Cases[0].PredictMS = math.NaN() }},
		{"predict ms inf", func(r *Report) { r.Cases[0].PredictMS = math.Inf(1) }},
	}
	for _, m := range muts {
		t.Run(m.name, func(t *testing.T) {
			var r *Report
			if m.name == "nil" {
				if err := ValidateBasic(r); err == nil {
					t.Fatal("nil report accepted")
				}
				return
			}
			r = validReport(t)
			m.mut(r)
			if err := ValidateBasic(r); err == nil {
				t.Fatalf("mutation %q accepted", m.name)
			}
		})
	}
}

func TestIsHexSHA256(t *testing.T) {
	if !IsHexSHA256(strings.Repeat("a", 64)) {
		t.Fatal("valid digest rejected")
	}
	for _, s := range []string{
		"",
		strings.Repeat("a", 63),
		strings.Repeat("a", 65),
		strings.Repeat("A", 64),
		strings.Repeat("g", 64),
		strings.Repeat("0", 63) + "-",
	} {
		if IsHexSHA256(s) {
			t.Fatalf("invalid digest %q accepted", s)
		}
	}
}
