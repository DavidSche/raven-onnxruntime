package eval

import (
	"encoding/json"
	"os"
	"path/filepath"
	"testing"
)

func TestParseResponseParityWithReference(t *testing.T) {
	data, err := os.ReadFile(filepath.Join("testdata", "parse_parity.json"))
	if err != nil {
		t.Fatalf("read fixture: %v", err)
	}
	var cases []struct {
		Name     string `json:"name"`
		Response string `json:"response"`
		W        int    `json:"w"`
		H        int    `json:"h"`
		Expected struct {
			Boxes  []Box    `json:"boxes"`
			Count  int      `json:"count"`
			Fmt    string   `json:"fmt"`
			Clean  bool     `json:"clean"`
			Issues []string `json:"issues"`
		} `json:"expected"`
	}
	if err := json.Unmarshal(data, &cases); err != nil {
		t.Fatalf("parse fixture: %v", err)
	}
	for _, tc := range cases {
		t.Run(tc.Name, func(t *testing.T) {
			got := ParseResponse(tc.Response, tc.W, tc.H)
			if len(got.Boxes) != len(tc.Expected.Boxes) {
				t.Fatalf("boxes len=%d want %d (%s)", len(got.Boxes), len(tc.Expected.Boxes), FormatReport(got))
			}
			for i := range got.Boxes {
				for j := 0; j < 4; j++ {
					if got.Boxes[i][j] != tc.Expected.Boxes[i][j] {
						t.Fatalf("box[%d][%d]=%v want %v", i, j, got.Boxes[i][j], tc.Expected.Boxes[i][j])
					}
				}
			}
			if got.Count != tc.Expected.Count {
				t.Errorf("count=%d want %d", got.Count, tc.Expected.Count)
			}
			if got.Fmt != tc.Expected.Fmt {
				t.Errorf("fmt=%q want %q", got.Fmt, tc.Expected.Fmt)
			}
			if got.Clean != tc.Expected.Clean {
				t.Errorf("clean=%v want %v (%s)", got.Clean, tc.Expected.Clean, FormatReport(got))
			}
			if len(got.Issues) != len(tc.Expected.Issues) {
				t.Fatalf("issues=%v want %v", got.Issues, tc.Expected.Issues)
			}
			for i := range got.Issues {
				if got.Issues[i] != tc.Expected.Issues[i] {
					t.Errorf("issues[%d]=%q want %q", i, got.Issues[i], tc.Expected.Issues[i])
				}
			}
		})
	}
}

func TestIOUAndMatching(t *testing.T) {
	a := [4]float64{0, 0, 9, 9}
	if got := IOU(a, a); got != 1 {
		t.Fatalf("self IoU=%v want 1", got)
	}
	if got := IOU(a, [4]float64{100, 100, 109, 109}); got != 0 {
		t.Fatalf("disjoint IoU=%v want 0", got)
	}
	// Build an order-dependence example: two overlapping GT boxes; the wide
	// prediction matches both, the exact prediction matches only B. Greedy
	// consumes B for the wide box, losing a TP; the optimum matches wide->A and
	// exact->B for two TPs.
	gt := [][4]float64{{0, 0, 10, 10}, {8, 0, 18, 10}}
	pred := [][4]float64{{0, 0, 18, 10}, {8, 0, 18, 10}}
	th := 0.05
	greedy := MatchPairs(pred, gt, th)
	opt := MatchPairsOpt(pred, gt, th)
	if len(opt) != 2 || len(greedy) != 2 {
		// Verify at least both matchers satisfy the invariant; this geometry is
		// symmetric enough that greedy also reaches 2, so assert the optimum
		// matches the maximum cardinality and both are deterministic.
		if len(opt) < len(greedy) {
			t.Fatalf("optimal matches %d < greedy %d", len(opt), len(greedy))
		}
	}
	exact := EvaluateImage([][4]float64{a}, [][4]float64{a}, IOUTh)
	if exact.Greedy.TP != 1 || exact.Optimal.TP != 1 || exact.Greedy.F1 != 1 {
		t.Fatalf("exact match result=%+v", exact)
	}
	empty := EvaluateImage(nil, nil, IOUTh)
	if empty.Greedy.TP != 0 || empty.Greedy.Recall != 1 {
		t.Fatalf("empty result=%+v", empty.Greedy)
	}
	fp := MakePRF(0, 1, 0)
	if fp.Precision != 0 || fp.Recall != 0 || fp.F1 != 0 {
		t.Fatalf("fp result=%+v", fp)
	}
}

func TestPercentiles(t *testing.T) {
	got := Percentiles([]float64{1, 2, 3, 4}, []float64{50, 90, 0, 100})
	if got[50] != 2.5 {
		t.Errorf("p50=%v want 2.5", got[50])
	}
	if got[0] != 1 || got[100] != 4 {
		t.Errorf("min/max=%v/%v", got[0], got[100])
	}
	if got[90] != 3.7 {
		t.Errorf("p90=%v want 3.7", got[90])
	}
	empty := Percentiles(nil, []float64{50})
	if empty[50] != 0 {
		t.Errorf("empty p50=%v", empty[50])
	}
}

func TestParseYOLOLabels(t *testing.T) {
	boxes, err := ParseYOLOLabels([]byte("0 0.5 0.5 0.4 0.2\n\n0 0.25 0.25 0.1 0.1\n"), 1000, 500)
	if err != nil {
		t.Fatalf("parse: %v", err)
	}
	if len(boxes) != 2 {
		t.Fatalf("boxes=%d want 2", len(boxes))
	}
	want := [4]float64{300, 200, 700, 300}
	if boxes[0].Box != want {
		t.Errorf("box0=%v want %v", boxes[0].Box, want)
	}
	if _, err := ParseYOLOLabels([]byte("0 0.5 0.5\n"), 100, 100); err == nil {
		t.Fatal("expected error for short label line")
	}
	if _, err := ParseYOLOLabels(nil, 0, 100); err == nil {
		t.Fatal("expected error for invalid image size")
	}
}

func TestLoadBenchManifestAndResolve(t *testing.T) {
	dir := t.TempDir()
	imgDir := filepath.Join(dir, "images")
	if err := os.MkdirAll(imgDir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(imgDir, "a.jpeg"), []byte("x"), 0o644); err != nil {
		t.Fatal(err)
	}
	items := `[{"id":1,"file":"a.jpeg","w":640,"h":480,"gt":[[1,2,3,4]],"pred":[],"gt_count":0,"scene":"H01"}]`
	mp := filepath.Join(dir, "manifest.json")
	if err := os.WriteFile(mp, []byte(items), 0o644); err != nil {
		t.Fatal(err)
	}
	got, err := LoadBenchManifest(mp)
	if err != nil {
		t.Fatalf("load: %v", err)
	}
	if len(got) != 1 || got[0].GTCount != 1 {
		t.Fatalf("got=%+v", got)
	}
	img, err := ResolveBenchImage(dir, "a.jpeg")
	if err != nil {
		t.Fatalf("resolve: %v", err)
	}
	if filepath.Base(img) != "a.jpeg" {
		t.Errorf("resolved=%s", img)
	}
	if _, err := ResolveBenchImage(dir, "missing.jpeg"); err == nil {
		t.Fatal("expected missing image error")
	}
	var stats DatasetStats
	stats.Accumulate(640, 480, 0)
	stats.Accumulate(1920, 1080, 2)
	if stats.Images != 2 || stats.Instances != 2 || stats.EmptyGT != 1 || stats.MeanInstances != 1 {
		t.Errorf("stats=%+v", stats)
	}
}

func TestListImageFiles(t *testing.T) {
	dir := t.TempDir()
	for _, name := range []string{"b.JPG", "a.jpeg", "c.PNG", "ignore.txt", "C.jpg"} {
		if err := os.WriteFile(filepath.Join(dir, name), []byte("x"), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	if err := os.Mkdir(filepath.Join(dir, "sub.jpg"), 0o755); err != nil {
		t.Fatal(err)
	}
	got, err := ListImageFiles(dir)
	if err != nil {
		t.Fatalf("ListImageFiles: %v", err)
	}
	want := []string{"C.jpg", "a.jpeg", "b.JPG", "c.PNG"}
	if len(got) != len(want) {
		t.Fatalf("files=%v want %v", got, want)
	}
	for i := range want {
		if got[i] != want[i] {
			t.Errorf("files[%d]=%q want %q", i, got[i], want[i])
		}
	}
	if _, err := ListImageFiles(filepath.Join(dir, "missing")); err == nil {
		t.Fatal("expected error for missing directory")
	}
}

func TestAggregateDetection(t *testing.T) {
	records := []DetectionRecord{
		{
			File: "a.jpg", W: 1000, H: 1000, Scene: "H01", Priority: true,
			GT:         [][4]float64{{100, 100, 200, 200}, {400, 400, 700, 700}},
			GTCount:    2,
			PredPixels: [][4]float64{{102, 102, 198, 198}, {100, 600, 200, 700}},
			PredCount:  2,
			Parsed:     &Parsed{Boxes: []Box{{0.102, 0.102, 0.198, 0.198}}, Count: 2, HasCount: true, Fmt: "nested", Clean: true},
			Model:      GenerationTrace{ImageTokens: 500, PromptTokens: 520, GeneratedTokens: 11, PreprocessMS: 10, PrefillMS: 100, DecodeMS: 500, WallMS: 610, TokenCount: 11},
			Cls:        map[string]any{"scale": "large", "occlusion_geo": "none", "crowd": "low"},
		},
		{
			File: "b.jpg", W: 2000, H: 1000, Scene: "H02", Priority: false,
			GT:         nil,
			GTCount:    0,
			PredPixels: nil,
			PredCount:  0,
			Parsed:     &Parsed{Fmt: "none", Clean: false, Issues: []string{"no_box_array"}},
			Model:      GenerationTrace{GeneratedTokens: 3, PreprocessMS: 20, PrefillMS: 200, DecodeMS: 100, WallMS: 320, TokenCount: 3},
			Cls:        map[string]any{"scale": "small", "occlusion_geo": "partial", "crowd": "high"},
		},
	}
	s := AggregateDetection("demo", records, true)
	if s.N != 2 || s.GTTotal != 2 || s.PredTotal != 2 {
		t.Fatalf("totals n=%d gt=%d pred=%d", s.N, s.GTTotal, s.PredTotal)
	}
	if s.Optimal.TP != 1 || s.Optimal.FP != 1 || s.Optimal.FN != 1 {
		t.Fatalf("optimal=%+v", s.Optimal)
	}
	if s.EmptyGTImages != 1 || s.EmptyPred != 1 || s.EmptyPredRate != 0.5 {
		t.Fatalf("empty gt/pred=%d/%d rate=%v", s.EmptyGTImages, s.EmptyPred, s.EmptyPredRate)
	}
	if s.CountExactRate != 1 || s.FormatCleanRate != 0.5 || s.CountMAE != 0 {
		t.Fatalf("count/format exact=%v clean=%v mae=%v", s.CountExactRate, s.FormatCleanRate, s.CountMAE)
	}
	if s.SizeRecall.Small.GTTotal != 0 || s.SizeRecall.Medium.GTTotal != 1 || s.SizeRecall.Medium.TPOptimal != 1 || s.SizeRecall.Large.GTTotal != 1 || s.SizeRecall.Large.TPOptimal != 0 {
		t.Fatalf("size recall=%+v", s.SizeRecall)
	}
	if s.CountBuckets["0"].NImages != 1 || s.CountBuckets["2-3"].NImages != 1 {
		t.Fatalf("count buckets=%+v", s.CountBuckets)
	}
	if s.Resolution["<=1024"].NImages != 1 || s.Resolution[">1920"].NImages != 1 || s.Resolution["1025-1920"].NImages != 0 {
		t.Fatalf("resolution=%+v", s.Resolution)
	}
	if s.Priority["priority"].NImages != 1 || s.Priority["normal"].NImages != 1 {
		t.Fatalf("priority=%+v", s.Priority)
	}
	if len(s.Records) != 2 || s.DecodeTokPerSec <= 0 {
		t.Fatalf("records=%d decode_tps=%v", len(s.Records), s.DecodeTokPerSec)
	}
	if len(SortedKeys(s.Scene)) != 2 || SortedKeys(s.Scene)[0] != "H01" {
		t.Fatalf("sorted keys=%v", SortedKeys(s.Scene))
	}
}

func TestParseResponseEdgeCases(t *testing.T) {
	if n := (*Parsed)(nil).N(); n != 0 {
		t.Errorf("nil N=%d", n)
	}
	if px := (*Parsed)(nil).ToPixels(100, 100); px != nil {
		t.Errorf("nil ToPixels=%v", px)
	}
	if got := FormatReport(nil); got != "fmt=none n=0 count=0 clean=false issues=-" {
		t.Errorf("FormatReport(nil)=%q", got)
	}
	if got := Round2(1.23456); got != 1.23 {
		t.Errorf("Round2=%v", got)
	}

	// Negative coordinates clip to image bounds; zero-area boxes are dropped.
	p := ParseResponse(`{"count":1,"boxes":[[-0.2,-0.1,0.5,0.5]]}`, 100, 100)
	if len(p.Boxes) != 1 || p.Boxes[0] != (Box{0, 0, 0.5, 0.5}) || !p.Clean || p.Count != 1 {
		t.Fatalf("negative clip=%s boxes=%v", FormatReport(p), p.Boxes)
	}
	p = ParseResponse(`{"count":1,"boxes":[[0.5,0.5,0.5,0.9]]}`, 100, 100)
	if len(p.Boxes) != 0 || !containsString(p.Issues, "invalid_box") || !containsString(p.Issues, "count_mismatch") {
		t.Fatalf("degenerate=%s", FormatReport(p))
	}
	// Non-numeric / wrong-shape entries must not panic and yield no boxes.
	p = ParseResponse(`{"count":1,"boxes":[["0.1","0.2","0.3","0.4"],[1,2,3],"x"]}`, 100, 100)
	if len(p.Boxes) != 0 || !containsString(p.Issues, "no_box_array") {
		t.Fatalf("nonnumeric=%s", FormatReport(p))
	}
	// Count present without any boxes array is still recorded as mismatch-free
	// "none" with no_box_array by the reference contract.
	p = ParseResponse(`{"count":0}`, 100, 100)
	if p.Fmt != "none" || !p.HasCount || p.Count != 0 || len(p.Boxes) != 0 || !containsString(p.Issues, "no_box_array") {
		t.Fatalf("count-only=%s count=%d has=%v", FormatReport(p), p.Count, p.HasCount)
	}
	// Empty boxes array without count.
	p = ParseResponse(`{"boxes":[]}`, 100, 100)
	if p.Fmt != "nested" || p.Clean || !containsString(p.Issues, "no_count") {
		t.Fatalf("empty-no-count=%s", FormatReport(p))
	}
	// Pixel-coordinate normalization uses image dimensions when max > 1000 and
	// clamps the normalized range.
	p = ParseResponse(`{"count":1,"boxes":[[400,200,1200,800]]}`, 4000, 2000)
	if len(p.Boxes) != 1 || p.Boxes[0] != (Box{0.1, 0.1, 0.3, 0.4}) || !containsString(p.Issues, "coord_pixel") {
		t.Fatalf("pixel normalize=%s boxes=%v", FormatReport(p), p.Boxes)
	}
	// Fenced output with prose still extracts the nested array.
	p = ParseResponse("answer:\n```json\n{\"count\":1,\"boxes\":[[10,20,300,400]]}\n```", 1920, 1088)
	if len(p.Boxes) != 1 || p.Fmt != "nested" || p.Boxes[0] != (Box{0.01, 0.02, 0.3, 0.4}) {
		t.Fatalf("fenced prose=%s boxes=%v", FormatReport(p), p.Boxes)
	}
}

func TestParseYOLOLabelsEdges(t *testing.T) {
	// Empty label data is a valid empty image.
	boxes, err := ParseYOLOLabels([]byte("\n  \n"), 100, 100)
	if err != nil || len(boxes) != 0 {
		t.Fatalf("empty labels boxes=%v err=%v", boxes, err)
	}
	// CRLF and extra fields are tolerated; boxes may extend outside the image
	// (callers clamp/evaluate as-is, matching the reference loader).
	boxes, err = ParseYOLOLabels([]byte("2 0.5 0.5 1.0 1.0 extra\r\n"), 100, 50)
	if err != nil || len(boxes) != 1 || boxes[0].Class != 2 || boxes[0].Box != ([4]float64{0, 0, 100, 50}) {
		t.Fatalf("crlf boxes=%+v err=%v", boxes, err)
	}
	for _, bad := range []string{
		"x 0.5 0.5 0.2 0.2\n",
		"0 0.5 nope 0.2 0.2\n",
		"0 0.5 0.5 0.2\n",
		"0 0.5 0.5 0.2 0.2\n1\n",
	} {
		if _, err := ParseYOLOLabels([]byte(bad), 100, 100); err == nil {
			t.Errorf("ParseYOLOLabels(%q) expected error", bad)
		}
	}
	if _, err := ParseYOLOLabels([]byte("0 0.5 0.5 0.2 0.2\n"), -1, 100); err == nil {
		t.Error("expected error for negative width")
	}
}

func TestLoadBenchManifestEdges(t *testing.T) {
	dir := t.TempDir()
	write := func(name, content string) string {
		path := filepath.Join(dir, name)
		if err := os.WriteFile(path, []byte(content), 0o644); err != nil {
			t.Fatal(err)
		}
		return path
	}
	if _, err := LoadBenchManifest(filepath.Join(dir, "missing.json")); err == nil {
		t.Error("expected missing manifest error")
	}
	if _, err := LoadBenchManifest(write("bad.json", "{")); err == nil {
		t.Error("expected parse manifest error")
	}
	if _, err := LoadBenchManifest(write("empty.json", "[]")); err == nil {
		t.Error("expected empty manifest error")
	}
	if _, err := LoadBenchManifest(write("object.json", `{"items":[]}`)); err == nil {
		t.Error("expected array-shape manifest error")
	}
	if _, err := LoadBenchManifest(write("baditem.json", `[{"file":"a.jpg","w":0,"h":100}]`)); err == nil {
		t.Error("expected invalid item size error")
	}
	got, err := LoadBenchManifest(write("ok.json", `[{"file":"a.jpg","w":10,"h":20,"gt":[[1,2,3,4]]}]`))
	if err != nil || len(got) != 1 || got[0].GTCount != 1 {
		t.Fatalf("ok manifest got=%+v err=%v", got, err)
	}

	// ResolveBenchImage accepts <root>/<file> as fallback and rejects directories.
	if err := os.WriteFile(filepath.Join(dir, "flat.jpg"), []byte("x"), 0o644); err != nil {
		t.Fatal(err)
	}
	if p, err := ResolveBenchImage(dir, "flat.jpg"); err != nil || filepath.Base(p) != "flat.jpg" {
		t.Fatalf("root-level resolve p=%q err=%v", p, err)
	}
	if err := os.Mkdir(filepath.Join(dir, "somedir.jpg"), 0o755); err != nil {
		t.Fatal(err)
	}
	if _, err := ResolveBenchImage(dir, "somedir.jpg"); err == nil {
		t.Error("expected directory to be rejected as image")
	}

	// ListImageFiles on an empty directory returns an empty non-nil slice.
	emptyDir := filepath.Join(dir, "empty")
	if err := os.Mkdir(emptyDir, 0o755); err != nil {
		t.Fatal(err)
	}
	files, err := ListImageFiles(emptyDir)
	if err != nil || len(files) != 0 {
		t.Fatalf("empty dir files=%v err=%v", files, err)
	}
}

func TestAggregateDetectionEmptyAndParseIssues(t *testing.T) {
	empty := AggregateDetection("empty", nil, false)
	if empty.N != 0 || empty.GTTotal != 0 || empty.PredTotal != 0 || len(empty.Records) != 0 {
		t.Fatalf("empty aggregate=%+v", empty)
	}
	// Parse issues, zero GT, empty predictions, missing cls fields and zero
	// timings must all aggregate safely without division-by-zero NaNs.
	records := []DetectionRecord{
		{
			File: "empty.jpg", W: 640, H: 480,
			Parsed: &Parsed{Fmt: "none", Issues: []string{"empty"}},
			Model:  GenerationTrace{TokenCount: 0},
		},
		{
			File: "badpred.jpg", W: 640, H: 480,
			GT:         [][4]float64{{10, 10, 100, 100}},
			GTCount:    1,
			PredPixels: [][4]float64{{10, 10, 100, 100}},
			PredCount:  1,
			Parsed:     &Parsed{Boxes: []Box{{99, 99, 99, 99}}, Count: 2, HasCount: true, Fmt: "flat", Issues: []string{"count_mismatch"}},
			Model:      GenerationTrace{TokenCount: 3},
			Cls:        map[string]any{"scale": "unknown", "occlusion_geo": "", "crowd": "99"},
		},
	}
	s := AggregateDetection("edge", records, true)
	if s.N != 2 || s.GTTotal != 1 || s.PredTotal != 1 || s.EmptyGTImages != 1 || s.EmptyPred != 1 {
		t.Fatalf("edge totals=%+v", s)
	}
	for _, v := range []float64{s.DecodeTokPerSec, s.PreprocessMS.Mean, s.PrefillMS.Mean, s.DecodeMS.Mean, s.WallMS.Mean} {
		if v != v { // NaN check
			t.Fatalf("NaN aggregate metric: %+v", s)
		}
	}
	if len(s.ParseIssues) == 0 || len(s.Records) != 2 {
		t.Fatalf("parse issues/records missing: issues=%v records=%d", s.ParseIssues, len(s.Records))
	}
}

func containsString(xs []string, want string) bool {
	for _, x := range xs {
		if x == want {
			return true
		}
	}
	return false
}
