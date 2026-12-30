package main

import (
	"image"
	"math"
	"reflect"
	"strings"
	"testing"

	"github.com/DavidSche/raven-onnxruntime/tools/vlm_m18/internal/crossval"
)

func TestParseSets(t *testing.T) {
	got, err := parseSets(" examples, bench200 ,extra402,val602 ")
	if err != nil {
		t.Fatal(err)
	}
	if want := []string{"examples", "bench200", "extra402", "val602"}; !reflect.DeepEqual(got, want) {
		t.Fatalf("got %v want %v", got, want)
	}
	if got, err := parseSets("examples,,bench200,"); err != nil || !reflect.DeepEqual(got, []string{"examples", "bench200"}) {
		t.Fatalf("empty parts: got %v err %v", got, err)
	}
	for _, bad := range []string{"", " , ", "examples,examples", "bogus", "examples,unknown"} {
		if got, err := parseSets(bad); err == nil {
			t.Fatalf("parseSets(%q) = %v, want error", bad, got)
		}
	}
}

func TestSelectEvenlySpaced(t *testing.T) {
	files := []string{"a", "b", "c", "d", "e"}
	for _, tc := range []struct {
		limit int
		want  []string
	}{
		{0, []string{"a", "b", "c", "d", "e"}},
		{-1, []string{"a", "b", "c", "d", "e"}},
		{5, []string{"a", "b", "c", "d", "e"}},
		{9, []string{"a", "b", "c", "d", "e"}},
		{1, []string{"a"}},
		{2, []string{"a", "e"}},
		{3, []string{"a", "c", "e"}},
		{4, []string{"a", "b", "d", "e"}},
	} {
		got := selectEvenlySpaced(files, tc.limit)
		if !reflect.DeepEqual(got, tc.want) {
			t.Fatalf("limit=%d got %v want %v", tc.limit, got, tc.want)
		}
		if tc.limit <= 0 || tc.limit >= len(files) {
			got[0] = "mutated"
			if files[0] != "a" {
				t.Fatalf("result aliases input for limit=%d", tc.limit)
			}
		}
	}
}

func TestBoxHelpers(t *testing.T) {
	if !validNormalizedBox([4]float64{0, 0, 1, 1}) {
		t.Fatal("full-frame box should be valid")
	}
	for _, bad := range [][4]float64{
		{0.5, 0, 0.5, 1},
		{0, 0.5, 1, 0.5},
		{-0.1, 0, 1, 1},
		{0, 0, 1.1, 1},
		{math.NaN(), 0, 1, 1},
		{0, 0, math.Inf(1), 1},
	} {
		if validNormalizedBox(bad) {
			t.Fatalf("%v should be invalid", bad)
		}
	}
	got := normBoxToPixels([4]float64{0.25, 0.5, 0.75, 1}, 1920, 1088)
	want := [4]float64{480, 544, 1440, 1088}
	if got != want {
		t.Fatalf("normBoxToPixels=%v want %v", got, want)
	}
	scaled := scaleBoxTo(1280, 725, 1920, 1088, [4]float64{100, 100, 300, 400})
	wantScaled := [4]float64{150, 100.0 * 1088 / 725, 450, 400.0 * 1088 / 725}
	for i := range scaled {
		if math.Abs(scaled[i]-wantScaled[i]) > 1e-9 {
			t.Fatalf("scaleBoxTo[%d]=%v want %v", i, scaled[i], wantScaled[i])
		}
	}
	if got := rectToBox(image.Rect(10, 20, 30, 50)); got != ([4]float64{10, 20, 30, 50}) {
		t.Fatalf("rectToBox=%v", got)
	}
	if !validPositiveBox([4]float64{0, 0, 1, 1}) || validPositiveBox([4]float64{0, 0, 0, 1}) || validPositiveBox([4]float64{1, 0, 0, 1}) {
		t.Fatal("validPositiveBox semantics")
	}
	if !finiteBox([4]float64{0, 0, 1, 1}) || finiteBox([4]float64{0, math.NaN(), 1, 1}) || finiteBox([4]float64{0, 0, math.Inf(-1), 1}) {
		t.Fatal("finiteBox semantics")
	}
}

func TestAppendErrAndEnvDefault(t *testing.T) {
	if got := appendErr("", "a"); got != "a" {
		t.Fatalf("got %q", got)
	}
	if got := appendErr("a", "b"); got != "a; b" {
		t.Fatalf("got %q", got)
	}
	t.Setenv("RAVEN_TEST_ENV_DEFAULT_KEY", "")
	if got := envDefault("RAVEN_TEST_ENV_DEFAULT_KEY", "fallback"); got != "fallback" {
		t.Fatalf("got %q", got)
	}
	t.Setenv("RAVEN_TEST_ENV_DEFAULT_KEY", "value")
	if got := envDefault("RAVEN_TEST_ENV_DEFAULT_KEY", "fallback"); got != "value" {
		t.Fatalf("got %q", got)
	}
}

func TestValidateMaskOptions(t *testing.T) {
	for _, tc := range []struct {
		mode                     string
		provider                 string
		maxBoxes, chunk, threads int
		ok                       bool
	}{
		{"full", "cpu", 64, 8, 8, true},
		{"full", "cuda", 64, 8, 8, true},
		{"full", "cpu", 49, 8, 0, true},
		{"full", "cpu", 64, 1, 1, true},
		{"disabled", "cpu", 64, 8, 8, true},
		{"disabled", "cuda", 64, 8, 8, false},
		{"", "cpu", 64, 8, 8, false},
		{"other", "cpu", 64, 8, 8, false},
		{"full", "", 64, 8, 8, false},
		{"full", "CPU", 64, 8, 8, false},
		{"full", "gpu", 64, 8, 8, false},
		{"full", "cpu", 0, 8, 8, false},
		{"full", "cpu", -1, 8, 8, false},
		{"full", "cpu", 64, 0, 8, false},
		{"full", "cpu", 64, -1, 8, false},
		{"full", "cpu", 64, 8, -1, false},
	} {
		err := validateMaskOptions(tc.mode, tc.maxBoxes, tc.chunk, tc.threads, tc.provider)
		if tc.ok && err != nil {
			t.Fatalf("validateMaskOptions(%s,%s,%d,%d,%d) = %v, want nil", tc.mode, tc.provider, tc.maxBoxes, tc.chunk, tc.threads, err)
		}
		if !tc.ok && err == nil {
			t.Fatalf("validateMaskOptions(%s,%s,%d,%d,%d) = nil, want error", tc.mode, tc.provider, tc.maxBoxes, tc.chunk, tc.threads)
		}
	}
}

func TestMaskProviderHelpers(t *testing.T) {
	if got := maskScopeText(crossval.MaskDecodeModeFull, crossval.MaskProviderCUDA); !strings.Contains(got, "mask_provider=cuda") || !strings.Contains(got, "pseudo-reference") {
		t.Fatalf("CUDA maskScopeText=%q", got)
	}
	if got := maskScopeText(crossval.MaskDecodeModeFull, crossval.MaskProviderCPU); !strings.Contains(got, "mask_provider=cpu") || !strings.Contains(got, "pseudo-reference") {
		t.Fatalf("CPU maskScopeText=%q", got)
	}
	if got := maskDecodeModeNote(crossval.MaskDecodeModeFull, crossval.MaskProviderCUDA); !strings.Contains(got, "cuda-first-decode-profile") || !strings.Contains(got, "fail-closed") {
		t.Fatalf("CUDA maskDecodeModeNote=%q", got)
	}
	if got := maskProviderNote(crossval.MaskProviderCUDA); !strings.Contains(got, "mask_parity_tolerance=0.005") || !strings.Contains(got, "mask_certified") {
		t.Fatalf("CUDA maskProviderNote=%q", got)
	}
	if got := maskProviderNote(crossval.MaskProviderCPU); !strings.Contains(got, "mask_parity_tolerance=0.002") || !strings.Contains(got, "mask_certified") {
		t.Fatalf("CPU maskProviderNote=%q", got)
	}
	if got := maskNumericsText(crossval.MaskProviderCUDA); !strings.Contains(got, "opt-in") || !strings.Contains(got, "0.005") {
		t.Fatalf("CUDA maskNumericsText=%q", got)
	}
	if got := maskNumericsText(crossval.MaskProviderCPU); !strings.Contains(got, "CPU") || !strings.Contains(got, "0.002") {
		t.Fatalf("CPU maskNumericsText=%q", got)
	}
	if validNormalizedBox([4]float64{0, 0, 1, 1}) != true {
		t.Fatal("unexpected box helper regression")
	}
}

func TestEvalCacheKeyAndCloneRecord(t *testing.T) {
	gt := [][4]float64{{0, 0, 10, 10}}
	a := evalCacheKey("images/a.jpg", gt, "full", "cpu", 1280, 300, 42, 64)
	b := evalCacheKey("images/a.jpg", gt, "full", "cpu", 1280, 300, 42, 64)
	c := evalCacheKey("images/a.jpg", gt, "disabled", "cpu", 1280, 300, 42, 64)
	d := evalCacheKey("images/a.jpg", gt, "full", "cuda", 1280, 300, 42, 64)
	if a != b || a == c || a == d || c == d {
		t.Fatalf("cache keys a=%q b=%q c=%q d=%q", a, b, c, d)
	}
	orig := crossval.Record{
		File: "a.jpg", VLMBoxes: [][4]float64{{1, 2, 3, 4}}, VLMMaskBoxesWork: [][4]float64{{5, 6, 7, 8}},
		YOLOBoxes: [][4]float64{{9, 10, 11, 12}}, YOLOMaskBoxesWork: [][4]float64{{13, 14, 15, 16}},
		MaskPairs: []crossval.MaskPair{{VLMIndex: 0}}, GTBoxes: [][4]float64{{17, 18, 19, 20}},
	}
	cp := cloneRecord(orig)
	cp.VLMBoxes[0][0] = 99
	cp.VLMMaskBoxesWork[0][0] = 99
	cp.YOLOBoxes[0][0] = 99
	cp.YOLOMaskBoxesWork[0][0] = 99
	cp.MaskPairs[0].VLMIndex = 99
	cp.GTBoxes[0][0] = 99
	if orig.VLMBoxes[0][0] != 1 || orig.VLMMaskBoxesWork[0][0] != 5 || orig.YOLOBoxes[0][0] != 9 || orig.YOLOMaskBoxesWork[0][0] != 13 || orig.MaskPairs[0].VLMIndex != 0 || orig.GTBoxes[0][0] != 17 {
		t.Fatalf("cloneRecord aliases original slices: %+v", orig)
	}
}
