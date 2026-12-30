package main

import (
	"image"
	"math"
	"reflect"
	"testing"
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
		maxBoxes, chunk, threads int
		ok                       bool
	}{
		{64, 8, 8, true},
		{49, 8, 0, true},
		{64, 1, 1, true},
		{0, 8, 8, false},
		{-1, 8, 8, false},
		{64, 0, 8, false},
		{64, -1, 8, false},
		{64, 8, -1, false},
	} {
		err := validateMaskOptions(tc.maxBoxes, tc.chunk, tc.threads)
		if tc.ok && err != nil {
			t.Fatalf("validateMaskOptions(%d,%d,%d) = %v, want nil", tc.maxBoxes, tc.chunk, tc.threads, err)
		}
		if !tc.ok && err == nil {
			t.Fatalf("validateMaskOptions(%d,%d,%d) = nil, want error", tc.maxBoxes, tc.chunk, tc.threads)
		}
	}
}
