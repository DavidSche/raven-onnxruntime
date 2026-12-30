package main

import (
	"testing"

	"github.com/DavidSche/raven-onnxruntime/vision/wevisone"
)

func TestProtocolChecksPass(t *testing.T) {
	checks := protocolChecks()
	if len(checks) < 5 {
		t.Fatalf("protocol checks=%d want >=5", len(checks))
	}
	seen := map[string]bool{}
	for _, c := range checks {
		if c.ID == "" || c.Check == "" || c.Expected == "" || c.Actual == "" {
			t.Errorf("incomplete protocol check: %+v", c)
		}
		if seen[c.ID] {
			t.Errorf("duplicate protocol check id %q", c.ID)
		}
		seen[c.ID] = true
		if !c.Pass {
			t.Errorf("protocol check %s failed: expected=%s actual=%s", c.ID, c.Expected, c.Actual)
		}
	}
	for _, id := range []string{"protocol/empty_none", "protocol/duplicate_native", "protocol/duplicate_json", "protocol/invalid_coordinate", "protocol/stop_token"} {
		if !seen[id] {
			t.Errorf("missing protocol check %q", id)
		}
	}
}

func TestFillItemsConvertsNormalizedBoxesToPixels(t *testing.T) {
	c := capCase{}
	items := []wevisone.TaskItem{
		{Box: [4]float64{0.1, 0.2, 0.5, 0.75}, Label: "person"},
		// Degenerate box is recorded in Norm but must not be emitted as a pixel box.
		{Box: [4]float64{0.6, 0.6, 0.6, 0.8}, Label: "bad"},
		{Box: [4]float64{0.7, 0.1, 1.2, 0.4}, Label: "out_of_range"},
	}
	fillItems(&c, items, 1000, 500)
	if c.ItemCount != 3 || len(c.BoxesPixels) != 1 {
		t.Fatalf("items=%d pixel boxes=%d", c.ItemCount, len(c.BoxesPixels))
	}
	want := [4]float64{100, 100, 500, 375}
	for i := range want {
		if c.BoxesPixels[0][i] != want[i] {
			t.Fatalf("pixel box=%v want %v", c.BoxesPixels[0], want)
		}
	}
	if len(c.Labels) != 3 || c.Labels[0] != "person" {
		t.Fatalf("labels=%v", c.Labels)
	}
	// Ensure nil/empty input clears prior fields.
	fillItems(&c, nil, 10, 10)
	if c.ItemCount != 0 || len(c.BoxesPixels) != 0 || len(c.Labels) != 0 {
		t.Fatalf("fillItems did not clear: %+v", c)
	}
}

func TestMakeSummary(t *testing.T) {
	cases := []capCase{
		{Category: "ocr", Pass: true},
		{Category: "ocr", Pass: false},
		{Category: "counting", Pass: true},
	}
	s := makeSummary(cases)
	if s.Total != 3 || s.Pass != 2 || s.ByCategory["ocr"] != 2 || s.PassCat["ocr"] != 1 || s.ByCategory["counting"] != 1 || s.PassCat["counting"] != 1 {
		t.Fatalf("summary=%+v", s)
	}
}

func TestBuildFailureSamplesStratified(t *testing.T) {
	cases := []capCase{
		{ID: "ocr/ok", Category: "ocr", Fixture: "ok.png", Pass: true},
		{ID: "ocr/a", Category: "ocr", Fixture: "a.png", Pass: false, PassReason: "syntax mismatch", Response: "bad answer"},
		{ID: "ocr/b", Category: "ocr", Fixture: "b.png", Pass: false, Error: "boom", Response: "partial"},
		{ID: "refer/c", Category: "referring", Fixture: "c.png", Pass: false, PassReason: "IoU too low", Response: "box"},
		{ID: "protocol/d", Category: "", Pass: false, PassReason: "protocol failed"},
	}
	got := buildFailureSamples(cases, 1)
	if len(got) != 3 {
		t.Fatalf("samples=%d want 3: %+v", len(got), got)
	}
	if got[0].Category != "ocr" || got[0].CaseID != "ocr/a" || got[0].ResponsePreview != "bad answer" || got[0].Reason != "syntax mismatch" {
		t.Fatalf("ocr sample=%+v", got[0])
	}
	if got[1].Category != "referring" || got[1].CaseID != "refer/c" {
		t.Fatalf("referring sample=%+v", got[1])
	}
	if got[2].Category != "uncategorized" || got[2].CaseID != "protocol/d" || got[2].Reason != "protocol failed" {
		t.Fatalf("uncategorized sample=%+v", got[2])
	}
	// The second ocr failure is capped out at limit=1.
	for _, s := range got {
		if s.CaseID == "ocr/b" {
			t.Fatalf("ocr category was not capped: %+v", got)
		}
	}
	if s := buildFailureSamples(cases, 0); s != nil {
		t.Fatalf("limit=0 samples=%v want nil", s)
	}
	if s := buildFailureSamples(nil, 5); s != nil {
		t.Fatalf("nil cases samples=%v want nil", s)
	}
	// Error field and default reason are preserved when PassReason is empty.
	errCases := []capCase{{ID: "x", Category: "ocr", Pass: false, Error: "boom"}}
	errGot := buildFailureSamples(errCases, 5)
	if len(errGot) != 1 || errGot[0].Error != "boom" || errGot[0].Reason != "execution error" {
		t.Fatalf("error sample=%+v", errGot)
	}
}
