package wevisone

import (
	"context"
	"image"
	"strings"
	"testing"

	"github.com/DavidSche/raven-onnxruntime/vision/vlm"
)

func TestParseTaskItemsAndPoints(t *testing.T) {
	// Detection-style response from the M1 golden fixture.
	text := `<ref>all objects</ref><box><249><311><749><716>,<300><365><448><441></box><|im_end|>`
	items := ParseTaskItems(text)
	if len(items) != 2 {
		t.Fatalf("items=%d want 2 (%+v)", len(items), items)
	}
	if items[0].Label != "all objects" || items[0].Box[0] < 0.248 || items[0].Box[0] > 0.250 {
		t.Fatalf("item0=%+v", items[0])
	}
	if items[1].Box[2] < 0.447 || items[1].Box[2] > 0.449 {
		t.Fatalf("item1=%+v", items[1])
	}
	// Segmentation response with <OBJ> suffixes.
	seg := ParseTaskItems(`<ref>all objects</ref><box><249><311><749><716><OBJ>,<300><365><448><441><OBJ></box><|im_end|>`)
	if len(seg) != 2 {
		t.Fatalf("seg items=%d want 2", len(seg))
	}
	// Point protocol.
	pts := ParseTaskItems(`<ref>person</ref><point><500><600></point><point><250><750></point><|im_end|>`)
	if len(pts) != 2 || pts[0].Point != [2]float64{0.5, 0.6} || pts[1].Point != [2]float64{0.25, 0.75} {
		t.Fatalf("points=%+v", pts)
	}
	if pts[0].Label != "person" {
		t.Fatalf("point label=%q", pts[0].Label)
	}
	if got := ParsePoints(`<ref>a</ref><point><100><200></point>`); len(got) != 1 || got[0] != [2]float64{0.1, 0.2} {
		t.Fatalf("ParsePoints=%+v", got)
	}
	// none / empty response yields no items.
	if got := ParseTaskItems(`<ref>x</ref><box>none</box><|im_end|>`); len(got) != 0 {
		t.Fatalf("none items=%+v", got)
	}
	if got := ParseTaskItems(""); len(got) != 0 {
		t.Fatalf("empty items=%+v", got)
	}
	// Out-of-range point ignored.
	if got := ParseTaskItems(`<point><1001><200></point>`); len(got) != 0 {
		t.Fatalf("range point=%+v", got)
	}
	// Label carries across multiple boxes until the next ref.
	multi := ParseTaskItems(`<ref>first</ref><box><0><0><100><100></box><box><200><200><300><300></box>`)
	if len(multi) != 2 || multi[0].Label != "first" || multi[1].Label != "first" {
		t.Fatalf("multi=%+v", multi)
	}
}

func TestWholeImageBoxPostprocess(t *testing.T) {
	degenerate := [4]float64{0, 0.001, 1, 1}
	if !IsWholeImageBox(degenerate) {
		t.Fatalf("model degenerate box %v not detected", degenerate)
	}
	trueCases := [][4]float64{
		{0, 0, 1, 1},
		{0.01, 0.01, 0.99, 0.99},
		{0, 0.02, 0.98, 1},
	}
	for _, b := range trueCases {
		if !IsWholeImageBox(b) {
			t.Fatalf("expected whole-image box %v", b)
		}
	}
	falseCases := [][4]float64{
		{0.05, 0, 1, 1},      // left edge too far in
		{0, 0, 0.95, 1},      // narrow
		{0.5, 0.5, 0.9, 0.9}, // small
		{0.2, 0.2, 0.2, 0.8}, // zero width
		{-0.01, 0, 1, 1},     // out of range
		{0, 0, 1.01, 1},      // out of range
		{0.1, 0.1, 0.1, 0.1}, // point-like
	}
	for _, b := range falseCases {
		if IsWholeImageBox(b) {
			t.Fatalf("unexpected whole-image box %v", b)
		}
	}

	orig := []TaskItem{
		{Box: degenerate, Label: "red circles"},
		{Box: [4]float64{0.1, 0.2, 0.3, 0.4}, Label: "person"},
		{Point: [2]float64{0.5, 0.6}, Label: "person"},
		{Box: [4]float64{0.01, 0.01, 0.99, 0.99}, Label: "red circles"},
	}
	filtered := FilterWholeImageBoxes(orig)
	if len(filtered) != 2 {
		t.Fatalf("filtered=%d want 2 (%+v)", len(filtered), filtered)
	}
	if filtered[0].Label != "person" || filtered[0].Box[0] != 0.1 {
		t.Fatalf("box item not preserved: %+v", filtered[0])
	}
	if filtered[1].Point != [2]float64{0.5, 0.6} || filtered[1].Label != "person" {
		t.Fatalf("point item not preserved: %+v", filtered[1])
	}
	if len(orig) != 4 || orig[0].Box != degenerate {
		t.Fatalf("input slice mutated: %+v", orig)
	}
	if got := postprocessTaskItems(orig, TaskRequest{}); len(got) != 4 {
		t.Fatalf("default postprocess must keep all items, got %d", len(got))
	}
	if got := postprocessTaskItems(orig, TaskRequest{RejectWholeImageBoxes: true}); len(got) != 2 {
		t.Fatalf("opt-in postprocess got %d items want 2", len(got))
	}
	if got := FilterWholeImageBoxes(nil); len(got) != 0 {
		t.Fatalf("nil filter got %+v", got)
	}
}

// TestCountZeroWholeImageSamplePolicy pins the archived real-model count_0
// sample and the default/opt-in whole-image policy decision (ADR 0004).
func TestCountZeroWholeImageSamplePolicy(t *testing.T) {
	// Exact response from tools/vlm_m5/out/m7_capability_envelope.json
	// (case count/count_0, expected 0 boxes).
	const response = `<ref>red circles</ref><box><0><0><1000><1000></box>Total number: 1.<|im_end|>`
	items := ParseTaskItems(response)
	if len(items) != 1 {
		t.Fatalf("count_0 parsed items=%d want 1 (%+v)", len(items), items)
	}
	if items[0].Box != ([4]float64{0, 0, 1, 1}) || !IsWholeImageBox(items[0].Box) {
		t.Fatalf("count_0 box=%v want whole-image [0 0 1 1]", items[0].Box)
	}
	// Default parser behavior stays compatible with official wevisone_vl.
	if got := postprocessTaskItems(items, TaskRequest{}); len(got) != 1 {
		t.Fatalf("default postprocess count=%d want 1", len(got))
	}
	// Opt-in guard removes the degenerate box, yielding the expected 0 items.
	if got := postprocessTaskItems(items, TaskRequest{RejectWholeImageBoxes: true}); len(got) != 0 {
		t.Fatalf("opt-in postprocess count=%d want 0 (%+v)", len(got), got)
	}
	// The trailing non-protocol text is an independent syntax failure.
	if ResponseSyntaxOK(response) {
		t.Fatal("count_0 trailing text must remain a strict syntax failure")
	}
}

func TestSelectMaskInputs(t *testing.T) {
	boxes := [][4]float64{
		{0, 0, 1, 1}, // whole-image box
		{0.1, 0.2, 0.5, 0.6},
		{0.2, 0.3, 0.9, 0.95},
	}
	hiddens := []vlm.ObjectHidden{
		{TokenIndex: 10, Hidden: []float32{1}},
		{TokenIndex: 12, Hidden: []float32{2}},
		{TokenIndex: 15, Hidden: []float32{3}},
	}
	gotBoxes, gotHiddens := selectMaskInputs(boxes, hiddens[:2], false)
	if len(gotBoxes) != 2 || len(gotHiddens) != 2 {
		t.Fatalf("capped selection boxes=%d hiddens=%d want 2/2", len(gotBoxes), len(gotHiddens))
	}
	// Default policy (RejectWholeImageBoxes=false) preserves the official
	// parse semantics: whole-image boxes keep their paired hidden.
	if gotBoxes[0] != boxes[0] || gotHiddens[0].TokenIndex != 10 {
		t.Fatalf("default pairing must keep whole-image box/hidden: boxes=%v hiddens=%+v", gotBoxes, gotHiddens)
	}
	if gotBoxes[1] != boxes[1] || gotHiddens[1].TokenIndex != 12 {
		t.Fatalf("pairing mismatch: boxes=%v hiddens=%+v", gotBoxes, gotHiddens)
	}
	// Whole-image filtering drops the box and its paired hidden together.
	gotBoxes, gotHiddens = selectMaskInputs(boxes, hiddens, true)
	if len(gotBoxes) != 2 || len(gotHiddens) != 2 {
		t.Fatalf("filtered selection boxes=%d hiddens=%d want 2/2", len(gotBoxes), len(gotHiddens))
	}
	if gotBoxes[0] != boxes[1] || gotHiddens[0].TokenIndex != 12 || gotBoxes[1] != boxes[2] || gotHiddens[1].TokenIndex != 15 {
		t.Fatalf("whole-image pairing mismatch: boxes=%v hiddens=%+v", gotBoxes, gotHiddens)
	}
	if b, h := selectMaskInputs(nil, hiddens, false); b != nil || h != nil {
		t.Fatalf("empty selection=%v/%v want nil/nil", b, h)
	}
	if b, h := selectMaskInputs(boxes, nil, false); b != nil || h != nil {
		t.Fatalf("no hidden selection=%v/%v want nil/nil", b, h)
	}
}

func TestSegmentMatteValidation(t *testing.T) {
	var nilEng *Engine
	img := image.NewRGBA(image.Rect(0, 0, 8, 8))
	if _, err := nilEng.Segment(context.Background(), img, TaskRequest{}); err == nil || !strings.Contains(err.Error(), "nil engine") {
		t.Fatalf("nil engine Segment error=%v", err)
	}
	if _, err := nilEng.Matte(context.Background(), img, TaskRequest{}); err == nil || !strings.Contains(err.Error(), "nil engine") {
		t.Fatalf("nil engine Matte error=%v", err)
	}
	e := &Engine{Engine: &vlm.Engine{}}
	var nilCtx context.Context
	if _, err := e.Segment(nilCtx, img, TaskRequest{}); err == nil || !strings.Contains(err.Error(), "nil context") {
		t.Fatalf("nil ctx Segment error=%v", err)
	}
	if _, err := e.Segment(context.Background(), nil, TaskRequest{}); err == nil || !strings.Contains(err.Error(), "nil image") {
		t.Fatalf("nil image Segment error=%v", err)
	}
	if _, err := e.Segment(context.Background(), img, TaskRequest{}); err == nil || !strings.Contains(err.Error(), "not declared verified") {
		t.Fatalf("unverified Segment error=%v", err)
	}
}

func TestRunPromptAndTaskValidation(t *testing.T) {
	var nilEng *Engine
	if _, err := nilEng.RunPrompt(context.Background(), nil, "x", vlm.Request{}); err == nil || !strings.Contains(err.Error(), "nil engine") {
		t.Fatalf("nil engine error=%v", err)
	}
	e := &Engine{Engine: &vlm.Engine{}}
	img := image.NewRGBA(image.Rect(0, 0, 8, 8))
	var nilCtx context.Context
	if _, err := e.RunPrompt(nilCtx, img, "x", vlm.Request{}); err == nil || !strings.Contains(err.Error(), "nil context") {
		t.Fatalf("nil ctx error=%v", err)
	}
	if _, err := e.RunPrompt(context.Background(), nil, "x", vlm.Request{}); err == nil || !strings.Contains(err.Error(), "nil image") {
		t.Fatalf("nil image error=%v", err)
	}
	if _, err := e.RunPrompt(context.Background(), img, "x", vlm.Request{Prompt: "raw"}); err == nil || !strings.Contains(err.Error(), "must be empty") {
		t.Fatalf("raw prompt error=%v", err)
	}
	if _, err := e.RunPrompt(context.Background(), img, "bad <|image_pad|>", vlm.Request{}); err == nil || !strings.Contains(err.Error(), "image_pad") {
		t.Fatalf("raw image token error=%v", err)
	}
	if _, err := e.RunPrompt(context.Background(), img, "hello", vlm.Request{}); err == nil || !strings.Contains(err.Error(), "not initialized") {
		t.Fatalf("uninitialized error=%v", err)
	}
	if _, err := e.Detect(context.Background(), img, TaskRequest{}); err == nil || !strings.Contains(err.Error(), "not declared verified") {
		t.Fatalf("task unsupported error=%v", err)
	}
	if _, err := e.Count(context.Background(), img, TaskRequest{}); err == nil || !strings.Contains(err.Error(), "not declared verified") || !strings.Contains(err.Error(), "count_box") {
		t.Fatalf("count task error=%v", err)
	}
	// RunTask accepts the design-API TaskCount alias and resolves it to the
	// official count_box task before manifest gating.
	if _, err := e.RunTask(context.Background(), img, TaskCount, TaskRequest{}); err == nil || !strings.Contains(err.Error(), "not declared verified") || !strings.Contains(err.Error(), "count_box") || strings.Contains(err.Error(), "unknown task") {
		t.Fatalf("RunTask(TaskCount) alias error=%v", err)
	}
	// BuildPrompt remains the strict official 11-task prompt builder; the
	// alias exists only at the task-layer entry point.
	if _, err := BuildPrompt(string(TaskCount), PromptOptions{Query: "cars"}); err == nil || !strings.Contains(err.Error(), "unknown task") {
		t.Fatalf("BuildPrompt(TaskCount) error=%v", err)
	}
	if _, err := e.OCR(nilCtx, img, TaskRequest{}); err == nil || !strings.Contains(err.Error(), "nil context") {
		t.Fatalf("nil ctx task error=%v", err)
	}
	p, px := ParseDetectionResponse(`{"count":1,"boxes":[[0.1,0.2,0.3,0.4]]}`, 1000, 500)
	if p == nil || len(px) != 1 || px[0][2] != 300 || px[0][3] != 200 {
		t.Fatalf("ParseDetectionResponse parsed=%+v pixels=%v", p, px)
	}
}

func TestParseTaskItemsBoundaryCases(t *testing.T) {
	// Case-insensitive tags and tags beyond <|im_end|> ignored.
	got := ParseTaskItems(`<REF>Cat</REF><BOX><10><20><300><400></BOX><BOX><0><0><1000><1000></BOX><|im_end|><ref>ignored</ref><box><1><2><3><4></box>`)
	if len(got) != 2 {
		t.Fatalf("case-insensitive items=%d want 2 (%+v)", len(got), got)
	}
	if got[0].Label != "Cat" || got[0].Box != [4]float64{0.01, 0.02, 0.3, 0.4} {
		t.Fatalf("item0=%+v", got[0])
	}
	if got[1].Box != [4]float64{0, 0, 1, 1} {
		t.Fatalf("boundary box=%+v want full image", got[1])
	}

	// Unclosed <ref> stops parsing rather than guessing later labels.
	got = ParseTaskItems(`<ref>open<box><0><0><100><100></box>`)
	if len(got) != 0 {
		t.Fatalf("unclosed ref items=%+v want none", got)
	}
	// Unclosed <box>/<point> bodies extend to the end, matching the reference
	// non-greedy end-of-string regex.
	got = ParseTaskItems(`<ref>x</ref><box><100><200><300><400>`)
	if len(got) != 1 || got[0].Box != [4]float64{0.1, 0.2, 0.3, 0.4} {
		t.Fatalf("unclosed box items=%+v", got)
	}
	got = ParseTaskItems(`<point><100><200>`)
	if len(got) != 1 || got[0].Point != [2]float64{0.1, 0.2} {
		t.Fatalf("unclosed point items=%+v", got)
	}

	// Degenerate/out-of-range boxes are rejected; label carries to next item.
	got = ParseTaskItems(`<ref>a</ref><box><100><100><100><200>,<0><0><1001><200>,<0><0><100><100></box>`)
	if len(got) != 1 || got[0].Box != [4]float64{0, 0, 0.1, 0.1} {
		t.Fatalf("filtered boxes=%+v", got)
	}

	// Point protocol: requires two in-range coordinates, accepts zero point,
	// and ignores extra coordinates.
	got = ParseTaskItems(`<point><0><0></point><point><1000><1000></point><point><5></point><point><-1><2></point><point><2><3><999></point>`)
	if len(got) != 3 {
		t.Fatalf("points=%d want 3 (%+v)", len(got), got)
	}
	if got[0].Point != [2]float64{0, 0} || got[1].Point != [2]float64{1, 1} || got[2].Point != [2]float64{0.002, 0.003} {
		t.Fatalf("points=%+v", got)
	}
	pts := ParsePoints(`<ref>p</ref><point><0><0></point><point><500><750></point>`)
	if len(pts) != 2 || pts[0] != [2]float64{0, 0} || pts[1] != [2]float64{0.5, 0.75} {
		t.Fatalf("ParsePoints zero/edge=%+v", pts)
	}

	// Unicode decimal digits are accepted by the coordinate token regex,
	// matching Python str.isdigit/int behavior for Nd digits.
	got = ParseTaskItems(`<box><١٠><٢٠><٣٠><٤٠></box>`)
	if len(got) != 1 || got[0].Box != [4]float64{0.01, 0.02, 0.03, 0.04} {
		t.Fatalf("unicode digit items=%+v", got)
	}

	// Box body with comma-separated <OBJ> segmentation segments.
	got = ParseTaskItems(`<ref>seg</ref><box><0><0><500><500><OBJ>,<600><600><900><900></box>`)
	if len(got) != 1 || got[0].Box != [4]float64{0, 0, 0.5, 0.5} {
		t.Fatalf("seg items=%+v", got)
	}
}

func TestResponseSyntaxOKBoundaries(t *testing.T) {
	valid := []string{
		"",
		"   ",
		`<ref>x</ref><box>none</box><|im_end|>`,
		`<REF>ignored</REF><BOX><0><0><1000><1000></BOX>`,
		`<box><0><0><500><500><OBJ>,<500><500><1000><1000><OBJ></box>`,
		`<box><0><0><100><100>,<200><200><300><300></box><box>none</box>`,
	}
	for _, s := range valid {
		if !ResponseSyntaxOK(s) {
			t.Errorf("ResponseSyntaxOK(%q)=false want true", s)
		}
	}
	invalid := []string{
		`<ref>x</ref><box><0><0><100><100>`,                     // unclosed box
		`<ref>x<box><0><0><100><100></box>`,                     // unclosed ref
		`<box><0><0><100><100></box> trailing`,                  // trailing junk
		`<ref>x</ref>`,                                          // no box chunk
		`<box><100><100><100><200></box>`,                       // degenerate
		`<box><0><0><1001><200></box>`,                          // out of range
		`<box><0><0><100><100><OBJ>,<200><200><300><300></box>`, // mixed OBJ/missing OBJ
		`<box><0><0><100><100>,plain</box>`,                     // malformed group
		`<ref>x</ref><box>none</box> extra`,                     // extra between/after chunks
	}
	for _, s := range invalid {
		if ResponseSyntaxOK(s) {
			t.Errorf("ResponseSyntaxOK(%q)=true want false", s)
		}
	}
}
