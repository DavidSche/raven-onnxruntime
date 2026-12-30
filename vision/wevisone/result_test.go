package wevisone

import (
	"encoding/json"
	"strings"
	"testing"
	"time"

	"github.com/DavidSche/raven-onnxruntime/vision/vlm"
)

func TestTaskResultJSONDocumentV1(t *testing.T) {
	res := &TaskResult{
		Task:  TaskDetection,
		Count: 3,
		Items: []TaskItem{
			{Box: [4]float64{0.1, 0.2, 0.3, 0.4}, Label: "person"},
			{Point: [2]float64{0, 0}, Label: "person"},
			{Point: [2]float64{0.25, 0.75}, Label: "person"},
		},
		Masks: []MaskMap{{
			Box:           [4]float64{0.1, 0.2, 0.3, 0.4},
			Width:         2,
			Height:        1,
			Probabilities: []float32{0.25, 0.75},
		}},
		Raw: &vlm.GenerationResult{
			Text:         `<ref>person</ref><box><100><200><300><400></box><|im_end|>`,
			FinishReason: vlm.FinishStop,
			Usage: vlm.Usage{
				PromptTokens:    12,
				GeneratedTokens: 7,
				ImageTokens:     42,
				PrefillChunks:   3,
				PrefillDuration: 1500 * time.Microsecond,
				DecodeDuration:  2500 * time.Microsecond,
			},
			ObjectHiddens:    []vlm.ObjectHidden{{TokenIndex: 9, Hidden: []float32{1, 2}}},
			PremergeFeatures: []vlm.VisionFeatureMap{{Channels: 1, Height: 1, Width: 1, Data: []float32{9}}},
		},
	}
	data, err := json.Marshal(res)
	if err != nil {
		t.Fatalf("Marshal: %v", err)
	}
	var decoded TaskResultDocument
	if err := json.Unmarshal(data, &decoded); err != nil {
		t.Fatalf("Unmarshal: %v", err)
	}
	if decoded.SchemaVersion != TaskResultSchemaVersion || decoded.Task != "detection" || decoded.Count != 3 {
		t.Fatalf("document header=%+v", decoded)
	}
	if decoded.Text != res.Raw.Text || decoded.FinishReason != "stop" {
		t.Fatalf("document raw projection=%+v", decoded)
	}
	if decoded.Usage.PromptTokens != 12 || decoded.Usage.GeneratedTokens != 7 || decoded.Usage.ImageTokens != 42 || decoded.Usage.PrefillChunks != 3 {
		t.Fatalf("usage=%+v", decoded.Usage)
	}
	if decoded.Usage.PrefillMS != 1.5 || decoded.Usage.DecodeMS != 2.5 {
		t.Fatalf("usage timings=%+v", decoded.Usage)
	}
	if len(decoded.Items) != 3 {
		t.Fatalf("items=%d want 3", len(decoded.Items))
	}
	if decoded.Items[0].Kind != "box" || decoded.Items[0].Box == nil || *decoded.Items[0].Box != res.Items[0].Box || decoded.Items[0].Point != nil {
		t.Fatalf("box item=%+v", decoded.Items[0])
	}
	if decoded.Items[1].Kind != "point" || decoded.Items[1].Point == nil || *decoded.Items[1].Point != [2]float64{0, 0} || decoded.Items[1].Box != nil {
		t.Fatalf("origin point item=%+v", decoded.Items[1])
	}
	if len(decoded.Masks) != 1 || decoded.Masks[0].Width != 2 || len(decoded.Masks[0].Probabilities) != 2 {
		t.Fatalf("masks=%+v", decoded.Masks)
	}
	// In-process only tensor fields must never leak into the formal JSON.
	for _, forbidden := range []string{"ObjectHiddens", "PremergeFeatures", "TokenIDs", "hidden"} {
		if strings.Contains(string(data), forbidden) {
			t.Fatalf("formal JSON leaked internal field %q: %s", forbidden, data)
		}
	}
}

func TestTaskResultDocumentFailClosed(t *testing.T) {
	var nilRes *TaskResult
	if _, err := nilRes.Document(); err == nil || !strings.Contains(err.Error(), "nil task result") {
		t.Fatalf("nil Document error=%v", err)
	}
	if data, err := json.Marshal(nilRes); err != nil || string(data) != "null" {
		t.Fatalf("json.Marshal(nil *TaskResult)=%q,%v want null,nil", data, err)
	}
	badMask := &TaskResult{Masks: []MaskMap{{Width: 2, Height: 2, Probabilities: []float32{1}}}}
	if _, err := badMask.Document(); err == nil || !strings.Contains(err.Error(), "probability length") {
		t.Fatalf("bad mask error=%v", err)
	}
	empty := &TaskResult{}
	doc, err := empty.Document()
	if err != nil {
		t.Fatalf("empty Document: %v", err)
	}
	if doc.SchemaVersion != TaskResultSchemaVersion || doc.Items == nil || len(doc.Items) != 0 || doc.Masks != nil {
		t.Fatalf("empty doc=%+v", doc)
	}
	data, err := json.Marshal(empty)
	if err != nil {
		t.Fatalf("empty Marshal: %v", err)
	}
	if !strings.Contains(string(data), `"items":[]`) || strings.Contains(string(data), `"masks"`) {
		t.Fatalf("empty json=%s", data)
	}
	if got := (TaskItem{Point: [2]float64{0.5, 0.5}}).ItemKind(); got != "point" {
		t.Fatalf("ItemKind point=%q", got)
	}
	if got := (TaskItem{Box: [4]float64{0.1, 0.2, 0.3, 0.4}}).ItemKind(); got != "box" {
		t.Fatalf("ItemKind box=%q", got)
	}
}
