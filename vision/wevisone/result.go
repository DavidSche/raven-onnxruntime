package wevisone

import (
	"encoding/json"
	"fmt"

	"github.com/DavidSche/raven-onnxruntime/vision/vlm"
)

// TaskResultSchemaVersion is the stable JSON document version emitted by
// TaskResult.MarshalJSON and TaskResult.Document. The document is deliberately
// decoupled from vlm.GenerationResult internals: pre-norm object hidden states
// and pre-merge vision feature maps are large in-process tensors and are not
// part of the public task result schema.
const TaskResultSchemaVersion = "wevisone-task-result-v1"

// TaskResultDocument is the versioned machine-readable task result schema.
// Items preserve response order; masks are only present for segmentation and
// matting tasks that captured and decoded <OBJ> queries.
type TaskResultDocument struct {
	SchemaVersion string             `json:"schema_version"`
	Task          string             `json:"task"`
	Count         int                `json:"count"`
	Items         []TaskItemDocument `json:"items"`
	Masks         []MaskDocument     `json:"masks,omitempty"`
	Text          string             `json:"text"`
	FinishReason  string             `json:"finish_reason"`
	Usage         UsageDocument      `json:"usage"`
}

// TaskItemDocument is one normalized box or point prediction. Kind is "box"
// or "point"; exactly the matching coordinate field is populated. Coordinates
// are normalized to 0..1 in the original image frame.
type TaskItemDocument struct {
	Kind  string      `json:"kind"`
	Box   *[4]float64 `json:"box,omitempty"`
	Point *[2]float64 `json:"point,omitempty"`
	Label string      `json:"label,omitempty"`
}

// MaskDocument is one alpha-matte probability map at original image size.
// Box is the normalized xyxy box that conditioned the mask decoder.
type MaskDocument struct {
	Box           [4]float64 `json:"box"`
	Width         int        `json:"width"`
	Height        int        `json:"height"`
	Probabilities []float32  `json:"probabilities"`
}

// UsageDocument mirrors vlm.Usage with JSON-friendly millisecond timings.
type UsageDocument struct {
	PromptTokens    int     `json:"prompt_tokens"`
	GeneratedTokens int     `json:"generated_tokens"`
	ImageTokens     int     `json:"image_tokens"`
	PrefillChunks   int     `json:"prefill_chunks"`
	PrefillMS       float64 `json:"prefill_ms"`
	DecodeMS        float64 `json:"decode_ms"`
}

// ItemKind reports whether a parsed TaskItem is a "box" or "point" item.
// Valid boxes always have non-zero extents, so the zero Box preserves points
// at the origin (0,0).
func (it TaskItem) ItemKind() string {
	if it.Box == ([4]float64{}) {
		return "point"
	}
	return "box"
}

// Document converts a TaskResult into the versioned JSON document. It returns
// an error for a nil result or an unknown item kind so callers fail closed when
// constructing a formal result.
func (r *TaskResult) Document() (*TaskResultDocument, error) {
	if r == nil {
		return nil, fmt.Errorf("wevisone: nil task result")
	}
	doc := &TaskResultDocument{
		SchemaVersion: TaskResultSchemaVersion,
		Task:          string(r.Task),
		Count:         r.Count,
		Items:         make([]TaskItemDocument, 0, len(r.Items)),
		Text:          "",
		FinishReason:  "",
		Usage:         UsageDocument{},
	}
	if r.Raw != nil {
		doc.Text = r.Raw.Text
		doc.FinishReason = string(r.Raw.FinishReason)
		doc.Usage = UsageDocument{
			PromptTokens:    r.Raw.Usage.PromptTokens,
			GeneratedTokens: r.Raw.Usage.GeneratedTokens,
			ImageTokens:     r.Raw.Usage.ImageTokens,
			PrefillChunks:   r.Raw.Usage.PrefillChunks,
			PrefillMS:       float64(r.Raw.Usage.PrefillDuration.Nanoseconds()) / 1e6,
			DecodeMS:        float64(r.Raw.Usage.DecodeDuration.Nanoseconds()) / 1e6,
		}
	}
	for i, item := range r.Items {
		itemDoc := TaskItemDocument{Label: item.Label}
		switch item.ItemKind() {
		case "box":
			box := item.Box
			itemDoc.Kind = "box"
			itemDoc.Box = &box
		case "point":
			point := item.Point
			itemDoc.Kind = "point"
			itemDoc.Point = &point
		default:
			return nil, fmt.Errorf("wevisone: task item %d has unknown kind", i)
		}
		doc.Items = append(doc.Items, itemDoc)
	}
	for i := range r.Masks {
		m := r.Masks[i]
		if len(m.Probabilities) != m.Width*m.Height {
			return nil, fmt.Errorf("wevisone: mask %d probability length %d != width*height %d", i, len(m.Probabilities), m.Width*m.Height)
		}
		doc.Masks = append(doc.Masks, MaskDocument{
			Box:           m.Box,
			Width:         m.Width,
			Height:        m.Height,
			Probabilities: m.Probabilities,
		})
	}
	return doc, nil
}

// MarshalJSON encodes TaskResult as the stable wevisone-task-result-v1
// document instead of dumping in-process generation internals.
func (r *TaskResult) MarshalJSON() ([]byte, error) {
	doc, err := r.Document()
	if err != nil {
		return nil, err
	}
	return json.Marshal(doc)
}

// Ensure the public schema stays tied to the generic result types it mirrors.
var _ = vlm.MaskMap{}
