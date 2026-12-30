package wevisone

import (
	"context"
	"fmt"
	"image"

	"github.com/DavidSche/raven-onnxruntime/vision/vlm"
)

// Config aliases the generic VLM engine configuration; the WeVisOne engine
// adds no provider or decoding knobs beyond the manifest-driven contract.
type Config = vlm.Config

// DefaultConfig returns the generic VLM defaults (ORT library discovery,
// auto EP policy, one intra-op thread).
func DefaultConfig() Config { return vlm.DefaultConfig() }

// TaskRequest mirrors the design task request. Query is the task-specific
// description/text; QueryLines optionally supplies a pre-split category list.
// ReferenceBoxes/ImageWidth/ImageHeight are only used by visual_prompt.
type TaskRequest struct {
	Query          string
	QueryLines     []string
	ReferenceBoxes [][4]float64
	ImageWidth     int
	ImageHeight    int
	Generation     vlm.Request
	// RejectWholeImageBoxes enables the opt-in empty-target guard that removes
	// normalized boxes covering nearly the whole image (see IsWholeImageBox).
	// The default false preserves official parse semantics.
	RejectWholeImageBoxes bool
}

// TaskItem is one normalized prediction. Box is xyxy in 0..1 for box tasks;
// Point is xy in 0..1 for point tasks; Label is reserved for protocols that
// carry text.
type TaskItem struct {
	Box   [4]float64
	Point [2]float64
	Label string
}

// MaskMap aliases the generic mask decoder output map. Probabilities is a
// row-major [Height,Width] alpha-matte probability map in [0,1] resized to the
// original image size; Box is the normalized xyxy box that conditioned it.
type MaskMap = vlm.MaskMap

// TaskResult wraps the raw generation result with task-level items and count.
// Masks is non-nil only for segmentation/matting tasks when the manifest
// declares capabilities.mask_decoder=true and the response emitted <OBJ>
// segments with captured pre-norm hidden states.
//
// Task records the canonical prompt task that produced this result
// (for example "count_box" for Count). TaskResult implements json.Marshaler
// with the versioned wevisone-task-result-v1 document defined in result.go;
// Raw remains the in-process handle for hidden states and feature maps.
type TaskResult struct {
	Task  WeVisOneTask
	Raw   *vlm.GenerationResult
	Items []TaskItem
	Count int
	Masks []MaskMap
}

// WeVisOne is the task-layer interface. It embeds the generic Generator and
// adds the core object-level method set plus the Phase 2 segmentation/matting
// helpers (which return Tasks plus alpha-matte Masks when the manifest
// declares a verified mask decoder).
type WeVisOne interface {
	vlm.Generator
	Detect(ctx context.Context, img image.Image, req TaskRequest) (*TaskResult, error)
	Refer(ctx context.Context, img image.Image, req TaskRequest) (*TaskResult, error)
	Point(ctx context.Context, img image.Image, req TaskRequest) (*TaskResult, error)
	Count(ctx context.Context, img image.Image, req TaskRequest) (*TaskResult, error)
	OCR(ctx context.Context, img image.Image, req TaskRequest) (*TaskResult, error)
	Segment(ctx context.Context, img image.Image, req TaskRequest) (*TaskResult, error)
	Matte(ctx context.Context, img image.Image, req TaskRequest) (*TaskResult, error)
}

// Engine is the WeVisOne task wrapper around *vlm.Engine. Generate is promoted
// directly from the embedded generic engine.
type Engine struct {
	*vlm.Engine
}

var _ WeVisOne = (*Engine)(nil)

// NewWeVisOneEngine creates the generic Engine (manifest validation, strict EP
// sessions, tokenizer) and wraps it in the task layer.
func NewWeVisOneEngine(cfg Config) (*Engine, error) {
	base, err := vlm.New(cfg)
	if err != nil {
		return nil, err
	}
	return &Engine{Engine: base}, nil
}

// Destroy releases the embedded VLM engine. It is idempotent and safe on a
// nil receiver or a nil embedded engine, and completes the vlm.Generator
// contract without relying on method promotion through a nil pointer.
func (e *Engine) Destroy() error {
	if e == nil || e.Engine == nil {
		return nil
	}
	return e.Engine.Destroy()
}

func (e *Engine) Detect(ctx context.Context, img image.Image, req TaskRequest) (*TaskResult, error) {
	return e.RunTask(ctx, img, TaskDetection, req)
}

func (e *Engine) Refer(ctx context.Context, img image.Image, req TaskRequest) (*TaskResult, error) {
	return e.RunTask(ctx, img, TaskReferring, req)
}

func (e *Engine) Point(ctx context.Context, img image.Image, req TaskRequest) (*TaskResult, error) {
	return e.RunTask(ctx, img, TaskPoint, req)
}

// Count uses the official count_box prompt protocol. RunTask accepts
// TaskCount as a task-layer alias for TaskCountBox while BuildPrompt keeps the
// official 11-task prompt set.
func (e *Engine) Count(ctx context.Context, img image.Image, req TaskRequest) (*TaskResult, error) {
	return e.RunTask(ctx, img, TaskCount, req)
}

func (e *Engine) OCR(ctx context.Context, img image.Image, req TaskRequest) (*TaskResult, error) {
	return e.RunTask(ctx, img, TaskOCR, req)
}

// Segment runs the segmentation task and decodes one alpha-matte probability
// map per <OBJ> segment when the manifest declares a verified mask decoder.
func (e *Engine) Segment(ctx context.Context, img image.Image, req TaskRequest) (*TaskResult, error) {
	return e.RunTask(ctx, img, TaskSegmentation, req)
}

// Matte runs the matting task and decodes one alpha-matte probability map per
// <OBJ> segment when the manifest declares a verified mask decoder.
func (e *Engine) Matte(ctx context.Context, img image.Image, req TaskRequest) (*TaskResult, error) {
	return e.RunTask(ctx, img, TaskMatting, req)
}

// RunTask runs any official WeVisOne prompt task. The task must be listed in
// the artifact manifest's verified capabilities.tasks; otherwise an explicit
// unsupported error is returned before any model work.
func (e *Engine) RunTask(ctx context.Context, img image.Image, task WeVisOneTask, req TaskRequest) (*TaskResult, error) {
	if e == nil || e.Engine == nil {
		return nil, fmt.Errorf("wevisone: nil engine")
	}
	if img == nil {
		return nil, fmt.Errorf("wevisone: nil image for task %q", task)
	}
	if ctx == nil {
		return nil, fmt.Errorf("wevisone: nil context")
	}
	taskName := string(task)
	if task == TaskCount {
		// TaskCount is the design-API alias for the official count_box
		// protocol; resolve it before the official task-name check.
		taskName = string(TaskCountBox)
	}
	canonical, ok := canonicalTask(taskName)
	if !ok {
		return nil, fmt.Errorf("wevisone: unknown task %q", taskName)
	}
	if !e.SupportsTask(taskName) {
		return nil, fmt.Errorf("wevisone: task %q is not declared verified in manifest capabilities.tasks (verified: %v)", taskName, e.VerifiedTasks())
	}
	decodeMasks := canonical == TaskSegmentation || canonical == TaskMatting
	if decodeMasks && !e.MaskDecoderAvailable() {
		return nil, fmt.Errorf("wevisone: task %q requires manifest capabilities.mask_decoder=true", taskName)
	}
	opts := PromptOptions{
		Query:          req.Query,
		QueryLines:     req.QueryLines,
		ReferenceBoxes: req.ReferenceBoxes,
		ImageWidth:     req.ImageWidth,
		ImageHeight:    req.ImageHeight,
	}
	if task == TaskVisualPrompt && (opts.ImageWidth <= 0 || opts.ImageHeight <= 0) {
		b := img.Bounds()
		opts.ImageWidth = b.Dx()
		opts.ImageHeight = b.Dy()
	}
	userPrompt, err := BuildPrompt(taskName, opts)
	if err != nil {
		return nil, err
	}
	chatText, err := BuildGenerationChatText(userPrompt, true)
	if err != nil {
		return nil, err
	}
	if req.Generation.Prompt != "" {
		return nil, fmt.Errorf("wevisone: TaskRequest.Generation.Prompt must be empty; task methods assemble the chat prompt internally")
	}
	genReq := req.Generation
	genReq.Prompt = chatText
	if decodeMasks {
		// Segmentation/matting need the <OBJ> pre-norm hiddens and the vision
		// pre-merge feature maps for the mask decoder.
		genReq.CollectObjectHidden = true
		genReq.CollectMaskFeatures = true
	}
	raw, err := e.Generate(ctx, img, genReq)
	if err != nil {
		return nil, err
	}
	items := postprocessTaskItems(ParseTaskItems(raw.Text), req)
	result := &TaskResult{
		Task:  WeVisOneTask(canonical),
		Raw:   raw,
		Items: items,
		Count: len(items),
	}
	if decodeMasks {
		boxes, hiddens := selectMaskInputs(ParseSegBoxes(raw.Text), raw.ObjectHiddens, req.RejectWholeImageBoxes)
		if len(boxes) > 0 {
			masks, derr := e.DecodeMasks(ctx, vlm.MaskDecodeInput{
				Image:            img,
				Boxes:            boxes,
				ObjectHiddens:    hiddens,
				PremergeFeatures: raw.PremergeFeatures,
			})
			if derr != nil {
				return nil, fmt.Errorf("wevisone: decode masks: %w", derr)
			}
			result.Masks = masks
		}
	}
	return result, nil
}

// selectMaskInputs pairs parsed <OBJ> boxes with the captured pre-norm hiddens
// in response order, capped at the smaller count (a truncated generation can
// end on <OBJ> before its hidden state is observed). When rejectWhole is set,
// whole-image boxes and their paired hiddens are dropped together so indices
// stay aligned.
func selectMaskInputs(segBoxes [][4]float64, hiddens []vlm.ObjectHidden, rejectWhole bool) ([][4]float64, []vlm.ObjectHidden) {
	n := len(segBoxes)
	if len(hiddens) < n {
		n = len(hiddens)
	}
	if n <= 0 {
		return nil, nil
	}
	boxes := make([][4]float64, 0, n)
	out := make([]vlm.ObjectHidden, 0, n)
	for i := 0; i < n; i++ {
		if rejectWhole && IsWholeImageBox(segBoxes[i]) {
			continue
		}
		boxes = append(boxes, segBoxes[i])
		out = append(out, hiddens[i])
	}
	return boxes, out
}

func canonicalTask(task string) (WeVisOneTask, bool) {
	switch WeVisOneTask(task) {
	case TaskDetection, TaskReferring, TaskPoint, TaskCountBox, TaskCountPoint,
		TaskSegmentation, TaskMatting, TaskOCR, TaskOCRGrounding, TaskVisualPrompt,
		TaskFreeform:
		return WeVisOneTask(task), true
	default:
		return "", false
	}
}
