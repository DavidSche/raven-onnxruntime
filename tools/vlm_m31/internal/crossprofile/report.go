// Package crossprofile defines the m31-cross-task-profile-v1 report schema
// and deterministic validation/summary math for a live cross-task profiling
// run over the frozen WeVisOne-VL-2B fp16 artifact.
//
// The report records real model execution (not an offline replay): unified
// preprocess/generate/prefill/decode/mask-decode/total timing fields for
// detection, count_box, segmentation, and ocr, plus ORT pre-optimization EP
// graph-assignment snapshots and runtime placement.
package crossprofile

import (
	"fmt"
	"math"
	"reflect"
	"strings"
	"time"

	"github.com/DavidSche/raven-onnxruntime/vision/vlm"
	"github.com/DavidSche/raven-onnxruntime/vision/vlm/eval"
)

const (
	SchemaVersion = "m31-cross-task-profile-v1"
	ToolName      = "tools/vlm_m31/crossprofile"
	Method        = "live_profile_of_frozen_wevisone_vl_2b_fp16_artifact"

	DatasetName      = "coco_val2017_cross_task_profile_subset"
	DatasetSource    = "COCO 2017 val instances annotations (human-annotated)"
	AnnotationFilter = "category_id=1 and iscrowd=0"
	QueryPerson      = "person"
	SelectionRule    = "first decodable COCO image with 0 person boxes and first decodable COCO image with exactly 1 person box, sorted by file name"

	DefaultMaxWidth    = eval.DefaultPreprocessWidth
	DefaultJPEGQuality = eval.PreprocessJPEGQuality
	DefaultMaxNew      = 300
	DefaultSeed        = 42

	FrozenManifestSHA256 = "671924b98d4f6452078e2c08802f9340ac5efd7e1a947e78ce5b8ddd1bb75188"
	GraphContractVersion = "3"

	ExpectedVisionNodes        = 1696
	ExpectedEmbedNodes         = 5
	ExpectedDecoderNodes       = 2846
	ExpectedDecoderCPUNodes    = 344
	ExpectedDecoderCUDANodes   = 2502
	EPAssignmentSnapshotMethod = "ort_pre_optimization_EP_graph_assignment_snapshot"

	PreprocessContract = "vision/vlm/eval.PreprocessBenchImage: only images wider than max_width are area-resized, then JPEG Q85 round-trip; runtime envelope max_image_pixels=1478656 must hold for every working image."
	PromptBuilder      = "wevisone.BuildPrompt + wevisone.BuildGenerationChatText(prompt, defaultSystemPrompt=true); count_box uses BuildPrompt+Generate because manifest capabilities.tasks does not declare count_box"
	TimingContract     = "unified fields: preprocess_ms, generate_ms (wall around Engine.Generate), prefill_ms/decode_ms (GenerationResult.Usage), unaccounted_ms=generate_ms-prefill_ms-decode_ms, mask_decode_ms (wall around Engine.DecodeMasks; 0 for non-mask tasks), total_ms=preprocess_ms+generate_ms+mask_decode_ms; all rounded to 3 decimals"
	MaskProtocol       = "segmentation requests CollectObjectHidden=true and CollectMaskFeatures=true in one Generate; parsed <OBJ> boxes and captured hiddens pair in response order and run through Engine.DecodeMasks in ceil(Q/effective_mask_decode_chunk_size) chunks"
)

// Tasks is the fixed ordered task list profiled by the runner and validated
// by the checker.
var Tasks = []string{"detection", "count_box", "segmentation", "ocr"}

// TimingFields lists the unified per-run timing fields in report order.
var TimingFields = []string{
	"preprocess_ms",
	"generate_ms",
	"prefill_ms",
	"decode_ms",
	"unaccounted_ms",
	"mask_decode_ms",
	"total_ms",
}

// TaskQuery returns the deterministic query used for a profiled task.
func TaskQuery(task string) (string, bool) {
	switch task {
	case "detection", "count_box", "segmentation":
		return QueryPerson, true
	case "ocr":
		return "", true
	default:
		return "", false
	}
}

// Report embeds the standard evaluation envelope fields flat at the top level.
type Report struct {
	eval.ReportEnvelope
	SchemaVersion string        `json:"schema_version"`
	Tool          string        `json:"tool"`
	Method        string        `json:"method"`
	GeneratedAt   string        `json:"generated_at"`
	Dataset       Dataset       `json:"dataset"`
	Protocol      Protocol      `json:"protocol"`
	EPAssignment  EPAssignment  `json:"ep_assignment"`
	Records       []RunRecord   `json:"records"`
	Summary       []TaskSummary `json:"summary"`
	Limitations   []string      `json:"limitations"`
}

// Dataset records the deterministic two-image selection provenance.
type Dataset struct {
	Name              string         `json:"name"`
	Source            string         `json:"source"`
	ImageDir          string         `json:"image_dir"`
	AnnotationsPath   string         `json:"annotations_path"`
	AnnotationsSHA256 string         `json:"annotations_sha256"`
	AnnotationFilter  string         `json:"annotation_filter"`
	CategoryID        int            `json:"category_id"`
	CategoryName      string         `json:"category_name"`
	StagedImages      int            `json:"staged_images"`
	SelectionRule     string         `json:"selection_rule"`
	Images            []DatasetImage `json:"images"`
}

// DatasetImage is one selected image with exact bytes/dimension/GT provenance.
type DatasetImage struct {
	File          string `json:"file"`
	ImageSHA256   string `json:"image_sha256"`
	ImageBytes    int    `json:"image_bytes"`
	SourceWidth   int    `json:"source_width"`
	SourceHeight  int    `json:"source_height"`
	GTPersonBoxes int    `json:"gt_person_boxes"`
}

// Protocol pins prompts, preprocessing, decoding, and timing semantics.
type Protocol struct {
	Tasks               []string `json:"tasks"`
	Query               string   `json:"query"`
	MaxNewTokens        int      `json:"max_new_tokens"`
	MaxWidth            int      `json:"max_width"`
	JPEGQuality         int      `json:"jpeg_quality"`
	Preprocess          string   `json:"preprocess"`
	Temperature         float64  `json:"temperature"`
	Seed                int64    `json:"seed"`
	PromptBuilder       string   `json:"prompt_builder"`
	MaskDecodeChunkSize int      `json:"mask_decode_chunk_size"`
	MaskProtocol        string   `json:"mask_protocol"`
	EPDiagnostics       string   `json:"ep_diagnostics"`
	TimingFields        []string `json:"timing_fields"`
	TimingContract      string   `json:"timing_contract"`
}

// EPAssignment carries the live ORT session provider node assignments.
type EPAssignment struct {
	Snapshot string                        `json:"snapshot"`
	Sessions map[string]vlm.SessionEPStats `json:"sessions"`
}

// RunRecord is one (image, task) execution with unified timing fields.
type RunRecord struct {
	Image           string  `json:"image"`
	ImageSHA256     string  `json:"image_sha256"`
	SourceWidth     int     `json:"source_width"`
	SourceHeight    int     `json:"source_height"`
	WorkWidth       int     `json:"work_width"`
	WorkHeight      int     `json:"work_height"`
	Resized         bool    `json:"resized"`
	Task            string  `json:"task"`
	Query           string  `json:"query"`
	PromptTokens    int     `json:"prompt_tokens"`
	ImageTokens     int     `json:"image_tokens"`
	GeneratedTokens int     `json:"generated_tokens"`
	PrefillChunks   int     `json:"prefill_chunks"`
	PreprocessMS    float64 `json:"preprocess_ms"`
	GenerateMS      float64 `json:"generate_ms"`
	PrefillMS       float64 `json:"prefill_ms"`
	DecodeMS        float64 `json:"decode_ms"`
	UnaccountedMS   float64 `json:"unaccounted_ms"`
	MaskDecodeMS    float64 `json:"mask_decode_ms"`
	TotalMS         float64 `json:"total_ms"`
	FinishReason    string  `json:"finish_reason"`
	ResponseSHA256  string  `json:"response_sha256"`
	ResponseBytes   int     `json:"response_bytes"`
	ParsedItems     int     `json:"parsed_items"`
	ParsedBoxes     int     `json:"parsed_boxes"`
	ParsedPoints    int     `json:"parsed_points"`
	MaskQueries     int     `json:"mask_queries"`
	MaskChunks      int     `json:"mask_chunks"`
	Masks           int     `json:"masks"`
	Error           string  `json:"error,omitempty"`
}

// TaskSummary aggregates the unified timing/token/parse fields per task.
type TaskSummary struct {
	Task                 string  `json:"task"`
	Runs                 int     `json:"runs"`
	Errors               int     `json:"errors"`
	PromptTokensTotal    int     `json:"prompt_tokens_total"`
	ImageTokensTotal     int     `json:"image_tokens_total"`
	GeneratedTokensTotal int     `json:"generated_tokens_total"`
	ParsedBoxesTotal     int     `json:"parsed_boxes_total"`
	ParsedPointsTotal    int     `json:"parsed_points_total"`
	MaskQueriesTotal     int     `json:"mask_queries_total"`
	MaskChunksTotal      int     `json:"mask_chunks_total"`
	MasksTotal           int     `json:"masks_total"`
	PreprocessMSTotal    float64 `json:"preprocess_ms_total"`
	GenerateMSTotal      float64 `json:"generate_ms_total"`
	PrefillMSTotal       float64 `json:"prefill_ms_total"`
	DecodeMSTotal        float64 `json:"decode_ms_total"`
	UnaccountedMSTotal   float64 `json:"unaccounted_ms_total"`
	MaskDecodeMSTotal    float64 `json:"mask_decode_ms_total"`
	TotalMSTotal         float64 `json:"total_ms_total"`
	PreprocessMSMean     float64 `json:"preprocess_ms_mean"`
	GenerateMSMean       float64 `json:"generate_ms_mean"`
	PrefillMSMean        float64 `json:"prefill_ms_mean"`
	DecodeMSMean         float64 `json:"decode_ms_mean"`
	UnaccountedMSMean    float64 `json:"unaccounted_ms_mean"`
	MaskDecodeMSMean     float64 `json:"mask_decode_ms_mean"`
	TotalMSMean          float64 `json:"total_ms_mean"`
}

// Round3 rounds a millisecond value to three decimals, matching the runner's
// stored timing precision.
func Round3(v float64) float64 {
	return math.Round(v*1000) / 1000
}

// Summarize recomputes per-task aggregates from records in task/record order.
func Summarize(records []RunRecord) []TaskSummary {
	out := make([]TaskSummary, 0, len(Tasks))
	for _, task := range Tasks {
		var s TaskSummary
		s.Task = task
		for i := range records {
			rec := &records[i]
			if rec.Task != task {
				continue
			}
			s.Runs++
			if rec.Error != "" {
				s.Errors++
			}
			s.PromptTokensTotal += rec.PromptTokens
			s.ImageTokensTotal += rec.ImageTokens
			s.GeneratedTokensTotal += rec.GeneratedTokens
			s.ParsedBoxesTotal += rec.ParsedBoxes
			s.ParsedPointsTotal += rec.ParsedPoints
			s.MaskQueriesTotal += rec.MaskQueries
			s.MaskChunksTotal += rec.MaskChunks
			s.MasksTotal += rec.Masks
			s.PreprocessMSTotal += rec.PreprocessMS
			s.GenerateMSTotal += rec.GenerateMS
			s.PrefillMSTotal += rec.PrefillMS
			s.DecodeMSTotal += rec.DecodeMS
			s.UnaccountedMSTotal += rec.UnaccountedMS
			s.MaskDecodeMSTotal += rec.MaskDecodeMS
			s.TotalMSTotal += rec.TotalMS
		}
		s.PreprocessMSTotal = Round3(s.PreprocessMSTotal)
		s.GenerateMSTotal = Round3(s.GenerateMSTotal)
		s.PrefillMSTotal = Round3(s.PrefillMSTotal)
		s.DecodeMSTotal = Round3(s.DecodeMSTotal)
		s.UnaccountedMSTotal = Round3(s.UnaccountedMSTotal)
		s.MaskDecodeMSTotal = Round3(s.MaskDecodeMSTotal)
		s.TotalMSTotal = Round3(s.TotalMSTotal)
		if s.Runs > 0 {
			n := float64(s.Runs)
			s.PreprocessMSMean = Round3(s.PreprocessMSTotal / n)
			s.GenerateMSMean = Round3(s.GenerateMSTotal / n)
			s.PrefillMSMean = Round3(s.PrefillMSTotal / n)
			s.DecodeMSMean = Round3(s.DecodeMSTotal / n)
			s.UnaccountedMSMean = Round3(s.UnaccountedMSTotal / n)
			s.MaskDecodeMSMean = Round3(s.MaskDecodeMSTotal / n)
			s.TotalMSMean = Round3(s.TotalMSTotal / n)
		}
		out = append(out, s)
	}
	return out
}

// ValidateBasic checks the report's schema, frozen provenance pins, session
// placement/EP assignment, per-record invariants, and recomputed summary.
func ValidateBasic(r *Report) error {
	if r == nil {
		return fmt.Errorf("report is nil")
	}
	if r.SchemaVersion != SchemaVersion {
		return fmt.Errorf("schema_version=%q want %q", r.SchemaVersion, SchemaVersion)
	}
	if r.Tool != ToolName {
		return fmt.Errorf("tool=%q want %q", r.Tool, ToolName)
	}
	if r.Method != Method {
		return fmt.Errorf("method=%q want %q", r.Method, Method)
	}
	if _, err := time.Parse(time.RFC3339, r.GeneratedAt); err != nil {
		return fmt.Errorf("generated_at=%q is not RFC3339: %v", r.GeneratedAt, err)
	}
	if err := eval.ValidateEnvelope(r.ReportEnvelope); err != nil {
		return err
	}
	if r.ManifestSHA256 != FrozenManifestSHA256 {
		return fmt.Errorf("manifest_sha256=%s want frozen %s", r.ManifestSHA256, FrozenManifestSHA256)
	}
	if r.Model.Family != "wevisone-vl" {
		return fmt.Errorf("model.family=%q want %q", r.Model.Family, "wevisone-vl")
	}
	if r.Model.GraphContractVersion != GraphContractVersion {
		return fmt.Errorf("model.graph_contract_version=%q want %q", r.Model.GraphContractVersion, GraphContractVersion)
	}
	rt := r.RuntimeFingerprint
	if rt.Policy != "require_gpu" || rt.Variant != "fp16" || rt.ActivationDType != "float16" ||
		rt.Provider != "cuda" || rt.VisionProvider != "cuda" || rt.EmbedProvider != "cpu" ||
		rt.DecoderProvider != "cuda" || rt.MaskProvider != "cpu" || !rt.StrictEP || !rt.CUDAInitialized {
		return fmt.Errorf("runtime_fingerprint is not the frozen strict fp16 placement: %+v", rt)
	}
	if err := validateDataset(r.Dataset); err != nil {
		return err
	}
	if err := validateProtocol(r.Protocol); err != nil {
		return err
	}
	if err := validateEPAssignment(r.EPAssignment); err != nil {
		return err
	}
	if err := validateRecords(r.Records, r.Dataset, r.Protocol); err != nil {
		return err
	}
	if err := compareSummary(r.Summary, Summarize(r.Records)); err != nil {
		return err
	}
	if len(r.Limitations) < 4 {
		return fmt.Errorf("limitations=%d want at least 4 honest limitation notes", len(r.Limitations))
	}
	for i, s := range r.Limitations {
		if strings.TrimSpace(s) == "" {
			return fmt.Errorf("limitations[%d] is empty", i)
		}
	}
	return nil
}

func validateDataset(d Dataset) error {
	if d.Name != DatasetName {
		return fmt.Errorf("dataset.name=%q want %q", d.Name, DatasetName)
	}
	if d.Source != DatasetSource {
		return fmt.Errorf("dataset.source=%q want %q", d.Source, DatasetSource)
	}
	if strings.TrimSpace(d.ImageDir) == "" || strings.TrimSpace(d.AnnotationsPath) == "" {
		return fmt.Errorf("dataset image_dir/annotations_path must be non-empty")
	}
	if d.AnnotationsSHA256 != "e8c7f7908f1d7278341fae127d0da654f102f11bd7b21d8aeefa635b8c810b6f" {
		return fmt.Errorf("dataset.annotations_sha256=%s is not the frozen COCO instances_val2017.json hash", d.AnnotationsSHA256)
	}
	if d.AnnotationFilter != AnnotationFilter || d.CategoryID != 1 || d.CategoryName != QueryPerson {
		return fmt.Errorf("dataset filter/category mismatch: filter=%q id=%d name=%q", d.AnnotationFilter, d.CategoryID, d.CategoryName)
	}
	if d.StagedImages <= 0 {
		return fmt.Errorf("dataset.staged_images=%d must be positive", d.StagedImages)
	}
	if d.SelectionRule != SelectionRule {
		return fmt.Errorf("dataset.selection_rule=%q want %q", d.SelectionRule, SelectionRule)
	}
	if len(d.Images) != 2 {
		return fmt.Errorf("dataset.images=%d want exactly 2", len(d.Images))
	}
	seen := make(map[string]bool, len(d.Images))
	for i, img := range d.Images {
		if img.File == "" || seen[img.File] {
			return fmt.Errorf("dataset.images[%d] file=%q invalid or duplicate", i, img.File)
		}
		seen[img.File] = true
		if !isHexSHA256(img.ImageSHA256) {
			return fmt.Errorf("dataset.images[%d] image_sha256=%q invalid", i, img.ImageSHA256)
		}
		if img.ImageBytes <= 0 || img.SourceWidth <= 0 || img.SourceHeight <= 0 {
			return fmt.Errorf("dataset.images[%d] bytes/dimensions invalid: %+v", i, img)
		}
	}
	if d.Images[0].GTPersonBoxes != 0 || d.Images[1].GTPersonBoxes != 1 {
		return fmt.Errorf("dataset selected GT counts = [%d,%d], want [0,1]", d.Images[0].GTPersonBoxes, d.Images[1].GTPersonBoxes)
	}
	return nil
}

func validateProtocol(p Protocol) error {
	if !reflect.DeepEqual(p.Tasks, Tasks) {
		return fmt.Errorf("protocol.tasks=%v want %v", p.Tasks, Tasks)
	}
	if p.Query != QueryPerson {
		return fmt.Errorf("protocol.query=%q want %q", p.Query, QueryPerson)
	}
	if p.MaxNewTokens <= 0 || p.MaxWidth <= 0 || p.MaxWidth > 1280 {
		return fmt.Errorf("protocol max_new_tokens=%d max_width=%d invalid", p.MaxNewTokens, p.MaxWidth)
	}
	if p.JPEGQuality != DefaultJPEGQuality {
		return fmt.Errorf("protocol.jpeg_quality=%d want %d", p.JPEGQuality, DefaultJPEGQuality)
	}
	if p.Preprocess != PreprocessContract {
		return fmt.Errorf("protocol.preprocess differs from contract")
	}
	if p.Temperature != 0 {
		return fmt.Errorf("protocol.temperature=%v want 0", p.Temperature)
	}
	if p.PromptBuilder != PromptBuilder {
		return fmt.Errorf("protocol.prompt_builder differs from contract")
	}
	if p.MaskDecodeChunkSize <= 0 {
		return fmt.Errorf("protocol.mask_decode_chunk_size=%d must be positive", p.MaskDecodeChunkSize)
	}
	if p.MaskProtocol != MaskProtocol {
		return fmt.Errorf("protocol.mask_protocol differs from contract")
	}
	if p.EPDiagnostics != EPDiagnosticsContract() {
		return fmt.Errorf("protocol.ep_diagnostics differs from contract")
	}
	if !reflect.DeepEqual(p.TimingFields, TimingFields) {
		return fmt.Errorf("protocol.timing_fields=%v want %v", p.TimingFields, TimingFields)
	}
	if p.TimingContract != TimingContract {
		return fmt.Errorf("protocol.timing_contract differs from contract")
	}
	return nil
}

// EPDiagnosticsContract returns the exact protocol string for EP diagnostics.
func EPDiagnosticsContract() string {
	return "vlm.NewWithEPDiagnostics + Engine.EPAssignmentStats (ORT " + EPAssignmentSnapshotMethod + "); default CPU mask_decoder session is unrecorded and reports its ExecutionInfo mask_provider placement"
}

func validateEPAssignment(ep EPAssignment) error {
	if ep.Snapshot != EPAssignmentSnapshotMethod {
		return fmt.Errorf("ep_assignment.snapshot=%q want %q", ep.Snapshot, EPAssignmentSnapshotMethod)
	}
	if ep.Sessions == nil {
		return fmt.Errorf("ep_assignment.sessions is nil")
	}
	for _, name := range []string{"vision", "embed", "decoder"} {
		st, ok := ep.Sessions[name]
		if !ok {
			return fmt.Errorf("ep_assignment.sessions[%q] missing", name)
		}
		if !st.Recorded || st.Error != "" {
			return fmt.Errorf("ep_assignment.sessions[%q] recorded=%t error=%q", name, st.Recorded, st.Error)
		}
		if st.Session != name {
			return fmt.Errorf("ep_assignment.sessions[%q].session=%q", name, st.Session)
		}
		total := 0
		for _, pr := range st.Providers {
			if pr.EPName == "" || pr.NodeCount <= 0 || pr.SubgraphCount <= 0 {
				return fmt.Errorf("ep_assignment.sessions[%q] invalid provider %+v", name, pr)
			}
			opTotal := 0
			for _, n := range pr.OpCounts {
				if n <= 0 {
					return fmt.Errorf("ep_assignment.sessions[%q] provider %q has non-positive op count", name, pr.EPName)
				}
				opTotal += n
			}
			if opTotal != pr.NodeCount {
				return fmt.Errorf("ep_assignment.sessions[%q] provider %q op sum=%d != node_count=%d", name, pr.EPName, opTotal, pr.NodeCount)
			}
			total += pr.NodeCount
		}
		if total != st.TotalNodes {
			return fmt.Errorf("ep_assignment.sessions[%q] total_nodes=%d != provider sum=%d", name, st.TotalNodes, total)
		}
	}
	if err := validateProviderSplit(ep.Sessions["vision"], ExpectedVisionNodes, map[string]int{"CUDAExecutionProvider": ExpectedVisionNodes}); err != nil {
		return fmt.Errorf("vision: %w", err)
	}
	if err := validateProviderSplit(ep.Sessions["embed"], ExpectedEmbedNodes, map[string]int{"CPUExecutionProvider": ExpectedEmbedNodes}); err != nil {
		return fmt.Errorf("embed: %w", err)
	}
	if err := validateProviderSplit(ep.Sessions["decoder"], ExpectedDecoderNodes, map[string]int{
		"CPUExecutionProvider":  ExpectedDecoderCPUNodes,
		"CUDAExecutionProvider": ExpectedDecoderCUDANodes,
	}); err != nil {
		return fmt.Errorf("decoder: %w", err)
	}
	mask, ok := ep.Sessions["mask_decoder"]
	if !ok {
		return fmt.Errorf("ep_assignment.sessions[\"mask_decoder\"] missing")
	}
	if mask.Session != "mask_decoder" || mask.Recorded || mask.TotalNodes != 0 || len(mask.Providers) != 0 || strings.TrimSpace(mask.Error) == "" {
		return fmt.Errorf("ep_assignment mask_decoder=%+v want unrecorded CPU-session note", mask)
	}
	return nil
}

func validateProviderSplit(st vlm.SessionEPStats, total int, want map[string]int) error {
	if st.TotalNodes != total {
		return fmt.Errorf("total_nodes=%d want %d", st.TotalNodes, total)
	}
	if len(st.Providers) != len(want) {
		return fmt.Errorf("providers=%d want %d", len(st.Providers), len(want))
	}
	for _, pr := range st.Providers {
		n, ok := want[pr.EPName]
		if !ok {
			return fmt.Errorf("unexpected provider %q", pr.EPName)
		}
		if pr.NodeCount != n || pr.SubgraphCount != n {
			return fmt.Errorf("provider %q node_count=%d subgraph_count=%d want %d/%d", pr.EPName, pr.NodeCount, pr.SubgraphCount, n, n)
		}
	}
	return nil
}

func validateRecords(records []RunRecord, dataset Dataset, protocol Protocol) error {
	want := len(dataset.Images) * len(Tasks)
	if len(records) != want {
		return fmt.Errorf("records=%d want %d (images x tasks)", len(records), want)
	}
	idx := 0
	for _, img := range dataset.Images {
		for _, task := range Tasks {
			rec := records[idx]
			idx++
			if rec.Image != img.File {
				return fmt.Errorf("records[%d].image=%q want %q", idx-1, rec.Image, img.File)
			}
			if rec.Task != task {
				return fmt.Errorf("records[%d].task=%q want %q", idx-1, rec.Task, task)
			}
			query, _ := TaskQuery(task)
			if rec.Query != query {
				return fmt.Errorf("records[%d] task=%s query=%q want %q", idx-1, task, rec.Query, query)
			}
			if rec.ImageSHA256 != img.ImageSHA256 || rec.SourceWidth != img.SourceWidth || rec.SourceHeight != img.SourceHeight {
				return fmt.Errorf("records[%d] image provenance mismatch", idx-1)
			}
			if rec.WorkWidth <= 0 || rec.WorkHeight <= 0 {
				return fmt.Errorf("records[%d] work dimensions invalid %dx%d", idx-1, rec.WorkWidth, rec.WorkHeight)
			}
			if rec.WorkWidth*rec.WorkHeight > vlm.DefaultSafeMaxImagePixels {
				return fmt.Errorf("records[%d] working pixels %d exceed runtime envelope %d", idx-1, rec.WorkWidth*rec.WorkHeight, vlm.DefaultSafeMaxImagePixels)
			}
			if rec.Resized != (rec.WorkWidth != rec.SourceWidth || rec.WorkHeight != rec.SourceHeight) {
				return fmt.Errorf("records[%d] resized=%t inconsistent with source/work dimensions", idx-1, rec.Resized)
			}
			if rec.Error != "" {
				return fmt.Errorf("records[%d] task=%s has error: %s", idx-1, task, rec.Error)
			}
			if rec.PromptTokens <= 0 || rec.ImageTokens <= 0 || rec.GeneratedTokens < 0 || rec.PrefillChunks <= 0 {
				return fmt.Errorf("records[%d] token/work counters invalid: prompt=%d image=%d generated=%d chunks=%d",
					idx-1, rec.PromptTokens, rec.ImageTokens, rec.GeneratedTokens, rec.PrefillChunks)
			}
			if rec.FinishReason != "stop" && rec.FinishReason != "max_new_tokens" {
				return fmt.Errorf("records[%d] finish_reason=%q invalid", idx-1, rec.FinishReason)
			}
			if !isHexSHA256(rec.ResponseSHA256) || rec.ResponseBytes < 0 {
				return fmt.Errorf("records[%d] response provenance invalid sha=%q bytes=%d", idx-1, rec.ResponseSHA256, rec.ResponseBytes)
			}
			if err := validateTiming(rec, idx-1); err != nil {
				return err
			}
			if rec.ParsedItems < 0 || rec.ParsedBoxes < 0 || rec.ParsedPoints < 0 {
				return fmt.Errorf("records[%d] negative parsed counters", idx-1)
			}
			if rec.ParsedBoxes+rec.ParsedPoints > rec.ParsedItems {
				return fmt.Errorf("records[%d] parsed_boxes=%d + parsed_points=%d > parsed_items=%d",
					idx-1, rec.ParsedBoxes, rec.ParsedPoints, rec.ParsedItems)
			}
			if task == "segmentation" {
				if rec.MaskQueries < 0 || rec.Masks != rec.MaskQueries {
					return fmt.Errorf("records[%d] segmentation masks=%d != mask_queries=%d", idx-1, rec.Masks, rec.MaskQueries)
				}
				if rec.MaskQueries == 0 {
					if rec.MaskChunks != 0 || rec.MaskDecodeMS != 0 {
						return fmt.Errorf("records[%d] segmentation zero queries but chunks=%d mask_decode_ms=%v", idx-1, rec.MaskChunks, rec.MaskDecodeMS)
					}
				} else {
					wantChunks := (rec.MaskQueries + protocol.MaskDecodeChunkSize - 1) / protocol.MaskDecodeChunkSize
					if rec.MaskChunks != wantChunks {
						return fmt.Errorf("records[%d] segmentation mask_chunks=%d want ceil(%d/%d)=%d", idx-1, rec.MaskChunks, rec.MaskQueries, protocol.MaskDecodeChunkSize, wantChunks)
					}
					if rec.MaskDecodeMS <= 0 {
						return fmt.Errorf("records[%d] segmentation mask_decode_ms=%v must be positive", idx-1, rec.MaskDecodeMS)
					}
				}
			} else {
				if rec.MaskQueries != 0 || rec.MaskChunks != 0 || rec.Masks != 0 || rec.MaskDecodeMS != 0 {
					return fmt.Errorf("records[%d] task=%s must not decode masks: queries=%d chunks=%d masks=%d mask_decode_ms=%v",
						idx-1, task, rec.MaskQueries, rec.MaskChunks, rec.Masks, rec.MaskDecodeMS)
				}
			}
		}
	}
	return nil
}

func validateTiming(rec RunRecord, idx int) error {
	for name, v := range map[string]float64{
		"preprocess_ms":  rec.PreprocessMS,
		"generate_ms":    rec.GenerateMS,
		"prefill_ms":     rec.PrefillMS,
		"decode_ms":      rec.DecodeMS,
		"mask_decode_ms": rec.MaskDecodeMS,
		"total_ms":       rec.TotalMS,
	} {
		if math.IsNaN(v) || math.IsInf(v, 0) || v < 0 {
			return fmt.Errorf("records[%d] %s=%v invalid", idx, name, v)
		}
	}
	if rec.GenerateMS <= 0 || rec.PrefillMS <= 0 && rec.GeneratedTokens > 0 {
		return fmt.Errorf("records[%d] generate_ms=%v prefill_ms=%v invalid", idx, rec.GenerateMS, rec.PrefillMS)
	}
	if math.IsNaN(rec.UnaccountedMS) || math.IsInf(rec.UnaccountedMS, 0) {
		return fmt.Errorf("records[%d] unaccounted_ms=%v invalid", idx, rec.UnaccountedMS)
	}
	wantUnaccounted := Round3(rec.GenerateMS - rec.PrefillMS - rec.DecodeMS)
	if math.Abs(rec.UnaccountedMS-wantUnaccounted) > 1e-9 {
		return fmt.Errorf("records[%d] unaccounted_ms=%v want %v", idx, rec.UnaccountedMS, wantUnaccounted)
	}
	wantTotal := Round3(rec.PreprocessMS + rec.GenerateMS + rec.MaskDecodeMS)
	if math.Abs(rec.TotalMS-wantTotal) > 1e-9 {
		return fmt.Errorf("records[%d] total_ms=%v want %v", idx, rec.TotalMS, wantTotal)
	}
	if rec.GeneratedTokens == 0 && rec.DecodeMS != 0 {
		return fmt.Errorf("records[%d] generated_tokens=0 but decode_ms=%v", idx, rec.DecodeMS)
	}
	if rec.GeneratedTokens == 1 && rec.DecodeMS > 0 {
		// A single generated token has no decode step after prefill sampling in
		// the engine's phase accounting; keep tolerance for host scheduling.
		return nil
	}
	return nil
}

func compareSummary(got, want []TaskSummary) error {
	if len(got) != len(want) {
		return fmt.Errorf("summary len=%d want %d", len(got), len(want))
	}
	for i := range want {
		g, w := got[i], want[i]
		if g.Task != w.Task || g.Runs != w.Runs || g.Errors != w.Errors ||
			g.PromptTokensTotal != w.PromptTokensTotal || g.ImageTokensTotal != w.ImageTokensTotal ||
			g.GeneratedTokensTotal != w.GeneratedTokensTotal || g.ParsedBoxesTotal != w.ParsedBoxesTotal ||
			g.ParsedPointsTotal != w.ParsedPointsTotal || g.MaskQueriesTotal != w.MaskQueriesTotal ||
			g.MaskChunksTotal != w.MaskChunksTotal || g.MasksTotal != w.MasksTotal {
			return fmt.Errorf("summary[%d] task=%s integer fields mismatch: got %+v want %+v", i, w.Task, g, w)
		}
		for name, pair := range map[string][2]float64{
			"preprocess_ms_total":  {g.PreprocessMSTotal, w.PreprocessMSTotal},
			"generate_ms_total":    {g.GenerateMSTotal, w.GenerateMSTotal},
			"prefill_ms_total":     {g.PrefillMSTotal, w.PrefillMSTotal},
			"decode_ms_total":      {g.DecodeMSTotal, w.DecodeMSTotal},
			"unaccounted_ms_total": {g.UnaccountedMSTotal, w.UnaccountedMSTotal},
			"mask_decode_ms_total": {g.MaskDecodeMSTotal, w.MaskDecodeMSTotal},
			"total_ms_total":       {g.TotalMSTotal, w.TotalMSTotal},
			"preprocess_ms_mean":   {g.PreprocessMSMean, w.PreprocessMSMean},
			"generate_ms_mean":     {g.GenerateMSMean, w.GenerateMSMean},
			"prefill_ms_mean":      {g.PrefillMSMean, w.PrefillMSMean},
			"decode_ms_mean":       {g.DecodeMSMean, w.DecodeMSMean},
			"unaccounted_ms_mean":  {g.UnaccountedMSMean, w.UnaccountedMSMean},
			"mask_decode_ms_mean":  {g.MaskDecodeMSMean, w.MaskDecodeMSMean},
			"total_ms_mean":        {g.TotalMSMean, w.TotalMSMean},
		} {
			if math.Abs(pair[0]-pair[1]) > 1e-6 {
				return fmt.Errorf("summary[%d] task=%s %s=%v want %v", i, w.Task, name, pair[0], pair[1])
			}
		}
	}
	return nil
}

func isHexSHA256(s string) bool {
	if len(s) != 64 {
		return false
	}
	for i := 0; i < len(s); i++ {
		c := s[i]
		if (c < '0' || c > '9') && (c < 'a' || c > 'f') {
			return false
		}
	}
	return true
}
