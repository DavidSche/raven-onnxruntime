package main

import (
	"fmt"
	"image"
	"os"
	"path/filepath"
	"strings"

	"github.com/DavidSche/raven-onnxruntime/vision/vlm/eval"
	"github.com/DavidSche/raven-onnxruntime/vision/wevisone"
)

type ocrFixture struct {
	File string     `json:"file"`
	W    int        `json:"w"`
	H    int        `json:"h"`
	Text string     `json:"text"`
	Box  [4]float64 `json:"box"`
}

type referFixture struct {
	File    string                `json:"file"`
	W       int                   `json:"w"`
	H       int                   `json:"h"`
	Objects map[string][4]float64 `json:"objects"`
}

type countFixture struct {
	File  string `json:"file"`
	W     int    `json:"w"`
	H     int    `json:"h"`
	Count int    `json:"count"`
	Class string `json:"class"`
}

type vqaFixture struct {
	File     string   `json:"file"`
	W        int      `json:"w"`
	H        int      `json:"h"`
	Keywords []string `json:"keywords"`
}

type imageFixture struct {
	File string `json:"file"`
	W    int    `json:"w"`
	H    int    `json:"h"`
}

type fixtureManifest struct {
	SchemaVersion string                  `json:"schema_version"`
	Generator     string                  `json:"generator"`
	Font          string                  `json:"font"`
	OCR           map[string]ocrFixture   `json:"ocr"`
	Refer         map[string]referFixture `json:"refer"`
	Count         map[string]countFixture `json:"count"`
	VQA           map[string]vqaFixture   `json:"vqa"`
	Boundary      map[string]imageFixture `json:"boundary"`
}

type capRuntime struct {
	ModelDir         string   `json:"model_dir"`
	Policy           string   `json:"policy"`
	Variant          string   `json:"variant"`
	ActivationDType  string   `json:"activation_dtype"`
	Provider         string   `json:"provider"`
	StrictEP         bool     `json:"strict_ep"`
	VisionProvider   string   `json:"vision_provider"`
	EmbedProvider    string   `json:"embed_provider"`
	DecoderProvider  string   `json:"decoder_provider"`
	MaskProvider     string   `json:"mask_provider,omitempty"`
	ORTVersion       string   `json:"ort_reported_version"`
	ModelFamily      string   `json:"model_family"`
	ModelRevision    string   `json:"model_revision"`
	VerifiedTasks    []string `json:"verified_tasks"`
	LoadMS           float64  `json:"model_load_ms"`
	PreprocessWidth  int      `json:"preprocess_contract_width"`
	Qwen3VL4BBlocked string   `json:"qwen3vl_4b_blocker"`
}

type capCase struct {
	ID               string       `json:"id"`
	Category         string       `json:"category"`
	Fixture          string       `json:"fixture"`
	Protocol         string       `json:"protocol"`
	Via              string       `json:"via"`
	ManifestVerified bool         `json:"manifest_verified"`
	Query            string       `json:"query,omitempty"`
	Prompt           string       `json:"prompt,omitempty"`
	Expected         string       `json:"expected,omitempty"`
	Response         string       `json:"response"`
	ResponseSyntaxOK bool         `json:"response_syntax_ok"`
	BoxesNorm        [][4]float64 `json:"boxes_norm,omitempty"`
	BoxesPixels      [][4]float64 `json:"boxes_pixels,omitempty"`
	Labels           []string     `json:"labels,omitempty"`
	ItemCount        int          `json:"item_count"`
	ExpectedCount    *int         `json:"expected_count,omitempty"`
	CountMatch       *bool        `json:"count_match,omitempty"`
	TextExact        *bool        `json:"text_exact,omitempty"`
	TextContains     *bool        `json:"text_contains,omitempty"`
	TargetIoU        *float64     `json:"target_iou,omitempty"`
	KeywordHits      []string     `json:"keyword_hits,omitempty"`
	Pass             bool         `json:"pass"`
	PassReason       string       `json:"pass_reason"`
	FinishReason     string       `json:"finish_reason"`
	GeneratedTokens  int          `json:"generated_tokens"`
	ImageTokens      int          `json:"image_tokens"`
	PrefillMS        float64      `json:"prefill_ms"`
	DecodeMS         float64      `json:"decode_ms"`
	WallMS           float64      `json:"wall_ms"`
	Error            string       `json:"error,omitempty"`
	Notes            string       `json:"notes,omitempty"`
}

type protocolCheck struct {
	ID       string `json:"id"`
	Check    string `json:"check"`
	Expected string `json:"expected"`
	Actual   string `json:"actual"`
	Pass     bool   `json:"pass"`
	Notes    string `json:"notes,omitempty"`
}

type capSummary struct {
	Total      int            `json:"total"`
	Pass       int            `json:"pass"`
	ByCategory map[string]int `json:"by_category_total"`
	PassCat    map[string]int `json:"by_category_pass"`
}

type capReport struct {
	eval.ReportEnvelope
	SchemaVersion string          `json:"schema_version"`
	Tool          string          `json:"tool"`
	GeneratedAt   string          `json:"generated_at"`
	Fixtures      string          `json:"fixtures_manifest"`
	Runtime       capRuntime      `json:"runtime"`
	Summary       capSummary      `json:"summary"`
	Cases         []capCase       `json:"cases"`
	Protocol      []protocolCheck `json:"protocol_checks"`
	Notes         []string        `json:"notes"`
}

type capFixtureMeta struct {
	kind        string
	file        string
	w           int
	h           int
	text        string
	box         [4]float64
	hasBox      bool
	objects     map[string][4]float64
	count       int
	hasCount    bool
	class       string
	keywords    []string
	hasKeywords bool
}

type capQualitySummary struct {
	Total    int
	Pass     int
	Verified int
}

func validateCapabilityReport(raw, fixturesRaw []byte, repoRoot string, tasks []string) (capQualitySummary, error) {
	if err := validateLFTextFile("capability fixtures manifest", fixturesRaw, capabilityFixturesSHA); err != nil {
		return capQualitySummary{}, err
	}
	var fm fixtureManifest
	if err := decodeSingleJSON(fixturesRaw, &fm); err != nil {
		return capQualitySummary{}, fmt.Errorf("parse capability fixtures manifest: %w", err)
	}
	if fm.SchemaVersion != "m5-capability-fixtures-v1" {
		return capQualitySummary{}, fmt.Errorf("capability fixtures schema_version=%q", fm.SchemaVersion)
	}
	if strings.TrimSpace(fm.Generator) == "" {
		return capQualitySummary{}, fmt.Errorf("capability fixtures generator is empty")
	}
	metas, err := buildCapFixtureMetas(&fm, repoRoot)
	if err != nil {
		return capQualitySummary{}, err
	}

	var rep capReport
	if err := decodeSingleJSON(raw, &rep); err != nil {
		return capQualitySummary{}, fmt.Errorf("parse report JSON: %w", err)
	}
	if rep.SchemaVersion != "m5-capability-v1" {
		return capQualitySummary{}, fmt.Errorf("schema_version=%q, want m5-capability-v1", rep.SchemaVersion)
	}
	if rep.Tool != "tools/vlm_m5/capability" {
		return capQualitySummary{}, fmt.Errorf("tool=%q, want tools/vlm_m5/capability", rep.Tool)
	}
	if err := validateRFC3339("generated_at", rep.GeneratedAt); err != nil {
		return capQualitySummary{}, err
	}
	if normalizeSlashPath(rep.Fixtures) != capabilityFixturesRel {
		return capQualitySummary{}, fmt.Errorf("fixtures_manifest=%q, want %q", rep.Fixtures, capabilityFixturesRel)
	}
	if err := checkEnvelope("capability report", rep.ReportEnvelope, tasks); err != nil {
		return capQualitySummary{}, err
	}
	if err := validateCapRuntime(rep.Runtime, tasks); err != nil {
		return capQualitySummary{}, err
	}
	if err := validateCapabilityNotes(rep.Notes); err != nil {
		return capQualitySummary{}, err
	}

	if len(rep.Cases) != expectedCapabilityCases {
		return capQualitySummary{}, fmt.Errorf("cases=%d, want %d", len(rep.Cases), expectedCapabilityCases)
	}
	seenIDs := make(map[string]struct{}, len(rep.Cases))
	var failures []string
	verified := 0
	for i := range rep.Cases {
		c := rep.Cases[i]
		if _, dup := seenIDs[c.ID]; dup {
			return capQualitySummary{}, fmt.Errorf("duplicate case id %q", c.ID)
		}
		seenIDs[c.ID] = struct{}{}
		if c.ManifestVerified {
			verified++
		}
		if err := validateCapabilityCase(c, metas, repoRoot, tasks); err != nil {
			return capQualitySummary{}, fmt.Errorf("case %s: %w", c.ID, err)
		}
		if !c.Pass {
			failures = append(failures, c.ID)
		}
	}
	if len(failures) != 1 || failures[0] != expectedCapabilityFail {
		return capQualitySummary{}, fmt.Errorf("failing cases=%v, want only [%s]", failures, expectedCapabilityFail)
	}

	wantSummary := makeCapSummary(rep.Cases)
	if rep.Summary.Total != wantSummary.Total || rep.Summary.Pass != wantSummary.Pass ||
		!equalIntMap(rep.Summary.ByCategory, wantSummary.ByCategory) ||
		!equalIntMap(rep.Summary.PassCat, wantSummary.PassCat) {
		return capQualitySummary{}, fmt.Errorf("summary=%+v does not match recomputed %+v", rep.Summary, wantSummary)
	}
	if rep.Summary.Total != expectedCapabilityCases || rep.Summary.Pass != expectedCapabilityPass {
		return capQualitySummary{}, fmt.Errorf("summary total/pass=%d/%d, want %d/%d", rep.Summary.Total, rep.Summary.Pass, expectedCapabilityCases, expectedCapabilityPass)
	}

	wantProtocol := expectedProtocolChecks()
	if !equalJSON(rep.Protocol, wantProtocol) {
		return capQualitySummary{}, fmt.Errorf("protocol_checks=%+v do not match recomputed parser contract %+v", rep.Protocol, wantProtocol)
	}
	wantFailures := buildCapFailureSamples(rep.Cases, eval.DefaultFailureSampleLimit)
	if !equalFailureSamples(rep.FailureSamples, wantFailures) {
		return capQualitySummary{}, fmt.Errorf("failure_samples do not match recomputed samples")
	}
	return capQualitySummary{Total: rep.Summary.Total, Pass: rep.Summary.Pass, Verified: verified}, nil
}

func buildCapFixtureMetas(fm *fixtureManifest, repoRoot string) (map[string]capFixtureMeta, error) {
	out := make(map[string]capFixtureMeta)
	add := func(file string, meta capFixtureMeta) error {
		if file == "" {
			return fmt.Errorf("fixture with empty file")
		}
		path := filepath.Join(repoRoot, filepath.FromSlash(capabilityFixturesDir), filepath.FromSlash(normalizeSlashPath(file)))
		cfg, err := readImageConfig(path)
		if err != nil {
			return fmt.Errorf("fixture %s: %w", file, err)
		}
		if cfg.Width != meta.w || cfg.Height != meta.h {
			return fmt.Errorf("fixture %s dimensions=%dx%d, manifest=%dx%d", file, cfg.Width, cfg.Height, meta.w, meta.h)
		}
		if _, dup := out[file]; dup {
			return fmt.Errorf("duplicate capability fixture file %q", file)
		}
		out[file] = meta
		return nil
	}
	if len(fm.OCR) == 0 || len(fm.Refer) == 0 || len(fm.Count) == 0 || len(fm.VQA) == 0 || len(fm.Boundary) == 0 {
		return nil, fmt.Errorf("capability fixtures manifest has an empty section")
	}
	for name, fx := range fm.OCR {
		meta := capFixtureMeta{kind: "ocr", file: fx.File, w: fx.W, h: fx.H, text: fx.Text, box: fx.Box, hasBox: fx.Box[2] > fx.Box[0]}
		if err := add(fx.File, meta); err != nil {
			return nil, fmt.Errorf("ocr fixture %s: %w", name, err)
		}
	}
	for name, fx := range fm.Refer {
		meta := capFixtureMeta{kind: "refer", file: fx.File, w: fx.W, h: fx.H, objects: fx.Objects}
		if err := add(fx.File, meta); err != nil {
			return nil, fmt.Errorf("refer fixture %s: %w", name, err)
		}
	}
	for name, fx := range fm.Count {
		meta := capFixtureMeta{kind: "count", file: fx.File, w: fx.W, h: fx.H, count: fx.Count, hasCount: true, class: fx.Class}
		if err := add(fx.File, meta); err != nil {
			return nil, fmt.Errorf("count fixture %s: %w", name, err)
		}
	}
	for name, fx := range fm.VQA {
		meta := capFixtureMeta{kind: "vqa", file: fx.File, w: fx.W, h: fx.H, keywords: fx.Keywords, hasKeywords: true}
		if err := add(fx.File, meta); err != nil {
			return nil, fmt.Errorf("vqa fixture %s: %w", name, err)
		}
	}
	for name, fx := range fm.Boundary {
		meta := capFixtureMeta{kind: "boundary", file: fx.File, w: fx.W, h: fx.H}
		if err := add(fx.File, meta); err != nil {
			return nil, fmt.Errorf("boundary fixture %s: %w", name, err)
		}
	}
	return out, nil
}

func readImageConfig(path string) (image.Config, error) {
	f, err := os.Open(path)
	if err != nil {
		return image.Config{}, err
	}
	defer f.Close()
	cfg, _, err := image.DecodeConfig(f)
	if err != nil {
		return image.Config{}, fmt.Errorf("decode config: %w", err)
	}
	return cfg, nil
}

func validateCapRuntime(rt capRuntime, tasks []string) error {
	if normalizeSlashPath(rt.ModelDir) != expectedModelDir {
		return fmt.Errorf("runtime.model_dir=%q, want %q", rt.ModelDir, expectedModelDir)
	}
	if rt.Policy != "require_gpu" || rt.Variant != "fp16" || rt.ActivationDType != "float16" ||
		rt.Provider != "cuda" || rt.VisionProvider != "cuda" || rt.EmbedProvider != "cpu" ||
		rt.DecoderProvider != "cuda" || rt.MaskProvider != "cpu" || !rt.StrictEP ||
		rt.ORTVersion != expectedORTVersion || rt.ModelFamily != expectedModelFamily ||
		rt.ModelRevision != expectedModelRevision || !equalStrings(rt.VerifiedTasks, tasks) ||
		rt.LoadMS <= 0 || rt.PreprocessWidth != 1280 {
		return fmt.Errorf("runtime fields do not match frozen CUDA/fp16 2B capability evidence: %+v", rt)
	}
	if strings.TrimSpace(rt.Qwen3VL4BBlocked) == "" {
		return fmt.Errorf("runtime.qwen3vl_4b_blocker is empty; 4B limitation must be recorded")
	}
	return nil
}

func validateCapabilityNotes(notes []string) error {
	joined := strings.Join(notes, "\n")
	for _, want := range []string{
		"synthetic",
		"manifest_verified=false",
		"Qwen3-VL-4B",
		"response_syntax_ok",
	} {
		if !strings.Contains(joined, want) {
			return fmt.Errorf("notes missing required honesty statement %q", want)
		}
	}
	return nil
}

func validateCapabilityCase(c capCase, metas map[string]capFixtureMeta, repoRoot string, tasks []string) error {
	if c.Error != "" {
		return fmt.Errorf("non-empty error %q", c.Error)
	}
	if c.Protocol != "wevisone-native" {
		return fmt.Errorf("protocol=%q, want wevisone-native", c.Protocol)
	}
	if c.GeneratedTokens < 0 || c.ImageTokens < 0 || c.PrefillMS < 0 || c.DecodeMS < 0 || c.WallMS < 0 {
		return fmt.Errorf("negative usage/timing values")
	}
	if c.FinishReason != "stop" && c.FinishReason != "max_new_tokens" {
		return fmt.Errorf("finish_reason=%q is not a known vlm finish reason", c.FinishReason)
	}
	if got := wevisone.ResponseSyntaxOK(c.Response); got != c.ResponseSyntaxOK {
		return fmt.Errorf("response_syntax_ok=%t, recomputed %t", c.ResponseSyntaxOK, got)
	}
	task := capabilityTaskForCase(c)
	wantVerified := containsString(tasks, task)
	if c.ManifestVerified != wantVerified {
		return fmt.Errorf("manifest_verified=%t for task %q, want %t", c.ManifestVerified, task, wantVerified)
	}

	base := filepath.Base(normalizeSlashPath(c.Fixture))
	meta, hasMeta := metas[base]
	var cfg image.Config
	var err error
	if hasMeta {
		cfg, err = readImageConfig(filepath.Join(repoRoot, filepath.FromSlash(capabilityFixturesDir), base))
	} else {
		if !strings.ContainsAny(c.Fixture, `/\`) {
			return fmt.Errorf("fixture %q is not in capability fixtures metadata", c.Fixture)
		}
		cfg, err = readImageConfig(filepath.Join(repoRoot, filepath.FromSlash(normalizeSlashPath(c.Fixture))))
	}
	if err != nil {
		return fmt.Errorf("fixture image: %w", err)
	}
	if hasMeta && (meta.w != cfg.Width || meta.h != cfg.Height) {
		return fmt.Errorf("fixture %q metadata dimensions %dx%d, actual %dx%d", base, meta.w, meta.h, cfg.Width, cfg.Height)
	}

	items := wevisone.ParseTaskItems(c.Response)
	switch c.Category {
	case "ocr":
		if !hasMeta || meta.kind != "ocr" {
			return fmt.Errorf("OCR case does not reference an OCR fixture")
		}
		if normalizeSlashPath(c.Fixture) != meta.file || c.Expected != meta.text || c.Query != "detect all the word in the box format" || c.Via != "TaskOCR" {
			return fmt.Errorf("OCR case metadata does not match fixture manifest")
		}
		if err := compareCapCaseItems(c, items, cfg.Width, cfg.Height); err != nil {
			return err
		}
		labelText := strings.Join(c.Labels, "")
		exact := strings.TrimSpace(labelText) == meta.text
		contains := strings.Contains(labelText, meta.text) || strings.Contains(c.Response, meta.text)
		if c.TextExact == nil || *c.TextExact != exact || c.TextContains == nil || *c.TextContains != contains {
			return fmt.Errorf("text_exact/text_contains do not match recomputed values")
		}
		if err := checkCapTargetIoU(c, meta, len(c.BoxesPixels) > 0); err != nil {
			return err
		}
		wantPass := c.ResponseSyntaxOK && contains && len(c.BoxesPixels) > 0
		if c.Pass != wantPass || c.PassReason != "syntax ok + expected text substring + at least one valid box" {
			return fmt.Errorf("pass/pass_reason=%t/%q, recomputed %t/syntax-ok-reason", c.Pass, c.PassReason, wantPass)
		}
	case "referring":
		objKey := strings.TrimPrefix(c.ID, "refer/")
		if !hasMeta || meta.kind != "refer" {
			return fmt.Errorf("referring case does not reference a refer fixture")
		}
		gt, ok := meta.objects[objKey]
		if !ok {
			return fmt.Errorf("object %q missing from refer fixture", objKey)
		}
		if normalizeSlashPath(c.Fixture) != meta.file || c.Query != "the "+strings.ReplaceAll(objKey, "_", " ") ||
			c.Expected != fmt.Sprintf("box %v IoU>=0.3", gt) || c.Via != "Generate(BuildPrompt(referring))" {
			return fmt.Errorf("referring case metadata does not match fixture manifest")
		}
		if err := compareCapCaseItems(c, items, cfg.Width, cfg.Height); err != nil {
			return err
		}
		if len(c.BoxesPixels) == 0 {
			return fmt.Errorf("referring case has no predicted boxes")
		}
		best := 0.0
		for _, b := range c.BoxesPixels {
			if v := eval.IOU(b, gt); v > best {
				best = v
			}
		}
		if c.TargetIoU == nil || !equalFloat(*c.TargetIoU, best, reportedFloatTolerance) {
			return fmt.Errorf("target_iou=%v, recomputed %.12f", c.TargetIoU, best)
		}
		wantPass := best >= 0.3
		if c.Pass != wantPass || c.PassReason != "best predicted box IoU>=0.3 with target" {
			return fmt.Errorf("pass/pass_reason=%t/%q, recomputed %t", c.Pass, c.PassReason, wantPass)
		}
	case "counting":
		if !hasMeta || meta.kind != "count" || !meta.hasCount {
			return fmt.Errorf("counting case does not reference a count fixture")
		}
		if normalizeSlashPath(c.Fixture) != meta.file || c.Query != meta.class ||
			c.Expected != fmt.Sprintf("%d boxes", meta.count) || c.Via != "Generate(BuildPrompt(count_box))" {
			return fmt.Errorf("counting case metadata does not match fixture manifest")
		}
		if err := compareCapCaseItems(c, items, cfg.Width, cfg.Height); err != nil {
			return err
		}
		if c.ExpectedCount == nil || *c.ExpectedCount != meta.count {
			return fmt.Errorf("expected_count=%v, want %d", c.ExpectedCount, meta.count)
		}
		match := len(items) == meta.count
		if c.CountMatch == nil || *c.CountMatch != match || c.Pass != match {
			return fmt.Errorf("count_match/pass=%v/%t, recomputed %t", c.CountMatch, c.Pass, match)
		}
		const countReason = "parsed box/point count equals expected (strict response_syntax_ok recorded separately)"
		if c.PassReason != countReason {
			return fmt.Errorf("pass_reason=%q, want %q", c.PassReason, countReason)
		}
		if !c.ResponseSyntaxOK {
			const note = "strict ResponseSyntaxOK=false because the model appends non-protocol text (e.g. \"Total number: N\") after </box>; ParseTaskItems still extracts the boxes"
			if c.Notes != note {
				return fmt.Errorf("non-strict syntax note mismatch: %q", c.Notes)
			}
		} else if c.Notes != "" {
			return fmt.Errorf("unexpected notes on syntax-valid counting case: %q", c.Notes)
		}
	case "vqa":
		if !hasMeta || meta.kind != "vqa" || !meta.hasKeywords {
			return fmt.Errorf("vqa case does not reference a vqa fixture")
		}
		if normalizeSlashPath(c.Fixture) != meta.file || c.Query != "Describe this image in one sentence." ||
			c.Expected != "non-empty description mentioning visible content" || c.Via != "Generate(BuildPrompt(freeform))" {
			return fmt.Errorf("vqa case metadata does not match fixture manifest")
		}
		if c.ItemCount != 0 || len(c.BoxesNorm) != 0 || len(c.BoxesPixels) != 0 || len(c.Labels) != 0 {
			return fmt.Errorf("vqa case unexpectedly populates parsed items")
		}
		hits := keywordHits(c.Response, meta.keywords)
		if !equalStrings(c.KeywordHits, hits) {
			return fmt.Errorf("keyword_hits=%v, recomputed %v", c.KeywordHits, hits)
		}
		wantPass := strings.TrimSpace(c.Response) != "" && len(hits) > 0
		if c.Pass != wantPass || c.PassReason != "non-empty response with at least one expected keyword hit" {
			return fmt.Errorf("pass/pass_reason=%t/%q, recomputed %t", c.Pass, c.PassReason, wantPass)
		}
	case "boundary":
		if err := validateCapBoundaryCase(c, meta, hasMeta, items, cfg.Width, cfg.Height); err != nil {
			return err
		}
	case "protocol":
		if err := validateCapProtocolCase(c, base, items, cfg.Width, cfg.Height); err != nil {
			return err
		}
	default:
		return fmt.Errorf("unknown category %q", c.Category)
	}
	return nil
}

func capabilityTaskForCase(c capCase) string {
	switch c.Category {
	case "ocr":
		return "ocr"
	case "referring":
		return "referring"
	case "counting":
		return "count_box"
	case "vqa":
		return "freeform"
	case "protocol":
		if c.Via == "TaskSegmentation" {
			return "segmentation"
		}
		return "detection"
	case "boundary":
		switch c.Via {
		case "TaskOCR":
			return "ocr"
		case "Generate(BuildPrompt(freeform))":
			return "freeform"
		default:
			return "detection"
		}
	default:
		return ""
	}
}

func validateCapBoundaryCase(c capCase, meta capFixtureMeta, hasMeta bool, items []wevisone.TaskItem, w, h int) error {
	if !hasMeta {
		return fmt.Errorf("boundary case does not reference a capability fixture")
	}
	switch c.Via {
	case "TaskDetection(Query=person)":
		const reason = "ran without error and response syntax is valid"
		if c.Query != "person" || c.Expected != "no crash; syntax valid; blank image produces empty/none result" {
			return fmt.Errorf("detection boundary metadata mismatch")
		}
		if err := compareCapCaseItems(c, items, w, h); err != nil {
			return err
		}
		wantPass := c.ResponseSyntaxOK
		wantReason := reason
		if strings.HasPrefix(c.ID, "boundary/boundary_blank") {
			emptyOK := c.ItemCount == 0
			wantPass = wantPass && emptyOK
			if emptyOK {
				wantReason = "blank image produced empty/none response with valid syntax"
			} else {
				wantReason = "blank image produced boxes"
			}
		}
		if c.Pass != wantPass || c.PassReason != wantReason {
			return fmt.Errorf("boundary detection pass/pass_reason=%t/%q, recomputed %t/%q", c.Pass, c.PassReason, wantPass, wantReason)
		}
	case "TaskOCR":
		const reason = "ran without error and response syntax is valid"
		if c.Query != "detect all the word in the box format" || c.Expected != "no crash; syntax valid" {
			return fmt.Errorf("OCR boundary metadata mismatch")
		}
		if err := compareCapCaseItems(c, items, w, h); err != nil {
			return err
		}
		if c.Pass != c.ResponseSyntaxOK || c.PassReason != reason {
			return fmt.Errorf("boundary OCR pass/pass_reason=%t/%q, recomputed %t", c.Pass, c.PassReason, c.ResponseSyntaxOK)
		}
	case "Generate(BuildPrompt(freeform))":
		if meta.kind != "vqa" {
			return fmt.Errorf("freeform boundary fixture is not a vqa fixture")
		}
		if c.ItemCount != 0 || len(c.BoxesNorm) != 0 || len(c.BoxesPixels) != 0 || len(c.Labels) != 0 {
			return fmt.Errorf("freeform boundary case unexpectedly populates parsed items")
		}
		switch c.ID {
		case "boundary/truncated_prompt":
			if c.Query != "Please describe the" || c.Expected != "no crash; records finish reason on truncated prompt" {
				return fmt.Errorf("truncated_prompt metadata mismatch")
			}
			if !c.Pass || c.PassReason != "returned result without crash on incomplete prompt" {
				return fmt.Errorf("truncated_prompt pass/pass_reason=%t/%q", c.Pass, c.PassReason)
			}
		case "boundary/max_new_tokens":
			if c.Query != "Describe this image in detail." || c.Expected != "finish_reason=max_new_tokens with generated_tokens=8" {
				return fmt.Errorf("max_new_tokens metadata mismatch")
			}
			wantPass := c.FinishReason == "max_new_tokens" && c.GeneratedTokens == 8
			if c.Pass != wantPass || c.PassReason != "finish_reason must be max_new_tokens and generated_tokens must equal the cap" {
				return fmt.Errorf("max_new_tokens pass/pass_reason=%t/%q, recomputed %t", c.Pass, c.PassReason, wantPass)
			}
		default:
			return fmt.Errorf("unexpected freeform boundary case id %q", c.ID)
		}
	default:
		return fmt.Errorf("unexpected boundary via %q", c.Via)
	}
	return nil
}

func validateCapProtocolCase(c capCase, base string, items []wevisone.TaskItem, w, h int) error {
	const m1Fixture = "tools/vlm_m1/fixtures/images/square_1to1_1obj.png"
	if normalizeSlashPath(c.Fixture) != m1Fixture {
		return fmt.Errorf("protocol fixture=%q, want %q", c.Fixture, m1Fixture)
	}
	if base != "square_1to1_1obj.png" {
		return fmt.Errorf("unexpected protocol fixture base %q", base)
	}
	if err := compareCapCaseItems(c, items, w, h); err != nil {
		return err
	}
	switch c.ID {
	case "protocol/detection_native":
		if c.Via != "TaskDetection" || c.Query != "all objects" || c.Expected != "valid <ref>/<box> syntax, items>0, finish=stop" {
			return fmt.Errorf("detection_native metadata mismatch")
		}
		wantPass := c.ResponseSyntaxOK && c.ItemCount > 0 && c.FinishReason == "stop"
		if c.Pass != wantPass || c.PassReason != "valid syntax + boxes parsed + finish_reason=stop" {
			return fmt.Errorf("detection_native pass/pass_reason=%t/%q, recomputed %t", c.Pass, c.PassReason, wantPass)
		}
	case "protocol/segmentation_obj":
		if c.Via != "TaskSegmentation" || c.Query != "all objects" || c.Expected != "each <OBJ> segment yields one box; finish=stop; syntax valid" {
			return fmt.Errorf("segmentation_obj metadata mismatch")
		}
		objCount := strings.Count(strings.ToUpper(c.Response), "<OBJ>")
		wantPass := c.ResponseSyntaxOK && objCount == c.ItemCount && objCount > 0 && c.FinishReason == "stop"
		wantReason := fmt.Sprintf("<OBJ> count=%d equals parsed boxes=%d, finish=%s, syntax=%t", objCount, c.ItemCount, c.FinishReason, c.ResponseSyntaxOK)
		if c.Pass != wantPass || c.PassReason != wantReason {
			return fmt.Errorf("segmentation_obj pass/pass_reason=%t/%q, recomputed %t/%q", c.Pass, c.PassReason, wantPass, wantReason)
		}
	default:
		return fmt.Errorf("unexpected protocol case id %q", c.ID)
	}
	return nil
}

func compareCapCaseItems(c capCase, items []wevisone.TaskItem, w, h int) error {
	if c.ItemCount != len(items) {
		return fmt.Errorf("item_count=%d, parsed %d", c.ItemCount, len(items))
	}
	labels := make([]string, 0, len(items))
	boxesNorm := make([][4]float64, 0, len(items))
	boxesPixels := make([][4]float64, 0, len(items))
	for _, it := range items {
		labels = append(labels, it.Label)
		if it.Box[2] > it.Box[0] && it.Box[3] > it.Box[1] && it.Box[0] >= 0 && it.Box[1] >= 0 && it.Box[2] <= 1 && it.Box[3] <= 1 {
			boxesNorm = append(boxesNorm, it.Box)
			boxesPixels = append(boxesPixels, [4]float64{it.Box[0] * float64(w), it.Box[1] * float64(h), it.Box[2] * float64(w), it.Box[3] * float64(h)})
		}
	}
	if !equalStrings(c.Labels, labels) {
		return fmt.Errorf("labels=%v, parsed %v", c.Labels, labels)
	}
	if err := compareCapBoxes("boxes_norm", c.BoxesNorm, boxesNorm); err != nil {
		return err
	}
	return compareCapBoxes("boxes_pixels", c.BoxesPixels, boxesPixels)
}

func compareCapBoxes(label string, got, want [][4]float64) error {
	if len(got) != len(want) {
		return fmt.Errorf("%s count=%d, parsed %d", label, len(got), len(want))
	}
	for i := range got {
		for j := 0; j < 4; j++ {
			if !equalFloat(got[i][j], want[i][j], reportedFloatTolerance) {
				return fmt.Errorf("%s[%d][%d]=%v, parsed %v", label, i, j, got[i][j], want[i][j])
			}
		}
	}
	return nil
}

func checkCapTargetIoU(c capCase, meta capFixtureMeta, haveBox bool) error {
	if haveBox && meta.hasBox {
		want := eval.IOU(c.BoxesPixels[0], meta.box)
		if c.TargetIoU == nil || !equalFloat(*c.TargetIoU, want, reportedFloatTolerance) {
			return fmt.Errorf("target_iou=%v, recomputed %.12f", c.TargetIoU, want)
		}
		return nil
	}
	if c.TargetIoU != nil {
		return fmt.Errorf("unexpected target_iou=%v without a valid box", *c.TargetIoU)
	}
	return nil
}

func keywordHits(response string, keywords []string) []string {
	low := strings.ToLower(response)
	var hits []string
	for _, kw := range keywords {
		if strings.Contains(low, strings.ToLower(kw)) {
			hits = append(hits, kw)
		}
	}
	return hits
}

func makeCapSummary(cases []capCase) capSummary {
	s := capSummary{Total: len(cases), ByCategory: map[string]int{}, PassCat: map[string]int{}}
	for _, c := range cases {
		s.ByCategory[c.Category]++
		if c.Pass {
			s.Pass++
			s.PassCat[c.Category]++
		}
	}
	return s
}

func equalIntMap(a, b map[string]int) bool {
	if len(a) != len(b) {
		return false
	}
	for k, v := range a {
		if b[k] != v {
			return false
		}
	}
	return true
}

func expectedProtocolChecks() []protocolCheck {
	checks := []protocolCheck{}
	const emptyResponse = "<ref>x</ref><box>none</box><|im_end|>"
	emptyItems := wevisone.ParseTaskItems(emptyResponse)
	emptySyntax := wevisone.ResponseSyntaxOK(emptyResponse)
	checks = append(checks, protocolCheck{
		ID:       "protocol/empty_none",
		Check:    "native empty prediction <box>none</box>",
		Expected: "0 items, syntax valid",
		Actual:   fmt.Sprintf("items=%d syntax=%t", len(emptyItems), emptySyntax),
		Pass:     len(emptyItems) == 0 && emptySyntax,
	})
	const dupNativeResponse = "<ref>person</ref><box><100><100><200><200>,<100><100><200><200></box><|im_end|>"
	dupNative := wevisone.ParseTaskItems(dupNativeResponse)
	checks = append(checks, protocolCheck{
		ID:       "protocol/duplicate_native",
		Check:    "native duplicate box output is preserved (official parse_seg_boxes does not dedup)",
		Expected: "2 boxes parsed",
		Actual:   fmt.Sprintf("items=%d", len(dupNative)),
		Pass:     len(dupNative) == 2,
		Notes:    "Matches official engine.py parse_seg_boxes behavior; callers/task layer must decide whether duplicate suppression is wanted.",
	})
	dupJSON := eval.ParseResponse(`{"count":2,"boxes":[[0.1,0.1,0.2,0.2],[0.1,0.1,0.2,0.2]]}`, 1000, 1000)
	checks = append(checks, protocolCheck{
		ID:       "protocol/duplicate_json",
		Check:    "JSON detection parser de-duplicates identical boxes",
		Expected: "1 unique box",
		Actual:   fmt.Sprintf("boxes=%d count=%d", len(dupJSON.Boxes), dupJSON.Count),
		Pass:     len(dupJSON.Boxes) == 1,
	})
	badCoord := wevisone.ResponseSyntaxOK("<ref>person</ref><box><100><100><2001><200></box>")
	checks = append(checks, protocolCheck{
		ID:       "protocol/invalid_coordinate",
		Check:    "native parser rejects out-of-range/invalid coordinate syntax",
		Expected: "syntax=false",
		Actual:   fmt.Sprintf("syntax=%t", badCoord),
		Pass:     !badCoord,
	})
	checks = append(checks, protocolCheck{
		ID:       "protocol/stop_token",
		Check:    "generation stops on EOS and FinishReason=stop",
		Expected: "FinishReason stop; last TokenID in model stop_token_ids (WeVisOne 151645)",
		Actual:   "checked in live protocol cases via finish_reason=stop",
		Pass:     true,
		Notes:    "Live protocol cases require finish_reason=stop; EOS inclusion is covered by M1 golden tests and vision/vlm engine unit tests.",
	})
	return checks
}

func buildCapFailureSamples(cases []capCase, limitPerCategory int) []eval.FailureSample {
	if limitPerCategory <= 0 || len(cases) == 0 {
		return nil
	}
	counts := map[string]int{}
	out := make([]eval.FailureSample, 0, len(cases))
	for _, c := range cases {
		if c.Pass {
			continue
		}
		category := c.Category
		if category == "" {
			category = "uncategorized"
		}
		if counts[category] >= limitPerCategory {
			continue
		}
		counts[category]++
		reason := c.PassReason
		if reason == "" && c.Error != "" {
			reason = "execution error"
		}
		if reason == "" {
			reason = "case failed"
		}
		out = append(out, eval.FailureSample{
			Category:        category,
			CaseID:          c.ID,
			File:            c.Fixture,
			Reason:          reason,
			Error:           c.Error,
			FinishReason:    c.FinishReason,
			ResponsePreview: eval.TruncatePreview(c.Response, 240),
		})
	}
	return out
}
