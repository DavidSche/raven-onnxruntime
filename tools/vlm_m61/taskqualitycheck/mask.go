package main

import (
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strings"

	"github.com/DavidSche/raven-onnxruntime/vision/vlm/eval"
)

type maskFixtureCase struct {
	ID                string   `json:"id"`
	Task              string   `json:"task"`
	Query             string   `json:"query"`
	Image             string   `json:"image"`
	Mask              string   `json:"mask,omitempty"`
	Masks             []string `json:"masks,omitempty"`
	Threshold         float64  `json:"threshold,omitempty"`
	BoundaryTolerance int      `json:"boundary_tolerance,omitempty"`
	MatchThreshold    float64  `json:"match_iou_threshold,omitempty"`
}

func (c maskFixtureCase) maskPaths() ([]string, error) {
	if len(c.Masks) > 0 {
		if c.Mask != "" {
			return nil, fmt.Errorf("fixture case %q sets both mask and masks", c.ID)
		}
		for i, m := range c.Masks {
			if strings.TrimSpace(m) == "" {
				return nil, fmt.Errorf("fixture case %q masks[%d] is empty", c.ID, i)
			}
		}
		return c.Masks, nil
	}
	if strings.TrimSpace(c.Mask) == "" {
		return nil, fmt.Errorf("fixture case %q is missing mask/masks", c.ID)
	}
	return []string{c.Mask}, nil
}

type maskFixtureManifest struct {
	SchemaVersion string            `json:"schema_version"`
	Generator     string            `json:"generator"`
	Note          string            `json:"note"`
	Cases         []maskFixtureCase `json:"cases"`
}

type maskRuntimeEvidence struct {
	ModelDir             string   `json:"model_dir"`
	Policy               string   `json:"policy"`
	Variant              string   `json:"variant"`
	ActivationDType      string   `json:"activation_dtype"`
	Provider             string   `json:"provider"`
	VisionProvider       string   `json:"vision_provider"`
	EmbedProvider        string   `json:"embed_provider"`
	DecoderProvider      string   `json:"decoder_provider"`
	MaskProvider         string   `json:"mask_provider,omitempty"`
	StrictEP             bool     `json:"strict_ep"`
	CUDAInitialized      bool     `json:"cuda_initialized"`
	ORTReportedVersion   string   `json:"ort_reported_version"`
	ArtifactID           string   `json:"artifact_id"`
	GraphContractVersion string   `json:"graph_contract_version"`
	ModelFamily          string   `json:"model_family"`
	ModelRevision        string   `json:"model_revision"`
	VerifiedTasks        []string `json:"verified_tasks"`
	MaskDecoder          bool     `json:"mask_decoder"`
	LoadMS               float64  `json:"model_load_ms"`
}

type maskReport struct {
	eval.ReportEnvelope
	SchemaVersion         string                       `json:"schema_version"`
	Tool                  string                       `json:"tool"`
	GeneratedAt           string                       `json:"generated_at"`
	Fixtures              string                       `json:"fixtures_manifest"`
	FixturesSHA           string                       `json:"fixtures_manifest_sha256"`
	MaxNewTokens          int                          `json:"max_new_tokens"`
	RejectWholeImageBoxes bool                         `json:"reject_whole_image_boxes"`
	Runtime               maskRuntimeEvidence          `json:"runtime"`
	Thresholds            eval.MaskEvalOptions         `json:"thresholds"`
	Summary               *eval.MaskSummary            `json:"summary"`
	ByTask                map[string]*eval.MaskSummary `json:"by_task"`
	Notes                 []string                     `json:"notes"`
}

type maskQualitySummary struct {
	N          int
	InstanceTP int
	IoUMean    float64
	BoundaryF1 float64
	MAEMean    float64
	InstanceF1 float64
	RecordPass int
}

func validateMaskReport(raw, fixturesRaw []byte, repoRoot string, tasks []string) (maskQualitySummary, error) {
	if err := validateLFTextFile("mask fixtures manifest", fixturesRaw, maskFixturesFileSHA); err != nil {
		return maskQualitySummary{}, err
	}
	var fm maskFixtureManifest
	if err := decodeSingleJSON(fixturesRaw, &fm); err != nil {
		return maskQualitySummary{}, fmt.Errorf("parse mask fixtures manifest: %w", err)
	}
	if fm.SchemaVersion != "m6-mask-eval-fixtures-v1" {
		return maskQualitySummary{}, fmt.Errorf("fixtures schema_version=%q, want m6-mask-eval-fixtures-v1", fm.SchemaVersion)
	}
	if strings.TrimSpace(fm.Generator) == "" || strings.TrimSpace(fm.Note) == "" {
		return maskQualitySummary{}, fmt.Errorf("fixture manifest generator/note is empty")
	}
	if !strings.Contains(fm.Note, "Synthetic") || !strings.Contains(fm.Note, "not a substitute for real annotated datasets") {
		return maskQualitySummary{}, fmt.Errorf("fixture manifest note does not disclose synthetic-data scope: %q", fm.Note)
	}
	if len(fm.Cases) != expectedMaskCases {
		return maskQualitySummary{}, fmt.Errorf("fixture cases=%d, want %d", len(fm.Cases), expectedMaskCases)
	}
	seenCase := map[string]struct{}{}
	for _, fc := range fm.Cases {
		if fc.ID == "" {
			return maskQualitySummary{}, fmt.Errorf("fixture case has empty id")
		}
		if _, dup := seenCase[fc.ID]; dup {
			return maskQualitySummary{}, fmt.Errorf("duplicate fixture case id %q", fc.ID)
		}
		seenCase[fc.ID] = struct{}{}
		if fc.Task != "segmentation" && fc.Task != "matting" {
			return maskQualitySummary{}, fmt.Errorf("fixture case %s task=%q must be segmentation or matting", fc.ID, fc.Task)
		}
		if strings.TrimSpace(fc.Query) == "" {
			return maskQualitySummary{}, fmt.Errorf("fixture case %s has empty query", fc.ID)
		}
		paths, err := fc.maskPaths()
		if err != nil {
			return maskQualitySummary{}, err
		}
		for _, rel := range paths {
			p := filepath.Join(repoRoot, filepath.FromSlash(maskFixturesDir), filepath.FromSlash(normalizeSlashPath(rel)))
			if _, err := os.Stat(p); err != nil {
				return maskQualitySummary{}, fmt.Errorf("fixture case %s mask %s: %w", fc.ID, rel, err)
			}
		}
		imgPath := filepath.Join(repoRoot, filepath.FromSlash(maskFixturesDir), filepath.FromSlash(normalizeSlashPath(fc.Image)))
		if _, err := readImageConfig(imgPath); err != nil {
			return maskQualitySummary{}, fmt.Errorf("fixture case %s image %s: %w", fc.ID, fc.Image, err)
		}
	}

	var rep maskReport
	if err := decodeSingleJSON(raw, &rep); err != nil {
		return maskQualitySummary{}, fmt.Errorf("parse report JSON: %w", err)
	}
	if rep.SchemaVersion != "m6-mask-eval-v1" {
		return maskQualitySummary{}, fmt.Errorf("schema_version=%q, want m6-mask-eval-v1", rep.SchemaVersion)
	}
	if rep.Tool != "tools/vlm_m6/eval_masks" {
		return maskQualitySummary{}, fmt.Errorf("tool=%q, want tools/vlm_m6/eval_masks", rep.Tool)
	}
	if err := validateRFC3339("generated_at", rep.GeneratedAt); err != nil {
		return maskQualitySummary{}, err
	}
	if normalizeSlashPath(rep.Fixtures) != maskFixturesRel {
		return maskQualitySummary{}, fmt.Errorf("fixtures_manifest=%q, want %q", rep.Fixtures, maskFixturesRel)
	}
	if rep.FixturesSHA != maskFixturesReportSHA {
		return maskQualitySummary{}, fmt.Errorf("fixtures_manifest_sha256=%s, want %s", rep.FixturesSHA, maskFixturesReportSHA)
	}
	if rep.MaxNewTokens != 64 || rep.RejectWholeImageBoxes {
		return maskQualitySummary{}, fmt.Errorf("max_new_tokens=%d reject_whole_image_boxes=%t, want 64/false", rep.MaxNewTokens, rep.RejectWholeImageBoxes)
	}
	if err := checkEnvelope("mask report", rep.ReportEnvelope, tasks); err != nil {
		return maskQualitySummary{}, err
	}
	if err := validateMaskRuntime(rep.Runtime, tasks); err != nil {
		return maskQualitySummary{}, err
	}
	if err := validateMaskNotes(rep.Notes); err != nil {
		return maskQualitySummary{}, err
	}
	wantOpts := eval.DefaultMaskEvalOptions()
	if rep.Thresholds != wantOpts {
		return maskQualitySummary{}, fmt.Errorf("thresholds=%+v, want defaults %+v", rep.Thresholds, wantOpts)
	}
	if rep.Summary == nil {
		return maskQualitySummary{}, fmt.Errorf("summary is nil")
	}
	if len(rep.Summary.Records) != expectedMaskCases {
		return maskQualitySummary{}, fmt.Errorf("summary.records=%d, want %d", len(rep.Summary.Records), expectedMaskCases)
	}

	passCount := 0
	for i := range rep.Summary.Records {
		rec := &rep.Summary.Records[i]
		if i >= len(fm.Cases) {
			return maskQualitySummary{}, fmt.Errorf("record %d has no fixture case", i+1)
		}
		fc := fm.Cases[i]
		if err := validateMaskRecord(rec, fc, i+1, repoRoot, tasks); err != nil {
			return maskQualitySummary{}, fmt.Errorf("record %d (%s): %w", i+1, fc.ID, err)
		}
		if rec.Pass {
			passCount++
		}
	}

	wantSummary := eval.AggregateMasks("mask_eval", rep.Summary.Records, true)
	if !equalJSON(rep.Summary, wantSummary) {
		return maskQualitySummary{}, fmt.Errorf("summary does not match recomputed aggregation over frozen records")
	}
	if rep.Summary.Dataset != "mask_eval" || rep.Summary.N != expectedMaskCases ||
		rep.Summary.Errors != 0 || rep.Summary.Failures != 0 ||
		rep.Summary.InstanceTP != expectedMaskInstances || rep.Summary.GTInstances != expectedMaskInstances ||
		rep.Summary.InstanceFP != 0 || rep.Summary.InstanceFN != 0 {
		return maskQualitySummary{}, fmt.Errorf("summary counts do not match frozen mask benchmark baseline: dataset=%s n=%d errors=%d failures=%d tp=%d gt=%d fp=%d fn=%d",
			rep.Summary.Dataset, rep.Summary.N, rep.Summary.Errors, rep.Summary.Failures,
			rep.Summary.InstanceTP, rep.Summary.GTInstances, rep.Summary.InstanceFP, rep.Summary.InstanceFN)
	}
	if passCount != expectedMaskCases {
		return maskQualitySummary{}, fmt.Errorf("passed mask records=%d, want all %d", passCount, expectedMaskCases)
	}
	if rep.Summary.InstanceF1 < 0.95 {
		return maskQualitySummary{}, fmt.Errorf("instance_f1=%.4f is below quality floor 0.95", rep.Summary.InstanceF1)
	}
	if rep.Summary.IoU.Mean < maskMinMeanIoU {
		return maskQualitySummary{}, fmt.Errorf("mean_iou=%.4f is below quality floor %.2f", rep.Summary.IoU.Mean, maskMinMeanIoU)
	}
	if rep.Summary.BoundaryF1.Mean < maskMinMeanBoundaryF1 {
		return maskQualitySummary{}, fmt.Errorf("mean_boundary_f1=%.4f is below quality floor %.2f", rep.Summary.BoundaryF1.Mean, maskMinMeanBoundaryF1)
	}
	if rep.Summary.MAE.Mean > maskMaxMeanMAE {
		return maskQualitySummary{}, fmt.Errorf("mean_mae=%.4f is above quality ceiling %.2f", rep.Summary.MAE.Mean, maskMaxMeanMAE)
	}

	wantByTask := map[string]*eval.MaskSummary{}
	for _, task := range eval.SortedMaskTaskNames(rep.Summary.Records) {
		var sub []eval.MaskRecord
		for _, rec := range rep.Summary.Records {
			if rec.Task == task {
				sub = append(sub, rec)
			}
		}
		wantByTask[task] = eval.AggregateMasks(task, sub, false)
	}
	if len(rep.ByTask) != len(wantByTask) {
		return maskQualitySummary{}, fmt.Errorf("by_task keys=%d, want %d", len(rep.ByTask), len(wantByTask))
	}
	for task, want := range wantByTask {
		got, ok := rep.ByTask[task]
		if !ok || got == nil {
			return maskQualitySummary{}, fmt.Errorf("by_task missing task %q", task)
		}
		if !equalJSON(got, want) {
			return maskQualitySummary{}, fmt.Errorf("by_task[%q] does not match recomputed aggregation", task)
		}
	}
	wantFailures := eval.SelectMaskFailureSamples("mask_eval", rep.Summary.Records, eval.DefaultFailureSampleLimit)
	if !equalFailureSamples(rep.FailureSamples, wantFailures) {
		return maskQualitySummary{}, fmt.Errorf("failure_samples do not match recomputed samples")
	}
	return maskQualitySummary{
		N:          rep.Summary.N,
		InstanceTP: rep.Summary.InstanceTP,
		IoUMean:    rep.Summary.IoU.Mean,
		BoundaryF1: rep.Summary.BoundaryF1.Mean,
		MAEMean:    rep.Summary.MAE.Mean,
		InstanceF1: rep.Summary.InstanceF1,
		RecordPass: passCount,
	}, nil
}

func validateMaskRuntime(rt maskRuntimeEvidence, tasks []string) error {
	if normalizeSlashPath(rt.ModelDir) != expectedModelDir {
		return fmt.Errorf("runtime.model_dir=%q, want %q", rt.ModelDir, expectedModelDir)
	}
	if rt.Policy != "require_gpu" || rt.Variant != "fp16" || rt.ActivationDType != "float16" ||
		rt.Provider != "cuda" || rt.VisionProvider != "cuda" || rt.EmbedProvider != "cpu" ||
		rt.DecoderProvider != "cuda" || rt.MaskProvider != "cpu" || !rt.StrictEP ||
		!rt.CUDAInitialized || rt.ORTReportedVersion != expectedORTVersion ||
		rt.ArtifactID != expectedArtifactID || rt.GraphContractVersion != expectedGraphVersion ||
		rt.ModelFamily != expectedModelFamily || rt.ModelRevision != expectedModelRevision ||
		!equalStrings(rt.VerifiedTasks, tasks) || !rt.MaskDecoder || rt.LoadMS <= 0 {
		return fmt.Errorf("runtime fields do not match frozen CUDA/fp16 mask evidence: %+v", rt)
	}
	return nil
}

func validateMaskNotes(notes []string) error {
	joined := strings.Join(notes, "\n")
	for _, want := range []string{
		"synthetic",
		"not a substitute for real annotated datasets",
		"manifest_verified=false",
		"RejectWholeImageBoxes",
	} {
		if !strings.Contains(joined, want) {
			return fmt.Errorf("notes missing required honesty statement %q", want)
		}
	}
	return nil
}

func validateMaskRecord(rec *eval.MaskRecord, fc maskFixtureCase, id int, repoRoot string, tasks []string) error {
	if rec.ID != id {
		return fmt.Errorf("id=%d, want %d", rec.ID, id)
	}
	if rec.File != fc.Image || rec.Task != fc.Task || rec.Query != fc.Query {
		return fmt.Errorf("record metadata does not match fixture case %q", fc.ID)
	}
	if rec.Error != "" {
		return fmt.Errorf("non-empty error %q", rec.Error)
	}
	if rec.Finish != "stop" {
		return fmt.Errorf("finish_reason=%q, want stop", rec.Finish)
	}
	gtPaths, err := fc.maskPaths()
	if err != nil {
		return err
	}
	normOpts, err := normalizeMaskOptions(eval.MaskEvalOptions{
		Threshold:         fc.Threshold,
		BoundaryTolerance: fc.BoundaryTolerance,
		MatchThreshold:    fc.MatchThreshold,
	})
	if err != nil {
		return err
	}
	if rec.Threshold != normOpts.Threshold || rec.BoundaryTolerance != normOpts.BoundaryTolerance || rec.MatchThreshold != normOpts.MatchThreshold {
		return fmt.Errorf("thresholds=(%g,%d,%g), want (%g,%d,%g)",
			rec.Threshold, rec.BoundaryTolerance, rec.MatchThreshold,
			normOpts.Threshold, normOpts.BoundaryTolerance, normOpts.MatchThreshold)
	}
	if rec.GTFile != strings.Join(gtPaths, ",") || rec.GTMasks != len(gtPaths) {
		return fmt.Errorf("gt_file/gt_masks do not match fixture case")
	}
	wantVerified := containsString(tasks, fc.Task)
	if rec.ManifestVerified != wantVerified {
		return fmt.Errorf("manifest_verified=%t, want %t", rec.ManifestVerified, wantVerified)
	}
	imgPath := filepath.Join(repoRoot, filepath.FromSlash(maskFixturesDir), filepath.FromSlash(normalizeSlashPath(fc.Image)))
	cfg, err := readImageConfig(imgPath)
	if err != nil {
		return fmt.Errorf("fixture image: %w", err)
	}
	if rec.Width != cfg.Width || rec.Height != cfg.Height {
		return fmt.Errorf("record dimensions=%dx%d, fixture image=%dx%d", rec.Width, rec.Height, cfg.Width, cfg.Height)
	}
	predPaths, err := maskRecordPredictionPaths(rec)
	if err != nil {
		return err
	}
	if rec.Masks != len(predPaths) {
		return fmt.Errorf("masks=%d, prediction files=%d", rec.Masks, len(predPaths))
	}
	if len(predPaths) == 0 {
		return fmt.Errorf("no predicted mask files to re-evaluate")
	}
	gts := make([]*eval.MaskImage, 0, len(gtPaths))
	for _, rel := range gtPaths {
		p := filepath.Join(repoRoot, filepath.FromSlash(maskFixturesDir), filepath.FromSlash(normalizeSlashPath(rel)))
		gt, err := eval.LoadMaskPNG(p)
		if err != nil {
			return fmt.Errorf("load GT mask %s: %w", rel, err)
		}
		if gt.Width != rec.Width || gt.Height != rec.Height {
			return fmt.Errorf("GT mask %s dimensions=%dx%d, record=%dx%d", rel, gt.Width, gt.Height, rec.Width, rec.Height)
		}
		gts = append(gts, gt)
	}
	preds := make([]*eval.MaskImage, 0, len(predPaths))
	for _, rel := range predPaths {
		p := filepath.Join(repoRoot, filepath.FromSlash(maskPredictionsIn), filepath.FromSlash(normalizeSlashPath(rel)))
		pred, err := eval.LoadMaskPNG(p)
		if err != nil {
			return fmt.Errorf("load prediction mask %s: %w", rel, err)
		}
		if pred.Width != rec.Width || pred.Height != rec.Height {
			return fmt.Errorf("prediction mask %s dimensions=%dx%d, record=%dx%d", rel, pred.Width, pred.Height, rec.Width, rec.Height)
		}
		preds = append(preds, pred)
	}
	if rec.Instances == nil {
		return fmt.Errorf("instances is nil")
	}
	wantInst, err := eval.EvaluateMaskInstances(preds, gts, normOpts)
	if err != nil {
		return fmt.Errorf("recompute instance metrics from PNG: %w", err)
	}
	if err := compareMaskInstanceResult(rec.Instances, &wantInst); err != nil {
		return err
	}
	if len(gts) == 1 {
		if rec.Metrics == nil {
			return fmt.Errorf("metrics is nil for single-GT fixture")
		}
		var best eval.MaskMetrics
		for mi, pred := range preds {
			m, err := eval.EvaluateMaskImage(pred, gts[0], normOpts)
			if err != nil {
				return fmt.Errorf("recompute mask[%d] metrics from PNG: %w", mi, err)
			}
			if mi == 0 || m.IoU > best.IoU || (m.IoU == best.IoU && m.Dice > best.Dice) {
				best = m
			}
		}
		if err := compareMaskMetrics("metrics", *rec.Metrics, best, pngQuantizationMAETol); err != nil {
			return err
		}
	} else if rec.Metrics != nil {
		return fmt.Errorf("multi-GT fixture unexpectedly records legacy metrics")
	}
	// pass/pass_reason are formatted from the runner's in-memory mask
	// probabilities; recompute them from the recorded (PNG-verified) instance
	// metrics so rounded mean_mae text stays exact while discrete counts and
	// quality bounds were already cross-checked against reloaded PNGs.
	wantPass, wantReason := maskInstancePass(rec.Instances)
	if !rec.ManifestVerified {
		wantReason += "; exploratory (task not manifest-verified)"
	}
	if rec.Pass != wantPass {
		return fmt.Errorf("pass=%t, recomputed %t", rec.Pass, wantPass)
	}
	if rec.PassReason != wantReason {
		return fmt.Errorf("pass_reason=%q, recomputed %q", rec.PassReason, wantReason)
	}
	if strings.TrimSpace(rec.Content) == "" {
		return fmt.Errorf("empty generated content")
	}
	g := rec.Generation
	if g.ImageTokens <= 0 || g.PromptTokens <= 0 || g.GeneratedTokens <= 0 || g.TokenCount != g.GeneratedTokens ||
		g.PreprocessMS < 0 || g.PrefillMS < 0 || g.DecodeMS < 0 || g.WallMS < 0 || rec.WallMS < 0 {
		return fmt.Errorf("invalid generation trace or timing: %+v wall_ms=%v", g, rec.WallMS)
	}
	if g.WallMS+0.01 < g.PrefillMS+g.DecodeMS {
		return fmt.Errorf("generation wall_ms=%.3f is less than prefill+decode=%.3f", g.WallMS, g.PrefillMS+g.DecodeMS)
	}
	return nil
}

func maskRecordPredictionPaths(rec *eval.MaskRecord) ([]string, error) {
	if rec.Masks <= 0 {
		return nil, fmt.Errorf("masks=%d must be positive", rec.Masks)
	}
	if rec.Masks == 1 {
		if strings.TrimSpace(rec.PredFile) == "" {
			return nil, fmt.Errorf("pred_file is empty for single-mask record")
		}
		if len(rec.PredFiles) != 0 {
			return nil, fmt.Errorf("single-mask record unexpectedly sets pred_files")
		}
		return []string{rec.PredFile}, nil
	}
	if len(rec.PredFiles) != rec.Masks {
		return nil, fmt.Errorf("pred_files=%d, masks=%d", len(rec.PredFiles), rec.Masks)
	}
	if rec.PredFile != rec.PredFiles[0] {
		return nil, fmt.Errorf("pred_file=%q, want first pred_files entry %q", rec.PredFile, rec.PredFiles[0])
	}
	for i, p := range rec.PredFiles {
		if strings.TrimSpace(p) == "" {
			return nil, fmt.Errorf("pred_files[%d] is empty", i)
		}
	}
	return rec.PredFiles, nil
}

func normalizeMaskOptions(o eval.MaskEvalOptions) (eval.MaskEvalOptions, error) {
	if o.Threshold == 0 {
		o.Threshold = eval.DefaultMaskThreshold
	}
	if o.BoundaryTolerance == 0 {
		o.BoundaryTolerance = eval.DefaultMaskBoundaryTolerance
	}
	if o.MatchThreshold == 0 {
		o.MatchThreshold = eval.DefaultMaskMatchThreshold
	}
	if math.IsNaN(o.Threshold) || math.IsInf(o.Threshold, 0) || o.Threshold < 0 || o.Threshold > 1 {
		return o, fmt.Errorf("threshold %g must be finite in [0,1]", o.Threshold)
	}
	if o.BoundaryTolerance < 0 {
		return o, fmt.Errorf("boundary tolerance %d must be >= 0", o.BoundaryTolerance)
	}
	if math.IsNaN(o.MatchThreshold) || math.IsInf(o.MatchThreshold, 0) || o.MatchThreshold < 0 || o.MatchThreshold > 1 {
		return o, fmt.Errorf("match threshold %g must be finite in [0,1]", o.MatchThreshold)
	}
	return o, nil
}

func maskInstancePass(inst *eval.MaskInstanceResult) (bool, string) {
	if inst == nil {
		return false, "no instance metrics"
	}
	if inst.PredInstances == 0 && inst.GTInstances == 0 {
		return true, "empty prediction and empty ground truth"
	}
	if inst.TP != inst.GTInstances || inst.FP != 0 || inst.FN != 0 {
		return false, fmt.Sprintf("matched=%d/%d extra_pred=%d missed_gt=%d", inst.Matched, inst.GTInstances, inst.FP, inst.FN)
	}
	if inst.MeanIoU < 0.5 || inst.MeanBoundaryF1 < 0.5 || inst.MeanMAE > 0.1 {
		return false, fmt.Sprintf("matched=%d/%d mean_iou=%.4f mean_dice=%.4f mean_boundary_f1=%.4f mean_mae=%.4f",
			inst.Matched, inst.GTInstances, inst.MeanIoU, inst.MeanDice, inst.MeanBoundaryF1, inst.MeanMAE)
	}
	return true, fmt.Sprintf("matched=%d/%d pred=%d mean_iou=%.4f mean_dice=%.4f mean_boundary_f1=%.4f mean_mae=%.4f",
		inst.Matched, inst.GTInstances, inst.PredInstances, inst.MeanIoU, inst.MeanDice, inst.MeanBoundaryF1, inst.MeanMAE)
}

func compareMaskMetrics(label string, got, want eval.MaskMetrics, maoTol float64) error {
	if got.Width != want.Width || got.Height != want.Height || got.Pixels != want.Pixels ||
		got.Threshold != want.Threshold || got.BoundaryTolerance != want.BoundaryTolerance ||
		got.PredArea != want.PredArea || got.GTArea != want.GTArea ||
		got.TP != want.TP || got.FP != want.FP || got.FN != want.FN || got.TN != want.TN {
		return fmt.Errorf("%s discrete fields differ: got=%+v recomputed=%+v", label, got, want)
	}
	checks := []struct {
		name string
		a, b float64
		tol  float64
	}{
		{"iou", got.IoU, want.IoU, reportedFloatTolerance},
		{"dice", got.Dice, want.Dice, reportedFloatTolerance},
		{"precision", got.Precision, want.Precision, reportedFloatTolerance},
		{"recall", got.Recall, want.Recall, reportedFloatTolerance},
		{"mae", got.MAE, want.MAE, maoTol},
		{"boundary_precision", got.BoundaryPrecision, want.BoundaryPrecision, reportedFloatTolerance},
		{"boundary_recall", got.BoundaryRecall, want.BoundaryRecall, reportedFloatTolerance},
		{"boundary_f1", got.BoundaryF1, want.BoundaryF1, reportedFloatTolerance},
	}
	for _, c := range checks {
		if !equalFloat(c.a, c.b, c.tol) {
			return fmt.Errorf("%s.%s=%v, recomputed %v (tolerance %g)", label, c.name, c.a, c.b, c.tol)
		}
	}
	return nil
}

func compareMaskInstanceResult(got, want *eval.MaskInstanceResult) error {
	if got == nil || want == nil {
		if got == want {
			return nil
		}
		return fmt.Errorf("instances nil mismatch: got=%v want=%v", got == nil, want == nil)
	}
	if got.PredInstances != want.PredInstances || got.GTInstances != want.GTInstances ||
		got.Matched != want.Matched || got.MissedGT != want.MissedGT || got.ExtraPred != want.ExtraPred ||
		got.TP != want.TP || got.FP != want.FP || got.FN != want.FN {
		return fmt.Errorf("instances discrete fields differ: got=%+v recomputed=%+v", *got, *want)
	}
	checks := []struct {
		name string
		a, b float64
		tol  float64
	}{
		{"precision", got.Precision, want.Precision, reportedFloatTolerance},
		{"recall", got.Recall, want.Recall, reportedFloatTolerance},
		{"f1", got.F1, want.F1, reportedFloatTolerance},
		{"mean_iou", got.MeanIoU, want.MeanIoU, reportedFloatTolerance},
		{"mean_dice", got.MeanDice, want.MeanDice, reportedFloatTolerance},
		{"mean_boundary_f1", got.MeanBoundaryF1, want.MeanBoundaryF1, reportedFloatTolerance},
		{"mean_mae", got.MeanMAE, want.MeanMAE, pngQuantizationMAETol},
	}
	for _, c := range checks {
		if !equalFloat(c.a, c.b, c.tol) {
			return fmt.Errorf("instances.%s=%v, recomputed %v (tolerance %g)", c.name, c.a, c.b, c.tol)
		}
	}
	if !equalInts(got.UnmatchedPreds, want.UnmatchedPreds) || !equalInts(got.UnmatchedGTs, want.UnmatchedGTs) {
		return fmt.Errorf("instances unmatched indices differ: got=(%v,%v) recomputed=(%v,%v)",
			got.UnmatchedPreds, got.UnmatchedGTs, want.UnmatchedPreds, want.UnmatchedGTs)
	}
	if len(got.Matches) != len(want.Matches) {
		return fmt.Errorf("instances matches=%d, recomputed %d", len(got.Matches), len(want.Matches))
	}
	for i := range got.Matches {
		if got.Matches[i].Pred != want.Matches[i].Pred || got.Matches[i].GT != want.Matches[i].GT {
			return fmt.Errorf("instances match[%d] pair=(%d,%d), recomputed=(%d,%d)",
				i, got.Matches[i].Pred, got.Matches[i].GT, want.Matches[i].Pred, want.Matches[i].GT)
		}
		if err := compareMaskMetrics(fmt.Sprintf("instances.match[%d]", i), got.Matches[i].Metrics, want.Matches[i].Metrics, pngQuantizationMAETol); err != nil {
			return err
		}
	}
	return nil
}

func equalInts(a, b []int) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}
