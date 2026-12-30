// Command eval_masks evaluates WeVisOne segmentation/matting masks against
// ground-truth mask PNGs using vision/vlm/eval mask metrics. It runs verified
// tasks through the task layer and records manifest-unverified tasks (for
// example matting before capability signing) as explicit exploratory cases via
// the same official prompt and mask decoder.
package main

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"flag"
	"fmt"
	"image"
	_ "image/jpeg"
	"image/png"
	"math"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"time"

	"github.com/DavidSche/raven-onnxruntime/vision/vlm"
	"github.com/DavidSche/raven-onnxruntime/vision/vlm/eval"
	"github.com/DavidSche/raven-onnxruntime/vision/wevisone"
)

type fixtureCase struct {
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

// maskPaths returns the fixture's ground-truth mask files. A case must declare
// either one "mask" (single instance) or "masks" (multi-instance); mixing both
// or omitting both is rejected.
func (c fixtureCase) maskPaths() ([]string, error) {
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

type fixtureManifest struct {
	SchemaVersion string        `json:"schema_version"`
	Generator     string        `json:"generator"`
	Note          string        `json:"note"`
	Cases         []fixtureCase `json:"cases"`
}

type runtimeEvidence struct {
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

type report struct {
	eval.ReportEnvelope
	SchemaVersion         string                       `json:"schema_version"`
	Tool                  string                       `json:"tool"`
	GeneratedAt           string                       `json:"generated_at"`
	Fixtures              string                       `json:"fixtures_manifest"`
	FixturesSHA           string                       `json:"fixtures_manifest_sha256"`
	MaxNewTokens          int                          `json:"max_new_tokens"`
	RejectWholeImageBoxes bool                         `json:"reject_whole_image_boxes"`
	Runtime               runtimeEvidence              `json:"runtime"`
	Thresholds            eval.MaskEvalOptions         `json:"thresholds"`
	Summary               *eval.MaskSummary            `json:"summary"`
	ByTask                map[string]*eval.MaskSummary `json:"by_task"`
	Notes                 []string                     `json:"notes"`
}

func main() {
	fixturesPath := flag.String("fixtures", "tools/vlm_m6/fixtures/mask_eval/manifest.json", "mask eval fixture manifest path")
	outPath := flag.String("out", "tools/vlm_m6/out/mask_eval.json", "output JSON report path")
	predDir := flag.String("pred-dir", "", "optional directory to save predicted mask PNGs")
	modelDir := flag.String("model-dir", os.Getenv("RAVEN_VLM_MODEL_DIR"), "VLM artifact directory")
	ortLib := flag.String("ort-lib", os.Getenv("RAVEN_ORT_LIB_PATH"), "ONNX Runtime shared library path")
	variant := flag.String("variant", os.Getenv("RAVEN_VLM_VARIANT"), "artifact variant")
	policy := flag.String("policy", envDefault("RAVEN_VLM_POLICY", string(vlm.ExecutionAuto)), "execution policy")
	skipHash := flag.Bool("skip-hash", os.Getenv("RAVEN_VLM_SKIP_HASH") == "1", "skip manifest hash verification")
	allowUnverified := flag.Bool("allow-unverified", os.Getenv("RAVEN_VLM_ALLOW_UNVERIFIED") == "1", "allow unverified variant")
	maxNewTokens := flag.Int("max-new-tokens", 64, "max new tokens per case")
	rejectWhole := flag.Bool("reject-whole-image-boxes", os.Getenv("RAVEN_VLM_REJECT_WHOLE_IMAGE_BOXES") == "1", "opt-in whole-image box guard when pairing <OBJ> boxes and hiddens for mask decoding (default false preserves official parse semantics)")
	failureSampleLimit := flag.Int("failure-sample-limit", eval.DefaultFailureSampleLimit, "max failure samples per category (0 disables)")
	flag.Parse()

	if *modelDir == "" {
		fmt.Fprintln(os.Stderr, "eval_masks: -model-dir or RAVEN_VLM_MODEL_DIR is required")
		os.Exit(2)
	}
	manifestRaw, err := os.ReadFile(*fixturesPath)
	if err != nil {
		fmt.Fprintf(os.Stderr, "eval_masks: read fixtures: %v\n", err)
		os.Exit(1)
	}
	fixtureSum := sha256.Sum256(manifestRaw)
	fixturesSHA := hex.EncodeToString(fixtureSum[:])
	var fm fixtureManifest
	if err := json.Unmarshal(manifestRaw, &fm); err != nil {
		fmt.Fprintf(os.Stderr, "eval_masks: parse fixtures: %v\n", err)
		os.Exit(1)
	}
	if fm.SchemaVersion != "m6-mask-eval-fixtures-v1" {
		fmt.Fprintf(os.Stderr, "eval_masks: unsupported fixture schema %q\n", fm.SchemaVersion)
		os.Exit(2)
	}
	if len(fm.Cases) == 0 {
		fmt.Fprintln(os.Stderr, "eval_masks: fixture manifest has no cases")
		os.Exit(2)
	}

	cfg := wevisone.DefaultConfig()
	cfg.ModelDir = *modelDir
	if *ortLib != "" {
		cfg.OnnxRuntimeLibPath = *ortLib
	}
	cfg.Variant = *variant
	cfg.Policy = vlm.ExecutionPolicy(strings.ToLower(*policy))
	cfg.SkipFileHashVerify = *skipHash
	cfg.AllowUnverified = *allowUnverified
	if err := cfg.Validate(); err != nil {
		fmt.Fprintf(os.Stderr, "eval_masks: invalid config: %v\n", err)
		os.Exit(2)
	}
	tLoad := time.Now()
	eng, err := wevisone.NewWeVisOneEngine(cfg)
	if err != nil {
		fmt.Fprintf(os.Stderr, "eval_masks: NewWeVisOneEngine: %v\n", err)
		os.Exit(1)
	}
	loadMS := float64(time.Since(tLoad).Nanoseconds()) / 1e6
	defer func() {
		if err := eng.Destroy(); err != nil {
			fmt.Fprintf(os.Stderr, "eval_masks: Destroy: %v\n", err)
		}
	}()
	info := eng.ModelInfo()
	exec := eng.ExecutionInfo()
	envelope, err := eval.BuildEnvelope(cfg.ModelDir,
		eval.ModelFingerprint{
			Family:               info.ModelFamily,
			Revision:             info.ModelRevision,
			ArtifactID:           info.ArtifactID,
			GraphContractVersion: strconv.Itoa(info.GraphContractVersion),
		},
		eval.RuntimeFingerprint{
			Policy:             string(cfg.Policy),
			Variant:            exec.Variant,
			ActivationDType:    exec.ActivationDType,
			Provider:           exec.Provider,
			VisionProvider:     exec.VisionProvider,
			EmbedProvider:      exec.EmbedProvider,
			DecoderProvider:    exec.DecoderProvider,
			MaskProvider:       exec.MaskProvider,
			StrictEP:           exec.StrictEP,
			CUDAInitialized:    exec.CUDAInitialized,
			ORTReportedVersion: exec.ORTReportedVersion,
		},
	)
	if err != nil {
		fmt.Fprintf(os.Stderr, "eval_masks: report envelope: %v\n", err)
		os.Exit(1)
	}
	if *predDir != "" {
		if err := os.MkdirAll(*predDir, 0o755); err != nil {
			fmt.Fprintf(os.Stderr, "eval_masks: mkdir pred dir: %v\n", err)
			os.Exit(1)
		}
	}
	rep := &report{
		ReportEnvelope:        envelope,
		SchemaVersion:         "m6-mask-eval-v1",
		Tool:                  "tools/vlm_m6/eval_masks",
		GeneratedAt:           time.Now().UTC().Format(time.RFC3339),
		Fixtures:              *fixturesPath,
		MaxNewTokens:          *maxNewTokens,
		RejectWholeImageBoxes: *rejectWhole,
		Runtime: runtimeEvidence{
			ModelDir: cfg.ModelDir, Policy: string(cfg.Policy), Variant: exec.Variant,
			ActivationDType: exec.ActivationDType, Provider: exec.Provider,
			VisionProvider: exec.VisionProvider, EmbedProvider: exec.EmbedProvider,
			DecoderProvider: exec.DecoderProvider, MaskProvider: exec.MaskProvider,
			StrictEP: exec.StrictEP, CUDAInitialized: exec.CUDAInitialized,
			ORTReportedVersion: exec.ORTReportedVersion, ArtifactID: exec.ModelArtifactID,
			GraphContractVersion: exec.GraphContractVersion, ModelFamily: info.ModelFamily,
			ModelRevision: info.ModelRevision, VerifiedTasks: info.VerifiedTasks,
			MaskDecoder: info.MaskDecoder, LoadMS: round3(loadMS),
		},
		Thresholds: eval.DefaultMaskEvalOptions(),
		ByTask:     map[string]*eval.MaskSummary{},
		Notes: []string{
			"Metrics come from vision/vlm/eval: binary IoU/Dice/Precision/Recall at threshold 0.5, soft alpha MAE over all pixels, and 4-connected boundary F1 with Euclidean tolerance 2 px.",
			"Multi-mask fixtures are matched instance-to-instance with an optimal assignment maximizing matched count then total IoU using pairs at or above match_iou_threshold (default 0.5); instance precision/recall/F1 and matched-pair means are reported alongside per-image metrics.",
			"Segmentation/matting prompts use the official BuildPrompt templates; GT masks are exact synthetic masks from tools/vlm_m6/gen_mask_fixtures.py, not a substitute for real annotated datasets.",
			"Cases whose task is not declared in manifest capabilities.tasks are marked manifest_verified=false and run exploratorily with the same official prompt and mask decoder; they never assert capability support.",
			"RejectWholeImageBoxes defaults to false (official parse semantics); when true, whole-image boxes and their paired <OBJ> hiddens are dropped together before mask decoding.",
		},
	}
	if *failureSampleLimit > 0 {
		rep.Notes = append(rep.Notes, fmt.Sprintf("Report envelope includes up to %d deterministic failure samples per category.", *failureSampleLimit))
	}
	rep.FixturesSHA = fixturesSHA

	baseDir := filepath.Dir(*fixturesPath)
	ctx := context.Background()
	records := make([]eval.MaskRecord, 0, len(fm.Cases))
	for i, fc := range fm.Cases {
		start := time.Now()
		rec := eval.MaskRecord{
			ID:               i + 1,
			File:             fc.Image,
			Task:             fc.Task,
			Query:            fc.Query,
			GTFile:           fc.Mask,
			ManifestVerified: eng.SupportsTask(fc.Task),
		}
		opts := eval.MaskEvalOptions{Threshold: fc.Threshold, BoundaryTolerance: fc.BoundaryTolerance, MatchThreshold: fc.MatchThreshold}
		normOpts, oerr := normalizeOptions(opts)
		if oerr != nil {
			rec.Error = oerr.Error()
			rec.PassReason = "invalid fixture mask eval options"
			rec.WallMS = round3(float64(time.Since(start).Nanoseconds()) / 1e6)
			records = append(records, rec)
			continue
		}
		rec.Threshold = normOpts.Threshold
		rec.BoundaryTolerance = normOpts.BoundaryTolerance
		rec.MatchThreshold = normOpts.MatchThreshold
		maskPaths, mperr := fc.maskPaths()
		if mperr != nil {
			rec.Error = mperr.Error()
			rec.PassReason = "invalid fixture mask declaration"
			rec.WallMS = round3(float64(time.Since(start).Nanoseconds()) / 1e6)
			records = append(records, rec)
			continue
		}
		rec.GTFile = strings.Join(maskPaths, ",")
		rec.GTMasks = len(maskPaths)
		imgPath := filepath.Join(baseDir, filepath.FromSlash(fc.Image))
		img, err := decodeImage(imgPath)
		if err != nil {
			rec.Error = fmt.Sprintf("decode image: %v", err)
			rec.PassReason = "fixture image decode failed"
			rec.WallMS = round3(float64(time.Since(start).Nanoseconds()) / 1e6)
			records = append(records, rec)
			continue
		}
		b := img.Bounds()
		rec.Width, rec.Height = b.Dx(), b.Dy()
		gts := make([]*eval.MaskImage, 0, len(maskPaths))
		gtErr := false
		for _, relMask := range maskPaths {
			maskPath := filepath.Join(baseDir, filepath.FromSlash(relMask))
			gt, gerr := eval.LoadMaskPNG(maskPath)
			if gerr != nil {
				rec.Error = fmt.Sprintf("load ground-truth mask %s: %v", relMask, gerr)
				rec.PassReason = "ground-truth mask load failed"
				gtErr = true
				break
			}
			if gt.Width != rec.Width || gt.Height != rec.Height {
				rec.Error = fmt.Sprintf("ground-truth mask %s is %dx%d, image is %dx%d", relMask, gt.Width, gt.Height, rec.Width, rec.Height)
				rec.PassReason = "ground-truth mask size mismatch"
				gtErr = true
				break
			}
			gts = append(gts, gt)
		}
		if gtErr {
			rec.WallMS = round3(float64(time.Since(start).Nanoseconds()) / 1e6)
			records = append(records, rec)
			continue
		}
		masks, raw, rerr := runCase(ctx, eng, fc.Task, fc.Query, img, *maxNewTokens, *rejectWhole)
		rec.WallMS = round3(float64(time.Since(start).Nanoseconds()) / 1e6)
		if raw != nil {
			rec.Content = raw.Text
			rec.Finish = string(raw.FinishReason)
			rec.Generation = generationTrace(raw)
		}
		if rerr != nil {
			rec.Error = rerr.Error()
			rec.PassReason = "generation or mask decode error"
			records = append(records, rec)
			continue
		}
		rec.Masks = len(masks)
		preds := make([]*eval.MaskImage, 0, len(masks))
		for mi, mask := range masks {
			if mask.Width != rec.Width || mask.Height != rec.Height {
				rec.Error = fmt.Sprintf("mask[%d] is %dx%d, image is %dx%d", mi, mask.Width, mask.Height, rec.Width, rec.Height)
				break
			}
			preds = append(preds, &eval.MaskImage{Width: mask.Width, Height: mask.Height, Probabilities: mask.Probabilities})
		}
		if rec.Error != "" {
			rec.PassReason = "predicted mask size mismatch"
			records = append(records, rec)
			continue
		}
		inst, ierr := eval.EvaluateMaskInstances(preds, gts, normOpts)
		if ierr != nil {
			rec.Error = fmt.Sprintf("instance evaluation: %v", ierr)
			rec.PassReason = "mask instance evaluation error"
			records = append(records, rec)
			continue
		}
		rec.Instances = &inst
		// Keep the legacy single worst-case/best-pair metric for single-GT
		// fixtures so existing report consumers stay comparable.
		if len(gts) == 1 {
			var best eval.MaskMetrics
			if len(preds) == 0 {
				zero := &eval.MaskImage{Width: rec.Width, Height: rec.Height, Probabilities: make([]float32, rec.Width*rec.Height)}
				m, merr := eval.EvaluateMaskImage(zero, gts[0], normOpts)
				if merr != nil {
					rec.Error = fmt.Sprintf("empty prediction mask: %v", merr)
				} else {
					best = m
				}
			} else {
				for mi, pred := range preds {
					m, merr := eval.EvaluateMaskImage(pred, gts[0], normOpts)
					if merr != nil {
						rec.Error = fmt.Sprintf("mask[%d]: %v", mi, merr)
						break
					}
					if mi == 0 || m.IoU > best.IoU || (m.IoU == best.IoU && m.Dice > best.Dice) {
						best = m
					}
				}
			}
			if rec.Error == "" {
				rec.Metrics = &best
			}
		}
		if rec.Error == "" && *predDir != "" {
			if len(masks) == 1 {
				rel, perr := saveMaskPNG(*predDir, fc.ID, masks[0])
				if perr != nil {
					rec.Error = fmt.Sprintf("save predicted mask: %v", perr)
				} else {
					rec.PredFile = rel
				}
			} else if len(masks) > 1 {
				for mi, mask := range masks {
					rel, perr := saveMaskPNGIndexed(*predDir, fc.ID, mi, mask)
					if perr != nil {
						rec.Error = fmt.Sprintf("save predicted mask[%d]: %v", mi, perr)
						break
					}
					rec.PredFiles = append(rec.PredFiles, rel)
				}
				if len(rec.PredFiles) > 0 {
					rec.PredFile = rec.PredFiles[0]
				}
			}
		}
		if rec.Error != "" {
			rec.PassReason = "mask evaluation error"
		} else {
			rec.Pass, rec.PassReason = instancePass(&inst)
			if !rec.ManifestVerified {
				rec.PassReason += "; exploratory (task not manifest-verified)"
			}
		}
		records = append(records, rec)
	}

	rep.Summary = eval.AggregateMasks("mask_eval", records, true)
	for _, task := range eval.SortedMaskTaskNames(records) {
		var sub []eval.MaskRecord
		for _, rec := range records {
			if rec.Task == task {
				sub = append(sub, rec)
			}
		}
		rep.ByTask[task] = eval.AggregateMasks(task, sub, false)
	}
	if *failureSampleLimit > 0 {
		rep.FailureSamples = eval.SelectMaskFailureSamples("mask_eval", records, *failureSampleLimit)
	}
	if err := os.MkdirAll(filepath.Dir(*outPath), 0o755); err != nil {
		fmt.Fprintf(os.Stderr, "eval_masks: mkdir: %v\n", err)
		os.Exit(1)
	}
	data, err := json.MarshalIndent(rep, "", " ")
	if err != nil {
		fmt.Fprintf(os.Stderr, "eval_masks: marshal: %v\n", err)
		os.Exit(1)
	}
	if err := os.WriteFile(*outPath, append(data, '\n'), 0o644); err != nil {
		fmt.Fprintf(os.Stderr, "eval_masks: write: %v\n", err)
		os.Exit(1)
	}
	passed := 0
	for _, rec := range records {
		if rec.Pass {
			passed++
		}
	}
	fmt.Fprintf(os.Stderr, "eval_masks: wrote %s (cases=%d pass=%d mean_iou=%.4f mean_dice=%.4f mean_boundary_f1=%.4f mean_mae=%.4f)\n",
		*outPath, len(records), passed, rep.Summary.IoU.Mean, rep.Summary.Dice.Mean, rep.Summary.BoundaryF1.Mean, rep.Summary.MAE.Mean)
}

func normalizeOptions(o eval.MaskEvalOptions) (eval.MaskEvalOptions, error) {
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
		return o, fmt.Errorf("boundary_tolerance %d must be >= 0", o.BoundaryTolerance)
	}
	if math.IsNaN(o.MatchThreshold) || math.IsInf(o.MatchThreshold, 0) || o.MatchThreshold < 0 || o.MatchThreshold > 1 {
		return o, fmt.Errorf("match_iou_threshold %g must be finite in [0,1]", o.MatchThreshold)
	}
	return o, nil
}

// instancePass applies the tool pass rule to an instance evaluation: exact
// instance matching is required (no missed GT, no extra prediction) plus mean
// matched-pair thresholds IoU>=0.5, BoundaryF1>=0.5, MAE<=0.1; empty/empty
// passes.
func instancePass(inst *eval.MaskInstanceResult) (bool, string) {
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

func runCase(ctx context.Context, eng *wevisone.Engine, task, query string, img image.Image, maxNewTokens int, rejectWhole bool) ([]vlm.MaskMap, *vlm.GenerationResult, error) {
	if task != string(wevisone.TaskSegmentation) && task != string(wevisone.TaskMatting) {
		return nil, nil, fmt.Errorf("eval_masks: task %q must be segmentation or matting", task)
	}
	req := wevisone.TaskRequest{
		Query:                 query,
		Generation:            vlm.Request{MaxNewTokens: maxNewTokens, Temperature: 0},
		RejectWholeImageBoxes: rejectWhole,
	}
	if eng.SupportsTask(task) {
		res, err := eng.RunTask(ctx, img, wevisone.WeVisOneTask(task), req)
		if err != nil {
			return nil, nil, err
		}
		return res.Masks, res.Raw, nil
	}
	// Exploratory path for unverified tasks (currently matting): use the same
	// official prompt template and mask decoder without asserting capability.
	opts := wevisone.PromptOptions{Query: query}
	userPrompt, err := wevisone.BuildPrompt(task, opts)
	if err != nil {
		return nil, nil, err
	}
	chatText, err := wevisone.BuildGenerationChatText(userPrompt, true)
	if err != nil {
		return nil, nil, err
	}
	genReq := req.Generation
	genReq.Prompt = chatText
	genReq.CollectObjectHidden = true
	genReq.CollectMaskFeatures = true
	raw, err := eng.Generate(ctx, img, genReq)
	if err != nil {
		return nil, raw, err
	}
	boxes := wevisone.ParseSegBoxes(raw.Text)
	n := len(boxes)
	if len(raw.ObjectHiddens) < n {
		n = len(raw.ObjectHiddens)
	}
	if n <= 0 {
		return nil, raw, nil
	}
	boxes = boxes[:n]
	hiddens := raw.ObjectHiddens[:n]
	if rejectWhole {
		keptBoxes := make([][4]float64, 0, n)
		keptHiddens := make([]vlm.ObjectHidden, 0, n)
		for i := 0; i < n; i++ {
			if wevisone.IsWholeImageBox(boxes[i]) {
				continue
			}
			keptBoxes = append(keptBoxes, boxes[i])
			keptHiddens = append(keptHiddens, hiddens[i])
		}
		boxes, hiddens = keptBoxes, keptHiddens
	}
	if len(boxes) == 0 {
		return nil, raw, nil
	}
	masks, err := eng.DecodeMasks(ctx, vlm.MaskDecodeInput{
		Image:            img,
		Boxes:            boxes,
		ObjectHiddens:    hiddens,
		PremergeFeatures: raw.PremergeFeatures,
	})
	return masks, raw, err
}

func saveMaskPNG(dir, caseID string, mask vlm.MaskMap) (string, error) {
	return saveMaskPNGFile(dir, caseID+".png", caseID, mask)
}

func saveMaskPNGIndexed(dir, caseID string, idx int, mask vlm.MaskMap) (string, error) {
	return saveMaskPNGFile(dir, fmt.Sprintf("%s_p%d.png", caseID, idx), caseID, mask)
}

func saveMaskPNGFile(dir, filename, caseID string, mask vlm.MaskMap) (string, error) {
	name := strings.NewReplacer("/", "_", "\\", "_", ":", "_", " ", "_").Replace(filename)
	if name == "" || name == ".png" {
		name = "mask.png"
	}
	rel := name
	path := filepath.Join(dir, rel)
	img := image.NewGray(image.Rect(0, 0, mask.Width, mask.Height))
	if len(mask.Probabilities) != mask.Width*mask.Height {
		return "", fmt.Errorf("mask %s probabilities=%d want %d", caseID, len(mask.Probabilities), mask.Width*mask.Height)
	}
	for i, p := range mask.Probabilities {
		if math.IsNaN(float64(p)) || p < 0 {
			p = 0
		} else if p > 1 {
			p = 1
		}
		img.Pix[i] = uint8(math.Round(float64(p) * 255))
	}
	f, err := os.Create(path)
	if err != nil {
		return "", err
	}
	if err := png.Encode(f, img); err != nil {
		_ = f.Close()
		return "", err
	}
	if err := f.Close(); err != nil {
		return "", err
	}
	return filepath.ToSlash(filepath.Join(filepath.Base(dir), rel)), nil
}

func decodeImage(path string) (image.Image, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer func() { _ = f.Close() }()
	img, _, err := image.Decode(f)
	return img, err
}

func generationTrace(raw *vlm.GenerationResult) eval.GenerationTrace {
	u := raw.Usage
	return eval.GenerationTrace{
		ImageTokens:     u.ImageTokens,
		PromptTokens:    u.PromptTokens,
		GeneratedTokens: u.GeneratedTokens,
		PrefillMS:       round3(float64(u.PrefillDuration.Nanoseconds()) / 1e6),
		DecodeMS:        round3(float64(u.DecodeDuration.Nanoseconds()) / 1e6),
		WallMS:          round3(float64((u.PrefillDuration + u.DecodeDuration).Nanoseconds()) / 1e6),
		TokenCount:      len(raw.TokenIDs),
	}
}

func round3(v float64) float64 { return math.Round(v*1000) / 1000 }

func envDefault(k, def string) string {
	if v := os.Getenv(k); v != "" {
		return v
	}
	return def
}
