package wevisone

import (
	"context"
	"encoding/json"
	"fmt"
	"image"
	_ "image/jpeg"
	_ "image/png"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/DavidSche/raven-onnxruntime/vision/vlm"
	"github.com/DavidSche/raven-onnxruntime/vision/vlm/eval"
)

type maskEvalFixtureCase struct {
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

func (c maskEvalFixtureCase) maskPaths() ([]string, error) {
	if len(c.Masks) > 0 {
		if c.Mask != "" {
			return nil, fmt.Errorf("case %q sets both mask and masks", c.ID)
		}
		for i, m := range c.Masks {
			if strings.TrimSpace(m) == "" {
				return nil, fmt.Errorf("case %q masks[%d] is empty", c.ID, i)
			}
		}
		return c.Masks, nil
	}
	if strings.TrimSpace(c.Mask) == "" {
		return nil, fmt.Errorf("case %q is missing mask/masks", c.ID)
	}
	return []string{c.Mask}, nil
}

type maskEvalFixtureManifest struct {
	SchemaVersion string                `json:"schema_version"`
	Cases         []maskEvalFixtureCase `json:"cases"`
}

func runMaskEvalFixtureCase(
	t *testing.T,
	ctx context.Context,
	eng *Engine,
	fc maskEvalFixtureCase,
	img image.Image,
	rejectWhole bool,
) ([]MaskMap, *vlm.GenerationResult, error) {
	t.Helper()
	verified := eng.SupportsTask(fc.Task)
	req := TaskRequest{
		Query:                 fc.Query,
		Generation:            vlm.Request{MaxNewTokens: 64, Temperature: 0},
		RejectWholeImageBoxes: rejectWhole,
	}
	switch fc.Task {
	case string(TaskSegmentation), string(TaskMatting):
		if verified {
			res, err := eng.RunTask(ctx, img, WeVisOneTask(fc.Task), req)
			if err != nil {
				return nil, nil, fmt.Errorf("RunTask(%s): %w", fc.Task, err)
			}
			return res.Masks, res.Raw, nil
		}
		// Exploratory path for manifest-unverified tasks (currently matting):
		// same official prompt and mask decoder, explicit manifest_verified=false
		// reporting by the caller.
		userPrompt, err := BuildPrompt(fc.Task, PromptOptions{Query: fc.Query})
		if err != nil {
			return nil, nil, fmt.Errorf("BuildPrompt: %w", err)
		}
		chatText, err := BuildGenerationChatText(userPrompt, true)
		if err != nil {
			return nil, nil, fmt.Errorf("BuildGenerationChatText: %w", err)
		}
		genReq := req.Generation
		genReq.Prompt = chatText
		genReq.CollectObjectHidden = true
		genReq.CollectMaskFeatures = true
		rawRes, err := eng.Generate(ctx, img, genReq)
		if err != nil {
			return nil, rawRes, fmt.Errorf("Generate: %w", err)
		}
		boxes := ParseSegBoxes(rawRes.Text)
		n := len(boxes)
		if len(rawRes.ObjectHiddens) < n {
			n = len(rawRes.ObjectHiddens)
		}
		if n <= 0 {
			return nil, rawRes, nil
		}
		boxes = boxes[:n]
		hiddens := rawRes.ObjectHiddens[:n]
		if rejectWhole {
			keptBoxes := make([][4]float64, 0, n)
			keptHiddens := make([]vlm.ObjectHidden, 0, n)
			for i := 0; i < n; i++ {
				if IsWholeImageBox(boxes[i]) {
					continue
				}
				keptBoxes = append(keptBoxes, boxes[i])
				keptHiddens = append(keptHiddens, hiddens[i])
			}
			boxes, hiddens = keptBoxes, keptHiddens
		}
		if len(boxes) == 0 {
			return nil, rawRes, nil
		}
		masks, err := eng.DecodeMasks(ctx, vlm.MaskDecodeInput{
			Image:            img,
			Boxes:            boxes,
			ObjectHiddens:    hiddens,
			PremergeFeatures: rawRes.PremergeFeatures,
		})
		if err != nil {
			return nil, rawRes, fmt.Errorf("DecodeMasks: %w", err)
		}
		return masks, rawRes, nil
	default:
		return nil, nil, fmt.Errorf("unsupported fixture task %q", fc.Task)
	}
}

func loadMaskEvalFixtureMasks(t *testing.T, base string, fc maskEvalFixtureCase, w, h int) []*eval.MaskImage {
	t.Helper()
	paths, err := fc.maskPaths()
	if err != nil {
		t.Fatalf("case %s: %v", fc.ID, err)
	}
	gts := make([]*eval.MaskImage, 0, len(paths))
	for i, rel := range paths {
		gt, err := eval.LoadMaskPNG(filepath.Join(base, filepath.FromSlash(rel)))
		if err != nil {
			t.Fatalf("case %s load GT mask[%d]: %v", fc.ID, i, err)
		}
		if gt.Width != w || gt.Height != h {
			t.Fatalf("case %s GT mask[%d] is %dx%d, image is %dx%d", fc.ID, i, gt.Width, gt.Height, w, h)
		}
		gts = append(gts, gt)
	}
	return gts
}

func evaluateMaskEvalFixture(
	t *testing.T,
	ctx context.Context,
	eng *Engine,
	base string,
	fc maskEvalFixtureCase,
	rejectWhole bool,
) (eval.MaskInstanceResult, []MaskMap, *vlm.GenerationResult) {
	t.Helper()
	img, err := decodeMaskEvalImage(filepath.Join(base, filepath.FromSlash(fc.Image)))
	if err != nil {
		t.Fatalf("decode image: %v", err)
	}
	b := img.Bounds()
	gts := loadMaskEvalFixtureMasks(t, base, fc, b.Dx(), b.Dy())
	masks, rawRes, err := runMaskEvalFixtureCase(t, ctx, eng, fc, img, rejectWhole)
	if err != nil {
		t.Fatalf("run case %s: %v", fc.ID, err)
	}
	if rawRes == nil || rawRes.Text == "" {
		t.Fatalf("empty generation result for %s", fc.ID)
	}
	if len(masks) == 0 {
		t.Fatalf("no masks decoded for %s (response=%q)", fc.ID, rawRes.Text)
	}
	preds := make([]*eval.MaskImage, 0, len(masks))
	for i, mask := range masks {
		if mask.Width != b.Dx() || mask.Height != b.Dy() {
			t.Fatalf("mask[%d] is %dx%d, image is %dx%d", i, mask.Width, mask.Height, b.Dx(), b.Dy())
		}
		preds = append(preds, &eval.MaskImage{Width: mask.Width, Height: mask.Height, Probabilities: mask.Probabilities})
	}
	opts := eval.MaskEvalOptions{
		Threshold:         fc.Threshold,
		BoundaryTolerance: fc.BoundaryTolerance,
		MatchThreshold:    fc.MatchThreshold,
	}
	inst, err := eval.EvaluateMaskInstances(preds, gts, opts)
	if err != nil {
		t.Fatalf("EvaluateMaskInstances(%s): %v", fc.ID, err)
	}
	return inst, masks, rawRes
}

func TestRealMaskEvaluationFixtures(t *testing.T) {
	cfg := realWeVisOneConfig(t)
	eng, err := NewWeVisOneEngine(cfg)
	if err != nil {
		t.Fatalf("NewWeVisOneEngine: %v", err)
	}
	defer func() {
		if err := eng.Destroy(); err != nil {
			t.Errorf("Destroy: %v", err)
		}
	}()
	if !eng.MaskDecoderAvailable() {
		t.Fatal("manifest capabilities.mask_decoder is false")
	}
	if info := eng.ExecutionInfo(); info.MaskProvider != "cpu" {
		t.Fatalf("ExecutionInfo.MaskProvider=%q want cpu", info.MaskProvider)
	}
	base := filepath.Join(repoRoot(t), "tools", "vlm_m6", "fixtures", "mask_eval")
	raw, err := os.ReadFile(filepath.Join(base, "manifest.json"))
	if err != nil {
		t.Fatalf("read mask eval manifest: %v", err)
	}
	var fm maskEvalFixtureManifest
	if err := json.Unmarshal(raw, &fm); err != nil {
		t.Fatalf("parse mask eval manifest: %v", err)
	}
	if fm.SchemaVersion != "m6-mask-eval-fixtures-v1" || len(fm.Cases) == 0 {
		t.Fatalf("schema=%q cases=%d", fm.SchemaVersion, len(fm.Cases))
	}
	ctx := context.Background()
	for _, fc := range fm.Cases {
		t.Run(fc.ID, func(t *testing.T) {
			inst, masks, rawRes := evaluateMaskEvalFixture(t, ctx, eng, base, fc, false)
			verified := eng.SupportsTask(fc.Task)
			gts, err := fc.maskPaths()
			if err != nil {
				t.Fatal(err)
			}
			t.Logf("%s verified=%t masks=%d gt_masks=%d matched=%d/%d extra_pred=%d missed_gt=%d response=%q mean_iou=%.4f mean_dice=%.4f mean_boundary_f1=%.4f mean_mae=%.6f",
				fc.ID, verified, len(masks), len(gts), inst.Matched, inst.GTInstances, inst.ExtraPred, inst.MissedGT,
				rawRes.Text, inst.MeanIoU, inst.MeanDice, inst.MeanBoundaryF1, inst.MeanMAE)
			if inst.GTInstances != len(gts) {
				t.Fatalf("GT instances=%d want %d", inst.GTInstances, len(gts))
			}
			if inst.Matched != len(gts) || inst.FP != 0 || inst.FN != 0 {
				t.Fatalf("instance matching not exact: matched=%d/%d extra_pred=%d missed_gt=%d response=%q",
					inst.Matched, len(gts), inst.FP, inst.FN, rawRes.Text)
			}
			if inst.MeanIoU < 0.95 || inst.MeanDice < 0.95 || inst.MeanBoundaryF1 < 0.95 || inst.MeanMAE > 0.02 {
				t.Fatalf("mask quality below threshold: %+v", inst)
			}
		})
	}
}

func TestRealMaskEvalRejectWholeImageBoxesRegression(t *testing.T) {
	cfg := realWeVisOneConfig(t)
	eng, err := NewWeVisOneEngine(cfg)
	if err != nil {
		t.Fatalf("NewWeVisOneEngine: %v", err)
	}
	defer func() {
		if err := eng.Destroy(); err != nil {
			t.Errorf("Destroy: %v", err)
		}
	}()
	base := filepath.Join(repoRoot(t), "tools", "vlm_m6", "fixtures", "mask_eval")
	raw, err := os.ReadFile(filepath.Join(base, "manifest.json"))
	if err != nil {
		t.Fatalf("read mask eval manifest: %v", err)
	}
	var fm maskEvalFixtureManifest
	if err := json.Unmarshal(raw, &fm); err != nil {
		t.Fatalf("parse mask eval manifest: %v", err)
	}
	ctx := context.Background()
	// The opt-in whole-image box guard must not alter normal (non-whole-image)
	// segmentation masks or hidden alignment; default false stays official.
	for _, fc := range fm.Cases {
		if fc.ID != "seg/red_square" {
			continue
		}
		defaultInst, defaultMasks, defaultRaw := evaluateMaskEvalFixture(t, ctx, eng, base, fc, false)
		rejectInst, rejectMasks, rejectRaw := evaluateMaskEvalFixture(t, ctx, eng, base, fc, true)
		t.Logf("rejectWholeImage regression %s: default_masks=%d reject_masks=%d default_matched=%d reject_matched=%d default_mean_iou=%.4f reject_mean_iou=%.4f",
			fc.ID, len(defaultMasks), len(rejectMasks), defaultInst.Matched, rejectInst.Matched, defaultInst.MeanIoU, rejectInst.MeanIoU)
		if len(defaultMasks) != len(rejectMasks) || defaultInst.Matched != rejectInst.Matched {
			t.Fatalf("RejectWholeImageBoxes altered valid masks: default=%d/%d reject=%d/%d responses=%q / %q",
				len(defaultMasks), defaultInst.Matched, len(rejectMasks), rejectInst.Matched, defaultRaw.Text, rejectRaw.Text)
		}
		if rejectInst.Matched == 0 || rejectInst.FP != 0 || rejectInst.FN != 0 {
			t.Fatalf("RejectWholeImageBoxes pairing mismatch: %+v response=%q", rejectInst, rejectRaw.Text)
		}
		if rejectInst.MeanIoU < 0.95 || rejectInst.MeanBoundaryF1 < 0.95 || rejectInst.MeanMAE > 0.02 {
			t.Fatalf("RejectWholeImageBoxes degraded mask quality: %+v", rejectInst)
		}
		return
	}
	t.Fatal("fixture seg/red_square not found")
}

func decodeMaskEvalImage(path string) (image.Image, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer func() { _ = f.Close() }()
	img, _, err := image.Decode(f)
	return img, err
}
