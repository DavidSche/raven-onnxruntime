package main

import (
	"context"
	"encoding/json"
	"image"
	_ "image/jpeg"
	"image/png"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/DavidSche/raven-onnxruntime/vision/vlm"
	"github.com/DavidSche/raven-onnxruntime/vision/vlm/eval"
)

func repoRoot(t *testing.T) string {
	t.Helper()
	wd, err := os.Getwd()
	if err != nil {
		t.Fatal(err)
	}
	dir := wd
	for {
		if _, err := os.Stat(filepath.Join(dir, "go.mod")); err == nil {
			return dir
		}
		parent := filepath.Dir(dir)
		if parent == dir {
			t.Fatalf("go.mod not found above %s", wd)
		}
		dir = parent
	}
}

func TestFixtureManifestFilesAndMasks(t *testing.T) {
	root := repoRoot(t)
	manifestPath := filepath.Join(root, "tools", "vlm_m6", "fixtures", "mask_eval", "manifest.json")
	raw, err := os.ReadFile(manifestPath)
	if err != nil {
		t.Fatalf("read fixture manifest: %v", err)
	}
	var fm fixtureManifest
	if err := json.Unmarshal(raw, &fm); err != nil {
		t.Fatalf("parse fixture manifest: %v", err)
	}
	if fm.SchemaVersion != "m6-mask-eval-fixtures-v1" || len(fm.Cases) != 6 {
		t.Fatalf("manifest schema=%q cases=%d", fm.SchemaVersion, len(fm.Cases))
	}
	base := filepath.Dir(manifestPath)
	seen := map[string]bool{}
	tasks := map[string]int{}
	multiCases := 0
	for _, fc := range fm.Cases {
		if fc.ID == "" || seen[fc.ID] {
			t.Fatalf("empty or duplicate case id %q", fc.ID)
		}
		seen[fc.ID] = true
		tasks[fc.Task]++
		if fc.Task != "segmentation" && fc.Task != "matting" {
			t.Fatalf("case %s unexpected task %q", fc.ID, fc.Task)
		}
		if fc.Query == "" || fc.Image == "" {
			t.Fatalf("case %s missing query/image", fc.ID)
		}
		maskPaths, err := fc.maskPaths()
		if err != nil {
			t.Fatalf("case %s maskPaths: %v", fc.ID, err)
		}
		if len(maskPaths) > 1 {
			multiCases++
		}
		imgPath := filepath.Join(base, filepath.FromSlash(fc.Image))
		f, err := os.Open(imgPath)
		if err != nil {
			t.Fatalf("case %s open image: %v", fc.ID, err)
		}
		img, _, err := image.Decode(f)
		_ = f.Close()
		if err != nil {
			t.Fatalf("case %s decode image: %v", fc.ID, err)
		}
		b := img.Bounds()
		fgCounts := make([]int, 0, len(maskPaths))
		for mi, rel := range maskPaths {
			mask, err := eval.LoadMaskPNG(filepath.Join(base, filepath.FromSlash(rel)))
			if err != nil {
				t.Fatalf("case %s load mask[%d]: %v", fc.ID, mi, err)
			}
			if b.Dx() != mask.Width || b.Dy() != mask.Height {
				t.Fatalf("case %s image %dx%d != mask[%d] %dx%d", fc.ID, b.Dx(), b.Dy(), mi, mask.Width, mask.Height)
			}
			nonzero := 0
			for _, v := range mask.Probabilities {
				if math.IsNaN(float64(v)) || v < 0 || v > 1 {
					t.Fatalf("case %s mask[%d] probability %g invalid", fc.ID, mi, v)
				}
				if v >= 0.5 {
					nonzero++
				}
			}
			if nonzero == 0 || nonzero == len(mask.Probabilities) {
				t.Fatalf("case %s mask[%d] foreground=%d/%d should be partial", fc.ID, mi, nonzero, len(mask.Probabilities))
			}
			fgCounts = append(fgCounts, nonzero)
		}
		if len(fgCounts) > 1 {
			// Multi-instance GT masks must be disjoint per instance so optimal
			// matching has a unique target.
			seenPix := map[[2]int]bool{}
			for mi, rel := range maskPaths {
				mask, err := eval.LoadMaskPNG(filepath.Join(base, filepath.FromSlash(rel)))
				if err != nil {
					t.Fatalf("case %s reload mask[%d]: %v", fc.ID, mi, err)
				}
				for y := 0; y < mask.Height; y++ {
					for x := 0; x < mask.Width; x++ {
						if mask.Probabilities[y*mask.Width+x] < 0.5 {
							continue
						}
						p := [2]int{x, y}
						if seenPix[p] {
							t.Fatalf("case %s GT masks overlap at %v", fc.ID, p)
						}
						seenPix[p] = true
					}
				}
			}
		}
	}
	if tasks["segmentation"] != 3 || tasks["matting"] != 3 || multiCases != 2 {
		t.Fatalf("task counts=%v multi=%d want 3 segmentation + 3 matting + 2 multi", tasks, multiCases)
	}
}

func TestSaveMaskPNGRoundTrip(t *testing.T) {
	dir := t.TempDir()
	m := vlm.MaskMap{
		Width: 3, Height: 2,
		Probabilities: []float32{0, 0.25, 0.5, 0.75, 1, 0.1},
	}
	rel, err := saveMaskPNG(dir, "seg/red square", m)
	if err != nil {
		t.Fatalf("saveMaskPNG: %v", err)
	}
	if rel != "mask_eval_masks/seg_red_square.png" && !strings.HasSuffix(rel, "seg_red_square.png") {
		t.Fatalf("saved rel=%q", rel)
	}
	path := filepath.Join(dir, "seg_red_square.png")
	f, err := os.Open(path)
	if err != nil {
		t.Fatalf("open saved mask: %v", err)
	}
	img, err := png.Decode(f)
	_ = f.Close()
	if err != nil {
		t.Fatalf("decode saved mask: %v", err)
	}
	got, err := eval.MaskFromImage(img)
	if err != nil {
		t.Fatalf("MaskFromImage: %v", err)
	}
	want := []float32{0, 0.25, 0.5, 0.75, 1, 0.1}
	for i := range want {
		if math.Abs(float64(got.Probabilities[i]-want[i])) > 0.01 {
			t.Fatalf("pixel %d got %.4f want %.4f", i, got.Probabilities[i], want[i])
		}
	}
	if _, err := saveMaskPNG(dir, "bad", vlm.MaskMap{Width: 2, Height: 2, Probabilities: []float32{1}}); err == nil {
		t.Fatal("saveMaskPNG length mismatch succeeded")
	}
}

func TestNormalizeOptionsAndTaskValidation(t *testing.T) {
	o, err := normalizeOptions(eval.MaskEvalOptions{})
	if err != nil {
		t.Fatalf("default options: %v", err)
	}
	if o.Threshold != eval.DefaultMaskThreshold || o.BoundaryTolerance != eval.DefaultMaskBoundaryTolerance || o.MatchThreshold != eval.DefaultMaskMatchThreshold {
		t.Fatalf("normalized defaults=%+v", o)
	}
	for _, bad := range []eval.MaskEvalOptions{
		{Threshold: -0.1},
		{Threshold: 1.1},
		{Threshold: math.NaN()},
		{BoundaryTolerance: -1},
		{MatchThreshold: -0.1},
		{MatchThreshold: 1.1},
		{MatchThreshold: math.NaN()},
		{MatchThreshold: math.Inf(1)},
	} {
		if _, err := normalizeOptions(bad); err == nil {
			t.Fatalf("normalizeOptions(%+v) succeeded", bad)
		}
	}
	img := image.NewRGBA(image.Rect(0, 0, 4, 4))
	if _, _, err := runCase(context.Background(), nil, "detection", "red", img, 8, false); err == nil || !strings.Contains(err.Error(), "segmentation or matting") {
		t.Fatalf("unknown task err=%v", err)
	}
}

func TestFixtureMaskPathsValidation(t *testing.T) {
	if paths, err := (fixtureCase{ID: "one", Mask: "m.png"}).maskPaths(); err != nil || len(paths) != 1 || paths[0] != "m.png" {
		t.Fatalf("single mask paths=%v err=%v", paths, err)
	}
	if paths, err := (fixtureCase{ID: "two", Masks: []string{"a.png", "b.png"}}).maskPaths(); err != nil || len(paths) != 2 {
		t.Fatalf("multi mask paths=%v err=%v", paths, err)
	}
	for _, bad := range []fixtureCase{
		{ID: "missing"},
		{ID: "both", Mask: "a.png", Masks: []string{"b.png"}},
		{ID: "empty-item", Masks: []string{"a.png", " "}},
	} {
		if _, err := bad.maskPaths(); err == nil {
			t.Fatalf("%+v maskPaths succeeded", bad)
		}
	}
}

func TestInstancePassSemantics(t *testing.T) {
	if ok, reason := instancePass(nil); ok || reason == "" {
		t.Fatalf("nil instance pass=%v reason=%q", ok, reason)
	}
	if ok, _ := instancePass(&eval.MaskInstanceResult{}); !ok {
		t.Fatal("empty/empty instance result should pass")
	}
	good := &eval.MaskInstanceResult{PredInstances: 2, GTInstances: 2, Matched: 2, TP: 2,
		Precision: 1, Recall: 1, F1: 1, MeanIoU: 0.99, MeanDice: 0.995, MeanBoundaryF1: 1, MeanMAE: 0.001}
	if ok, reason := instancePass(good); !ok || !strings.Contains(reason, "matched=2/2") {
		t.Fatalf("good pass=%v reason=%q", ok, reason)
	}
	missed := *good
	missed.Matched, missed.TP, missed.FN = 1, 1, 1
	if ok, reason := instancePass(&missed); ok || !strings.Contains(reason, "missed_gt=1") {
		t.Fatalf("missed pass=%v reason=%q", ok, reason)
	}
	extra := *good
	extra.PredInstances, extra.FP = 3, 1
	if ok, reason := instancePass(&extra); ok || !strings.Contains(reason, "extra_pred=1") {
		t.Fatalf("extra pass=%v reason=%q", ok, reason)
	}
	low := *good
	low.MeanIoU = 0.4
	if ok, _ := instancePass(&low); ok {
		t.Fatal("low mean IoU passed")
	}
}
