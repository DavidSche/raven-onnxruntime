package vlm_test

import (
	"archive/zip"
	"bytes"
	"context"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/DavidSche/raven-onnxruntime/vision/vlm"
)

func loadAllGoldenNPZ(t *testing.T, path string) map[string]goldenArray {
	t.Helper()
	zr, err := zip.OpenReader(path)
	if err != nil {
		t.Fatalf("open golden npz %s: %v", path, err)
	}
	defer func() { _ = zr.Close() }()
	out := make(map[string]goldenArray, len(zr.File))
	for _, f := range zr.File {
		if !strings.HasSuffix(f.Name, ".npy") {
			continue
		}
		rc, err := f.Open()
		if err != nil {
			t.Fatalf("open %s in %s: %v", f.Name, path, err)
		}
		var buf bytes.Buffer
		if _, err := buf.ReadFrom(rc); err != nil {
			_ = rc.Close()
			t.Fatalf("read %s in %s: %v", f.Name, path, err)
		}
		_ = rc.Close()
		name := strings.TrimSuffix(f.Name, ".npy")
		out[name] = parseNPYFloat32(t, name, buf.Bytes())
	}
	return out
}

func maskGoldenDir(t *testing.T) string {
	t.Helper()
	var candidates []string
	if d := os.Getenv("RAVEN_VLM_M6_GOLDEN_DIR"); d != "" {
		if !filepath.IsAbs(d) {
			if abs, err := filepath.Abs(d); err == nil {
				d = abs
			}
		}
		candidates = append(candidates, d)
	}
	candidates = append(candidates,
		filepath.Join(repoRoot(t), "..", "_vlm_m6", "golden"),
		filepath.Join(repoRoot(t), "tools", "vlm_m6", "fixtures"),
	)
	for _, d := range candidates {
		if _, err := os.Stat(filepath.Join(d, "mask_decoder_single_obj.npz")); err == nil {
			return d
		}
	}
	t.Skipf("M6 mask decoder golden inputs not found (searched %v)", candidates)
	return ""
}

func premergeFromGolden(t *testing.T, arrays map[string]goldenArray) []vlm.VisionFeatureMap {
	t.Helper()
	feats := make([]vlm.VisionFeatureMap, 4)
	for k := range feats {
		name := "premerge_features_" + string(rune('0'+k))
		arr, ok := arrays[name]
		if !ok {
			t.Fatalf("golden missing %s", name)
		}
		if len(arr.Shape) != 4 || arr.Shape[0] != 1 {
			t.Fatalf("%s shape=%v want [1,C,H,W]", name, arr.Shape)
		}
		feats[k] = vlm.VisionFeatureMap{
			Channels: arr.Shape[1],
			Height:   arr.Shape[2],
			Width:    arr.Shape[3],
			Data:     arr.Data,
		}
	}
	return feats
}

func TestRealMaskDecoderGoldenParity(t *testing.T) {
	cfg := realModelConfig(t)
	goldenDir := maskGoldenDir(t)
	if os.Getenv("RAVEN_VLM_SKIP_MASK_GOLDEN") == "1" {
		t.Skip("RAVEN_VLM_SKIP_MASK_GOLDEN=1")
	}
	inputs := loadAllGoldenNPZ(t, filepath.Join(goldenDir, "mask_decoder_single_obj.npz"))
	expectedPath := filepath.Join(repoRoot(t), "tools", "vlm_m6", "fixtures", "mask_decoder_single_expected.npz")
	expected := loadAllGoldenNPZ(t, expectedPath)

	engine, err := vlm.New(cfg)
	if err != nil {
		t.Fatalf("vlm.New: %v", err)
	}
	defer func() {
		if err := engine.Destroy(); err != nil {
			t.Errorf("Destroy: %v", err)
		}
	}()
	if !engine.MaskDecoderAvailable() {
		t.Fatal("MaskDecoderAvailable()=false, want true for contract 3 manifest")
	}
	wantProvider := cfg.MaskDecodeProvider
	if wantProvider == "" {
		wantProvider = vlm.MaskDecodeProviderCPU
	}
	info := engine.ExecutionInfo()
	if info.MaskProvider != wantProvider {
		t.Fatalf("ExecutionInfo.MaskProvider=%q want %q", info.MaskProvider, wantProvider)
	}
	wantChunk := cfg.MaskDecodeChunkSize
	if wantChunk <= 0 {
		wantChunk = vlm.DefaultMaskDecodeChunkSize
	}
	if info.MaskDecodeChunkSize != wantChunk {
		t.Fatalf("ExecutionInfo.MaskDecodeChunkSize=%d want %d", info.MaskDecodeChunkSize, wantChunk)
	}
	parityTolerance := 2e-3
	if wantProvider == vlm.MaskDecodeProviderCUDA {
		// Explicit documented CUDA opt-in tolerance (manifest M6 threshold
		// prob_max_abs_max=0.005). The default CPU path keeps 2e-3 unchanged.
		parityTolerance = 5e-3
		t.Logf("CUDA mask decoder opt-in: using manifest M6 probability tolerance %.3g", parityTolerance)
	}
	mi := engine.ModelInfo()
	if !mi.MaskDecoder || mi.MaskCNNImageSize != 1024 || !sameInts(mi.MaskVisionFeatureLayers, []int{5, 11, 17, 23}) {
		t.Fatalf("ModelInfo mask fields=%+v", mi)
	}
	img := loadFixtureImage(t, "images/square_1to1_1obj.png")
	if b := img.Bounds(); b.Dx() != 384 || b.Dy() != 384 {
		t.Fatalf("fixture image size=%dx%d want 384x384", b.Dx(), b.Dy())
	}
	boxArr := inputs["boxes"]
	if len(boxArr.Shape) != 2 || boxArr.Shape[0] != 1 || boxArr.Shape[1] != 4 {
		t.Fatalf("boxes shape=%v want [1,4]", boxArr.Shape)
	}
	tSeg := inputs["t_seg"]
	if len(tSeg.Shape) != 2 || tSeg.Shape[0] != 1 {
		t.Fatalf("t_seg shape=%v want [1,2048]", tSeg.Shape)
	}
	boxes := [][4]float64{{float64(boxArr.Data[0]), float64(boxArr.Data[1]), float64(boxArr.Data[2]), float64(boxArr.Data[3])}}
	hiddens := []vlm.ObjectHidden{{TokenIndex: 0, Hidden: append([]float32(nil), tSeg.Data...)}}

	start := time.Now()
	masks, err := engine.DecodeMasks(context.Background(), vlm.MaskDecodeInput{
		Image:            img,
		Boxes:            boxes,
		ObjectHiddens:    hiddens,
		PremergeFeatures: premergeFromGolden(t, inputs),
	})
	if err != nil {
		t.Fatalf("DecodeMasks: %v", err)
	}
	t.Logf("mask decoder single-object duration=%s", time.Since(start))
	if len(masks) != 1 {
		t.Fatalf("masks=%d want 1", len(masks))
	}
	m := masks[0]
	if m.Width != 384 || m.Height != 384 || m.Box != boxes[0] {
		t.Fatalf("mask metadata=%+v", m)
	}
	exp := expected["probabilities"]
	if len(exp.Shape) != 3 || exp.Shape[0] != 1 || exp.Shape[1] != 384 || exp.Shape[2] != 384 {
		t.Fatalf("expected probabilities shape=%v", exp.Shape)
	}
	if len(m.Probabilities) != len(exp.Data) {
		t.Fatalf("probabilities length=%d want %d", len(m.Probabilities), len(exp.Data))
	}
	var maxAbs, sumAbs, inter, union float64
	var gtPos, predPos int
	for i, p := range m.Probabilities {
		if math.IsNaN(float64(p)) || math.IsInf(float64(p), 0) || p < 0 || p > 1 {
			t.Fatalf("probability[%d]=%g out of [0,1]", i, p)
		}
		pf := float64(p)
		ef := float64(exp.Data[i])
		d := math.Abs(pf - ef)
		if d > maxAbs {
			maxAbs = d
		}
		sumAbs += d
		if ef > 0.5 {
			gtPos++
		}
		if p > 0.5 {
			predPos++
		}
		if p > 0.5 && ef > 0.5 {
			inter++
		}
		if p > 0.5 || ef > 0.5 {
			union++
		}
	}
	if union == 0 {
		t.Fatalf("empty mask union (gtPos=%d predPos=%d)", gtPos, predPos)
	}
	iou := inter / union
	meanAbs := sumAbs / float64(len(m.Probabilities))
	t.Logf("mask decoder single-object parity: max_abs=%.3g mean_abs=%.3g iou@0.5=%.6f gt_pos=%d pred_pos=%d", maxAbs, meanAbs, iou, gtPos, predPos)
	if maxAbs > parityTolerance {
		t.Fatalf("probability max_abs=%.3g exceeds %.3g after resizing", maxAbs, parityTolerance)
	}
	if iou < 0.999 {
		t.Fatalf("probability IoU@0.5=%.6f below 0.999", iou)
	}

	// Multi-object batch path (Q=3): verifies batch shapes and that each
	// mask is finite and in [0,1] when boxes/hiddens are paired by index.
	multiPath := filepath.Join(goldenDir, "mask_decoder_multi_3obj.npz")
	if _, err := os.Stat(multiPath); err == nil {
		multi := loadAllGoldenNPZ(t, multiPath)
		mb := multi["boxes"]
		mh := multi["t_seg"]
		if len(mb.Shape) != 2 || mb.Shape[0] != 3 || mb.Shape[1] != 4 {
			t.Fatalf("multi boxes shape=%v want [3,4]", mb.Shape)
		}
		if len(mh.Shape) != 2 || mh.Shape[0] != 3 {
			t.Fatalf("multi t_seg shape=%v want [3,2048]", mh.Shape)
		}
		q := mb.Shape[0]
		multiBoxes := make([][4]float64, q)
		for i := 0; i < q; i++ {
			for j := 0; j < 4; j++ {
				multiBoxes[i][j] = float64(mb.Data[i*4+j])
			}
		}
		multiHiddens := make([]vlm.ObjectHidden, q)
		hs := mh.Shape[1]
		for i := 0; i < q; i++ {
			multiHiddens[i] = vlm.ObjectHidden{TokenIndex: i, Hidden: append([]float32(nil), mh.Data[i*hs:(i+1)*hs]...)}
		}
		start := time.Now()
		mm, err := engine.DecodeMasks(context.Background(), vlm.MaskDecodeInput{
			Image:            img,
			Boxes:            multiBoxes,
			ObjectHiddens:    multiHiddens,
			PremergeFeatures: premergeFromGolden(t, multi),
		})
		if err != nil {
			t.Fatalf("DecodeMasks multi: %v", err)
		}
		t.Logf("mask decoder multi-object Q=%d duration=%s", q, time.Since(start))
		if len(mm) != q {
			t.Fatalf("multi masks=%d want %d", len(mm), q)
		}
		for i, mask := range mm {
			if mask.Width != 384 || mask.Height != 384 || len(mask.Probabilities) != 384*384 || mask.Box != multiBoxes[i] {
				t.Fatalf("multi mask[%d] metadata invalid", i)
			}
			var above int
			for j, p := range mask.Probabilities {
				if math.IsNaN(float64(p)) || math.IsInf(float64(p), 0) || p < 0 || p > 1 {
					t.Fatalf("multi mask[%d] probability[%d]=%g invalid", i, j, p)
				}
				if p > 0.5 {
					above++
				}
			}
			if above == 0 {
				t.Fatalf("multi mask[%d] has no probability > 0.5", i)
			}
		}
	}
}

// TestRealMaskDecoderChunkedParity verifies that splitting a multi-object
// decode across bounded mask_decoder chunks matches running each chunk
// independently (same query slices, metadata, order and probabilities within
// tolerance). The mask decoder transformer self-attends across Q, so a chunked
// Q=3 decode intentionally differs from the historical all-Q single run; that
// difference is logged and documents the bounded-memory semantics shared with
// the official engine's decoder_batch_size loop. Run with
// RAVEN_VLM_MASK_CHUNK_PARITY=1 and optionally RAVEN_VLM_MASK_THREADS=N.
func TestRealMaskDecoderChunkedParity(t *testing.T) {
	if os.Getenv("RAVEN_VLM_MASK_CHUNK_PARITY") != "1" {
		t.Skip("set RAVEN_VLM_MASK_CHUNK_PARITY=1 to run chunked mask decoder parity")
	}
	cfg := realModelConfig(t)
	goldenDir := maskGoldenDir(t)
	img := loadFixtureImage(t, "images/square_1to1_1obj.png")
	multi := loadAllGoldenNPZ(t, filepath.Join(goldenDir, "mask_decoder_multi_3obj.npz"))
	mb := multi["boxes"]
	mh := multi["t_seg"]
	q := mb.Shape[0]
	boxes := make([][4]float64, q)
	for i := 0; i < q; i++ {
		for j := 0; j < 4; j++ {
			boxes[i][j] = float64(mb.Data[i*4+j])
		}
	}
	hiddens := make([]vlm.ObjectHidden, q)
	hs := mh.Shape[1]
	for i := 0; i < q; i++ {
		hiddens[i] = vlm.ObjectHidden{TokenIndex: i, Hidden: append([]float32(nil), mh.Data[i*hs:(i+1)*hs]...)}
	}
	premerge := premergeFromGolden(t, multi)
	run := func(name string, c vlm.Config, in vlm.MaskDecodeInput) ([]vlm.MaskMap, time.Duration) {
		t.Helper()
		engine, err := vlm.New(c)
		if err != nil {
			t.Fatalf("%s vlm.New: %v", name, err)
		}
		start := time.Now()
		masks, err := engine.DecodeMasks(context.Background(), in)
		elapsed := time.Since(start)
		destroyErr := engine.Destroy()
		if err != nil {
			t.Fatalf("%s DecodeMasks: %v", name, err)
		}
		if destroyErr != nil {
			t.Fatalf("%s Destroy: %v", name, destroyErr)
		}
		t.Logf("mask decoder %s Q=%d chunk=%d threads=%d duration=%s", name, len(in.Boxes), c.MaskDecodeChunkSize, c.MaskDecodeThreads, elapsed)
		return masks, elapsed
	}
	compare := func(name string, got, want []vlm.MaskMap) float64 {
		t.Helper()
		if len(got) != len(want) {
			t.Fatalf("%s masks=%d want=%d", name, len(got), len(want))
		}
		var maxAbs float64
		for i := range want {
			if got[i].Width != want[i].Width || got[i].Height != want[i].Height || got[i].Box != want[i].Box {
				t.Fatalf("%s mask[%d] metadata=%+v want=%+v", name, i, got[i], want[i])
			}
			if len(got[i].Probabilities) != len(want[i].Probabilities) {
				t.Fatalf("%s mask[%d] len=%d want=%d", name, i, len(got[i].Probabilities), len(want[i].Probabilities))
			}
			for j, p := range got[i].Probabilities {
				d := math.Abs(float64(p - want[i].Probabilities[j]))
				if d > maxAbs {
					maxAbs = d
				}
			}
		}
		t.Logf("mask decoder %s: max_abs=%.3g", name, maxAbs)
		return maxAbs
	}
	baseIn := vlm.MaskDecodeInput{Image: img, Boxes: boxes, ObjectHiddens: hiddens, PremergeFeatures: premerge}
	full, _ := run("full", cfg, baseIn)
	chunkCfg := cfg
	chunkCfg.MaskDecodeChunkSize = 2
	chunked, _ := run("chunked", chunkCfg, baseIn)
	logBatchContext := compare("full_vs_chunked_batch_context", chunked, full)
	_ = logBatchContext // expected non-zero: self-attention over queries sees fewer peers inside a chunk
	part0 := vlm.MaskDecodeInput{Image: img, Boxes: boxes[:2], ObjectHiddens: hiddens[:2], PremergeFeatures: premerge}
	part1 := vlm.MaskDecodeInput{Image: img, Boxes: boxes[2:], ObjectHiddens: hiddens[2:], PremergeFeatures: premerge}
	m0, _ := run("part0", cfg, part0)
	m1, _ := run("part1", cfg, part1)
	independent := append(append([]vlm.MaskMap(nil), m0...), m1...)
	maxAbs := compare("chunked_vs_independent_chunks", chunked, independent)
	if maxAbs > 2e-3 {
		t.Fatalf("chunked probability max_abs=%.3g exceeds 2e-3 vs independent chunks", maxAbs)
	}
}

// TestRealMaskDecoderHighQChunkBoundary exercises multiple chunk boundaries on
// a synthetic Q=9 batch built by cycling the golden Q=3 objects. It verifies
// that a response above the old 8-query cap decodes into ordered finite masks
// when the library chunk limit is 8. Gated because CPU mask decoding takes
// about one minute even with threads enabled.
func TestRealMaskDecoderHighQChunkBoundary(t *testing.T) {
	if os.Getenv("RAVEN_VLM_MASK_CHUNK_PARITY") != "1" {
		t.Skip("set RAVEN_VLM_MASK_CHUNK_PARITY=1 to run high-Q chunk boundary test")
	}
	cfg := realModelConfig(t)
	cfg.MaskDecodeChunkSize = 8
	goldenDir := maskGoldenDir(t)
	img := loadFixtureImage(t, "images/square_1to1_1obj.png")
	multi := loadAllGoldenNPZ(t, filepath.Join(goldenDir, "mask_decoder_multi_3obj.npz"))
	mb := multi["boxes"]
	mh := multi["t_seg"]
	baseQ := mb.Shape[0]
	const q = 9
	boxes := make([][4]float64, q)
	for i := 0; i < q; i++ {
		src := i % baseQ
		for j := 0; j < 4; j++ {
			boxes[i][j] = float64(mb.Data[src*4+j])
		}
	}
	hiddens := make([]vlm.ObjectHidden, q)
	hs := mh.Shape[1]
	for i := 0; i < q; i++ {
		src := i % baseQ
		hiddens[i] = vlm.ObjectHidden{TokenIndex: i, Hidden: append([]float32(nil), mh.Data[src*hs:(src+1)*hs]...)}
	}
	engine, err := vlm.New(cfg)
	if err != nil {
		t.Fatalf("vlm.New: %v", err)
	}
	start := time.Now()
	masks, err := engine.DecodeMasks(context.Background(), vlm.MaskDecodeInput{
		Image:            img,
		Boxes:            boxes,
		ObjectHiddens:    hiddens,
		PremergeFeatures: premergeFromGolden(t, multi),
	})
	elapsed := time.Since(start)
	destroyErr := engine.Destroy()
	if err != nil {
		t.Fatalf("DecodeMasks Q=%d: %v", q, err)
	}
	if destroyErr != nil {
		t.Fatalf("Destroy: %v", destroyErr)
	}
	t.Logf("mask decoder high-Q Q=%d chunk=%d threads=%d duration=%s", q, cfg.MaskDecodeChunkSize, cfg.MaskDecodeThreads, elapsed)
	if len(masks) != q {
		t.Fatalf("masks=%d want %d", len(masks), q)
	}
	for i, m := range masks {
		if m.Width != 384 || m.Height != 384 || len(m.Probabilities) != 384*384 || m.Box != boxes[i] {
			t.Fatalf("mask[%d] metadata=%+v box=%v want box=%v", i, m, m.Box, boxes[i])
		}
		var finite, above int
		for _, p := range m.Probabilities {
			if math.IsNaN(float64(p)) || math.IsInf(float64(p), 0) || p < 0 || p > 1 {
				t.Fatalf("mask[%d] non-finite/out-of-range probability %g", i, p)
			}
			finite++
			if p > 0.5 {
				above++
			}
		}
		if finite != 384*384 || above == 0 {
			t.Fatalf("mask[%d] finite=%d above=%d invalid", i, finite, above)
		}
	}
}
