package vlm

import (
	"context"
	"encoding/json"
	"errors"
	"image"
	"math"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"

	"github.com/DavidSche/raven-onnxruntime/ort"
	"github.com/DavidSche/raven-onnxruntime/vision/vlm/imageproc"
)

func validMaskManifest() manifestFile {
	var m manifestFile
	m.VLM.Capabilities.MaskDecoder = true
	m.VLM.Capabilities.ObjectHiddenPreNorm = true
	m.VLM.Text.HiddenSize = 8
	m.VLM.Text.VocabSize = 160000
	m.VLM.Text.ObjTokenID = 152678
	m.VLM.Vision.HiddenSize = 4
	m.VLM.Vision.Depth = 24
	m.VLM.Vision.MergeSize = 2
	m.VLM.Vision.PremergeFeatureLayers = []int{5, 11, 17, 23}
	m.VLM.MaskDecoder = maskDecoderManifest{
		Graph:               "fp32/mask_decoder.onnx",
		Blob:                "fp32/mask_decoder.onnx.data",
		Precision:           "fp32",
		WeightsSHA256:       strings.Repeat("a", 64),
		SegTokenID:          152678,
		SpatialMergeSize:    2,
		CNNImageSize:        1024,
		VisionFeatureLayers: []int{5, 11, 17, 23},
		HiddenDim:           192,
		MaskFeatureDim:      64,
		NumFourierFreqs:     32,
		ThresholdVersion:    "m6-mask-decoder-fp32-v2",
		ValidationReport:    "validation-report-fp32-mask-decoder.json",
		ExportRecord:        "export_record_mask_decoder.json",
	}
	m.SubModels = map[string]string{"mask_decoder": "fp32/mask_decoder.onnx"}
	return m
}

func TestValidateMaskDecoderManifest(t *testing.T) {
	m := validMaskManifest()
	if err := validateMaskDecoderManifest(&m); err != nil {
		t.Fatalf("valid mask manifest rejected: %v", err)
	}
	// capabilities.mask_decoder=false skips mask section validation entirely.
	off := validMaskManifest()
	off.VLM.Capabilities.MaskDecoder = false
	off.VLM.MaskDecoder = maskDecoderManifest{}
	if err := validateMaskDecoderManifest(&off); err != nil {
		t.Fatalf("disabled mask decoder rejected: %v", err)
	}
	cases := []struct {
		name string
		mod  func(*manifestFile)
		want string
	}{
		{"empty_graph", func(m *manifestFile) { m.VLM.MaskDecoder.Graph = "" }, "mask_decoder.graph is empty"},
		{"absolute_graph", func(m *manifestFile) { m.VLM.MaskDecoder.Graph = "/abs/mask.onnx" }, "must be relative"},
		{"wrong_precision", func(m *manifestFile) { m.VLM.MaskDecoder.Precision = "fp16" }, "unsupported mask_decoder precision"},
		{"bad_weights_hash", func(m *manifestFile) { m.VLM.MaskDecoder.WeightsSHA256 = "zz" }, "64-char hex digest"},
		{"seg_token_mismatch", func(m *manifestFile) { m.VLM.MaskDecoder.SegTokenID = 152679 }, "seg_token_id"},
		{"seg_token_outside_vocab", func(m *manifestFile) { m.VLM.MaskDecoder.SegTokenID = 160000 }, "seg_token_id"},
		{"merge_mismatch", func(m *manifestFile) { m.VLM.MaskDecoder.SpatialMergeSize = 4 }, "spatial_merge_size"},
		{"zero_cnn_size", func(m *manifestFile) { m.VLM.MaskDecoder.CNNImageSize = 0 }, "cnn_image_size"},
		{"three_layers", func(m *manifestFile) { m.VLM.MaskDecoder.VisionFeatureLayers = []int{5, 11, 17} }, "4 entries"},
		{"premerge_layers_count", func(m *manifestFile) { m.VLM.Vision.PremergeFeatureLayers = nil }, "premerge_feature_layers"},
		{"premerge_layers_mismatch", func(m *manifestFile) { m.VLM.Vision.PremergeFeatureLayers = []int{5, 11, 17, 22} }, "disagrees"},
		{"layer_out_of_depth", func(m *manifestFile) {
			m.VLM.MaskDecoder.VisionFeatureLayers = []int{5, 11, 17, 24}
			m.VLM.Vision.PremergeFeatureLayers = []int{5, 11, 17, 24}
		}, "outside vision depth"},
		{"bad_hidden_dim", func(m *manifestFile) { m.VLM.MaskDecoder.HiddenDim = 0 }, "invalid mask_decoder dimensions"},
		{"bad_mask_feature_dim", func(m *manifestFile) { m.VLM.MaskDecoder.MaskFeatureDim = -1 }, "invalid mask_decoder dimensions"},
		{"bad_fourier", func(m *manifestFile) { m.VLM.MaskDecoder.NumFourierFreqs = 0 }, "invalid mask_decoder dimensions"},
		{"arena_enabled", func(m *manifestFile) { m.VLM.MaskDecoder.CPUMemArena = true }, "cpu_mem_arena"},
		{"mem_pattern_enabled", func(m *manifestFile) { m.VLM.MaskDecoder.CPUMemPattern = true }, "cpu_mem_pattern"},
		{"empty_threshold_version", func(m *manifestFile) { m.VLM.MaskDecoder.ThresholdVersion = " " }, "threshold_version is empty"},
		{"bad_validation_report", func(m *manifestFile) { m.VLM.MaskDecoder.ValidationReport = "../x.json" }, "escapes"},
		{"bad_export_record", func(m *manifestFile) { m.VLM.MaskDecoder.ExportRecord = "/abs.json" }, "must be relative"},
		{"submodel_mismatch", func(m *manifestFile) { m.SubModels["mask_decoder"] = "fp32/other.onnx" }, "disagrees"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			m := validMaskManifest()
			tc.mod(&m)
			err := validateMaskDecoderManifest(&m)
			if err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("error=%v want substring %q", err, tc.want)
			}
		})
	}
}

func validMaskDecodeManifest() *validatedManifest {
	raw := validMaskManifest()
	raw.VLM.Text.HiddenSize = 4
	raw.VLM.Vision.HiddenSize = 4
	raw.VLM.ImageProcessor = imageProcManifest{}
	return &validatedManifest{
		Raw:            &raw,
		HasMaskDecoder: true,
		ImageConfig: imageproc.Config{
			MinPixels:         1024,
			MaxPixels:         100000,
			PatchSize:         16,
			MergeSize:         2,
			TemporalPatchSize: 2,
			SmartResizeFactor: 32,
			RescaleFactor:     0.00392156862745098,
			ImageMean:         [3]float64{0.5, 0.5, 0.5},
			ImageStd:          [3]float64{0.5, 0.5, 0.5},
		},
	}
}

func validMaskDecodeInput() MaskDecodeInput {
	feats := make([]VisionFeatureMap, 4)
	for k := range feats {
		feats[k] = VisionFeatureMap{Channels: 4, Height: 2, Width: 2, Data: []float32{0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6}}
	}
	return MaskDecodeInput{
		Image:            image.NewRGBA(image.Rect(0, 0, 32, 32)),
		Boxes:            [][4]float64{{0, 0, 0.5, 0.5}},
		ObjectHiddens:    []ObjectHidden{{TokenIndex: 10, Hidden: []float32{1, 2, 3, 4}}},
		PremergeFeatures: feats,
	}
}

func TestValidateMaskDecodeInput(t *testing.T) {
	m := validMaskDecodeManifest()
	in := validMaskDecodeInput()
	w, h, err := validateMaskDecodeInput(m, in)
	if err != nil || w != 32 || h != 32 {
		t.Fatalf("valid input: w=%d h=%d err=%v", w, h, err)
	}

	if _, _, err := validateMaskDecodeInput(nil, in); err == nil || !strings.Contains(err.Error(), "manifest is not initialized") {
		t.Fatalf("nil manifest error=%v", err)
	}
	noMask := validMaskDecodeManifest()
	noMask.HasMaskDecoder = false
	if _, _, err := validateMaskDecodeInput(noMask, in); !errors.Is(err, ErrMaskDecoderUnavailable) {
		t.Fatalf("no mask capability error=%v want ErrMaskDecoderUnavailable", err)
	}
	noPreNorm := validMaskDecodeManifest()
	noPreNorm.Raw.VLM.Capabilities.ObjectHiddenPreNorm = false
	if _, _, err := validateMaskDecodeInput(noPreNorm, in); !errors.Is(err, ErrObjectHiddenUnavailable) {
		t.Fatalf("no object_hidden_pre_norm error=%v want ErrObjectHiddenUnavailable", err)
	}

	cases := []struct {
		name string
		mod  func(*MaskDecodeInput, *validatedManifest)
		want string
	}{
		{"nil_image", func(in *MaskDecodeInput, _ *validatedManifest) { in.Image = nil }, "nil image"},
		{"zero_image", func(in *MaskDecodeInput, _ *validatedManifest) { in.Image = image.NewRGBA(image.Rect(0, 0, 0, 0)) }, "invalid image size"},
		{"no_boxes", func(in *MaskDecodeInput, _ *validatedManifest) { in.Boxes = nil; in.ObjectHiddens = nil }, "no boxes"},
		{"box_hidden_mismatch", func(in *MaskDecodeInput, _ *validatedManifest) { in.Boxes = append(in.Boxes, [4]float64{0, 0, 1, 1}) }, "box count 2 != object hidden count 1"},
		{"box_out_of_range", func(in *MaskDecodeInput, _ *validatedManifest) { in.Boxes[0][2] = 1.2 }, "not a valid normalized xyxy box"},
		{"box_reversed", func(in *MaskDecodeInput, _ *validatedManifest) { in.Boxes[0] = [4]float64{0.5, 0, 0.5, 1} }, "not a valid normalized xyxy box"},
		{"box_nan", func(in *MaskDecodeInput, _ *validatedManifest) { in.Boxes[0][0] = math.NaN() }, "not finite"},
		{"hidden_length", func(in *MaskDecodeInput, _ *validatedManifest) { in.ObjectHiddens[0].Hidden = []float32{1, 2} }, "object hidden[0] length"},
		{"hidden_inf", func(in *MaskDecodeInput, _ *validatedManifest) { in.ObjectHiddens[0].Hidden[1] = float32(math.Inf(1)) }, "object hidden[0] contains non-finite"},
		{"premerge_count", func(in *MaskDecodeInput, _ *validatedManifest) { in.PremergeFeatures = in.PremergeFeatures[:3] }, "premerge feature count"},
		{"premerge_channels", func(in *MaskDecodeInput, _ *validatedManifest) { in.PremergeFeatures[0].Channels = 8 }, "premerge_features_0 shape"},
		{"premerge_dims", func(in *MaskDecodeInput, _ *validatedManifest) { in.PremergeFeatures[1].Height = 4 }, "premerge_features_1 shape"},
		{"premerge_data_len", func(in *MaskDecodeInput, _ *validatedManifest) {
			in.PremergeFeatures[2].Data = in.PremergeFeatures[2].Data[:4]
		}, "premerge_features_2 data length"},
		{"premerge_nan", func(in *MaskDecodeInput, _ *validatedManifest) { in.PremergeFeatures[3].Data[0] = float32(math.NaN()) }, "premerge_features_3 contains non-finite"},
		{"merge_not_dividing_grid", func(_ *MaskDecodeInput, m *validatedManifest) { m.Raw.VLM.MaskDecoder.SpatialMergeSize = 3 }, "not divisible by merge size"},
		{"bad_image_config", func(_ *MaskDecodeInput, m *validatedManifest) { m.ImageConfig = imageproc.Config{} }, "image processor config"},
		{"bad_vision_dims", func(_ *MaskDecodeInput, m *validatedManifest) { m.Raw.VLM.Vision.HiddenSize = 0 }, "invalid vision hidden_size"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			m := validMaskDecodeManifest()
			in := validMaskDecodeInput()
			tc.mod(&in, m)
			_, _, err := validateMaskDecodeInput(m, in)
			if err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("error=%v want substring %q", err, tc.want)
			}
		})
	}
}

func TestPostprocessMaskLogitsMatchesPyTorchGolden(t *testing.T) {
	boxes := [][4]float64{{0.1, 0.2, 0.8, 0.9}}
	// PyTorch: F.interpolate(torch.sigmoid(logits)[None], size=..., mode="bilinear", align_corners=False)[0]
	cases := []struct {
		name                 string
		logits               []float32
		inH, inW, outH, outW int
		want                 []float32
	}{
		{
			name:   "2x2_to_3x3",
			logits: []float32{0, 2, -2, 4},
			inH:    2, inW: 2, outH: 3, outW: 3,
			want: []float32{
				0.5, 0.6903985142707825, 0.8807970285415649,
				0.30960145592689514, 0.6205034255981445, 0.9314053654670715,
				0.11920292675495148, 0.5506083369255066, 0.9820137619972229,
			},
		},
		{
			name:   "identity_2x2",
			logits: []float32{0, 1, -1, 2},
			inH:    2, inW: 2, outH: 2, outW: 2,
			want: []float32{0.5, 0.7310585975646973, 0.2689414322376251, 0.8807970285415649},
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			maps, err := postprocessMaskLogits(tc.logits, 1, tc.inW, tc.outW, tc.outH, boxes)
			if err != nil {
				t.Fatalf("postprocess: %v", err)
			}
			if len(maps) != 1 || maps[0].Width != tc.outW || maps[0].Height != tc.outH || maps[0].Box != boxes[0] {
				t.Fatalf("unexpected map metadata: %+v", maps)
			}
			if len(maps[0].Probabilities) != len(tc.want) {
				t.Fatalf("probabilities length=%d want %d", len(maps[0].Probabilities), len(tc.want))
			}
			for i, want := range tc.want {
				got := maps[0].Probabilities[i]
				if math.Abs(float64(got-want)) > 2e-6 {
					t.Fatalf("probabilities[%d]=%g want %g", i, got, want)
				}
			}
		})
	}

	// Non-square 2x3 -> 4x5 resize with PyTorch precomputed sigmoid input
	// (sigmoid of [[0,1,2],[3,-1,0.5]]) and golden output.
	sig := []float32{
		0.5, 0.7310585975646973, 0.8807970285415649,
		0.9525741338729858, 0.2689414322376251, 0.622459352016449,
	}
	want45 := []float32{
		0.5, 0.5924234390258789, 0.7310585975646973, 0.82090163230896, 0.8807970285415649,
		0.6131435632705688, 0.6140978336334229, 0.6155292987823486, 0.7359393835067749, 0.8162126541137695,
		0.839430570602417, 0.6574466824531555, 0.38447073101997375, 0.5660145878791809, 0.6870437860488892,
		0.9525741338729858, 0.6791210174560547, 0.2689414322376251, 0.4810522198677063, 0.622459352016449,
	}
	got45, err := resizeBilinearAlignCornersFalse(sig, 2, 3, 4, 5)
	if err != nil {
		t.Fatalf("resize 2x3->4x5: %v", err)
	}
	for i, want := range want45 {
		if math.Abs(float64(got45[i]-want)) > 2e-6 {
			t.Fatalf("resized[%d]=%g want %g", i, got45[i], want)
		}
	}
	if _, err := resizeBilinearAlignCornersFalse([]float32{1}, 2, 2, 2, 2); err == nil || !strings.Contains(err.Error(), "source length") {
		t.Fatalf("resize source length error=%v", err)
	}
	if _, err := resizeBilinearAlignCornersFalse(nil, 0, 2, 2, 2); err == nil || !strings.Contains(err.Error(), "invalid sizes") {
		t.Fatalf("resize sizes error=%v", err)
	}

	// Error contract.
	if _, err := postprocessMaskLogits([]float32{0}, 0, 2, 2, 2, boxes); err == nil || !strings.Contains(err.Error(), "invalid dimensions") {
		t.Fatalf("invalid dimensions error=%v", err)
	}
	if _, err := postprocessMaskLogits([]float32{0}, 1, 2, 2, 2, nil); err == nil || !strings.Contains(err.Error(), "box count") {
		t.Fatalf("box count error=%v", err)
	}
	if _, err := postprocessMaskLogits([]float32{0, 1}, 1, 2, 2, 2, boxes); err == nil || !strings.Contains(err.Error(), "logits length") {
		t.Fatalf("logits length error=%v", err)
	}
	if _, err := postprocessMaskLogits([]float32{float32(math.NaN()), 0, 0, 0}, 1, 2, 2, 2, boxes); err == nil || !strings.Contains(err.Error(), "non-finite") {
		t.Fatalf("non-finite error=%v", err)
	}
}

func TestDecodeMasksLifecycleGuards(t *testing.T) {
	var nilEng *Engine
	if _, err := nilEng.DecodeMasks(context.Background(), MaskDecodeInput{}); err == nil || !strings.Contains(err.Error(), "not initialized") {
		t.Fatalf("nil engine error=%v", err)
	}
	if nilEng.MaskDecoderAvailable() {
		t.Fatal("nil engine must not report mask decoder available")
	}
	e := &Engine{destroyed: true}
	if _, err := e.DecodeMasks(context.Background(), MaskDecodeInput{}); !errors.Is(err, ErrEngineDestroyed) {
		t.Fatalf("destroyed engine error=%v want ErrEngineDestroyed", err)
	}
	if (&Engine{}).MaskDecoderAvailable() {
		t.Fatal("engine without manifest must not report mask decoder available")
	}
}

func TestMaskDecodeChunkRanges(t *testing.T) {
	got := maskDecodeChunkRanges(10, 4)
	want := []maskDecodeChunkRange{{0, 4}, {4, 8}, {8, 10}}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("ranges=%+v want %+v", got, want)
	}
	if got := maskDecodeChunkRanges(8, 4); !reflect.DeepEqual(got, []maskDecodeChunkRange{{0, 4}, {4, 8}}) {
		t.Fatalf("exact multiple ranges=%+v", got)
	}
	for _, chunk := range []int{0, -1, 10, 100} {
		if got := maskDecodeChunkRanges(10, chunk); !reflect.DeepEqual(got, []maskDecodeChunkRange{{0, 10}}) {
			t.Fatalf("chunk=%d ranges=%+v want single full range", chunk, got)
		}
	}
	if got := maskDecodeChunkRanges(0, 4); got != nil {
		t.Fatalf("empty query ranges=%+v want nil", got)
	}
}

// TestMaskDecodeChunkRangesExhaustiveContract pins the bounded-memory chunk
// partition contract across boundary combinations: chunks are non-empty,
// contiguous, ordered, cover every query exactly once, never exceed the
// configured limit, and yield ceil(q/chunk) chunks when chunking applies.
// The query dimension is self-attended within a single mask_decoder run, so
// this partition also defines the exact attention-context boundary documented
// for CUDA chunk=1 and the official decoder_batch_size loop.
func TestMaskDecodeChunkRangesExhaustiveContract(t *testing.T) {
	for q := 0; q <= 128; q++ {
		for chunk := -2; chunk <= 40; chunk++ {
			got := maskDecodeChunkRanges(q, chunk)
			if q == 0 {
				if got != nil {
					t.Fatalf("q=0 chunk=%d ranges=%+v want nil", chunk, got)
				}
				continue
			}
			if chunk <= 0 || q <= chunk {
				if !reflect.DeepEqual(got, []maskDecodeChunkRange{{0, q}}) {
					t.Fatalf("q=%d chunk=%d ranges=%+v want single chunk", q, chunk, got)
				}
				continue
			}
			wantLen := (q + chunk - 1) / chunk
			if len(got) != wantLen {
				t.Fatalf("q=%d chunk=%d ranges=%d want %d (%+v)", q, chunk, len(got), wantLen, got)
			}
			next := 0
			for i, r := range got {
				if r.start != next {
					t.Fatalf("q=%d chunk=%d range[%d] start=%d want %d (%+v)", q, chunk, i, r.start, next, got)
				}
				if r.end <= r.start {
					t.Fatalf("q=%d chunk=%d range[%d] empty (%+v)", q, chunk, i, got)
				}
				if r.end-r.start > chunk {
					t.Fatalf("q=%d chunk=%d range[%d] size=%d exceeds chunk (%+v)", q, chunk, i, r.end-r.start, got)
				}
				next = r.end
			}
			if next != q {
				t.Fatalf("q=%d chunk=%d covered=%d want %d (%+v)", q, chunk, next, q, got)
			}
		}
	}
}

func TestMaskDecodeChunkSize(t *testing.T) {
	if got := (&Engine{}).maskDecodeChunkSize(); got != DefaultMaskDecodeChunkSize {
		t.Fatalf("default chunk size=%d want %d", got, DefaultMaskDecodeChunkSize)
	}
	if got := (&Engine{cfg: Config{MaskDecodeChunkSize: 16}}).maskDecodeChunkSize(); got != 16 {
		t.Fatalf("configured chunk size=%d want 16", got)
	}
	if got := (&Engine{cfg: Config{MaskDecodeChunkSize: -1}}).maskDecodeChunkSize(); got != DefaultMaskDecodeChunkSize {
		t.Fatalf("negative fallback chunk size=%d want %d", got, DefaultMaskDecodeChunkSize)
	}
	// The CUDA opt-in deliberately keeps the same default so Q<=8 preserves
	// historical single-run attention semantics; callers choose chunk size 1
	// explicitly for the memory-safe CUDA path.
	if got := (&Engine{cfg: Config{MaskDecodeProvider: MaskDecodeProviderCUDA}}).maskDecodeChunkSize(); got != DefaultMaskDecodeChunkSize {
		t.Fatalf("CUDA default chunk size=%d want %d", got, DefaultMaskDecodeChunkSize)
	}
	if got := (&Engine{cfg: Config{MaskDecodeProvider: MaskDecodeProviderCUDA, MaskDecodeChunkSize: 1}}).maskDecodeChunkSize(); got != 1 {
		t.Fatalf("CUDA explicit chunk size=%d want 1", got)
	}
	var nilEngine *Engine
	if got := nilEngine.maskDecodeChunkSize(); got != DefaultMaskDecodeChunkSize {
		t.Fatalf("nil engine chunk size=%d want %d", got, DefaultMaskDecodeChunkSize)
	}
}

func TestCUDAProviderOptionsMemoryAndPrecisionPolicy(t *testing.T) {
	want := map[string]string{
		"arena_extend_strategy":  "kSameAsRequested",
		"cudnn_conv_algo_search": "HEURISTIC",
		"use_tf32":               "0",
	}
	got := cudaProviderOptions()
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("cudaProviderOptions=%v want %v", got, want)
	}
	// Each session must receive an independent map; ORT/provider setup may
	// mutate or retain the map.
	got["mutation"] = "x"
	if _, ok := cudaProviderOptions()["mutation"]; ok {
		t.Fatal("cudaProviderOptions returned a shared map")
	}
}

func TestMaskDecodeRunErrorClassification(t *testing.T) {
	if err := maskDecodeRunError(nil); err != nil {
		t.Fatalf("nil error became %v", err)
	}
	oomCases := []string{
		"BFCArena::AllocateRawInternal Failed to allocate memory for requested buffer of size 3221225472",
		"CUDA failure 2: out of memory",
		"wrapped: bfcarena::allocaterawinternal failed",
	}
	for _, msg := range oomCases {
		base := errors.New(msg)
		err := maskDecodeRunError(base)
		if !errors.Is(err, ErrMaskDecodeOutOfMemory) {
			t.Fatalf("maskDecodeRunError(%q) did not wrap ErrMaskDecodeOutOfMemory: %v", msg, err)
		}
		if !errors.Is(err, base) || !strings.Contains(err.Error(), "MaskDecodeChunkSize") {
			t.Fatalf("maskDecodeRunError(%q)=%v missing wrapped cause or chunk guidance", msg, err)
		}
	}
	plain := errors.New("invalid input shape")
	err := maskDecodeRunError(plain)
	if errors.Is(err, ErrMaskDecodeOutOfMemory) {
		t.Fatalf("plain error classified as OOM: %v", err)
	}
	if !errors.Is(err, plain) || !strings.Contains(err.Error(), "vlm: mask decoder run:") {
		t.Fatalf("plain error wrapped unexpectedly: %v", err)
	}
}

func TestMaskDecodeProviderConfigValidation(t *testing.T) {
	for _, provider := range []string{"", MaskDecodeProviderCPU, MaskDecodeProviderCUDA} {
		cfg := DefaultConfig()
		cfg.MaskDecodeProvider = provider
		if provider == MaskDecodeProviderCUDA {
			cfg.Policy = ExecutionRequireGPU
		}
		if err := cfg.Validate(); err != nil {
			t.Fatalf("Validate provider=%q: %v", provider, err)
		}
	}
	bad := DefaultConfig()
	bad.MaskDecodeProvider = "tensorrt"
	if err := bad.Validate(); err == nil || !strings.Contains(err.Error(), "MaskDecodeProvider") {
		t.Fatalf("Validate unknown provider error=%v", err)
	}
	cpuOnly := DefaultConfig()
	cpuOnly.Policy = ExecutionCPUOnly
	cpuOnly.MaskDecodeProvider = MaskDecodeProviderCUDA
	if err := cpuOnly.Validate(); err == nil || !strings.Contains(err.Error(), "ExecutionCPUOnly") {
		t.Fatalf("Validate cuda+CPUOnly error=%v", err)
	}
	for _, tc := range []struct {
		in   Config
		want string
	}{
		{Config{}, MaskDecodeProviderCPU},
		{Config{MaskDecodeProvider: MaskDecodeProviderCPU}, MaskDecodeProviderCPU},
		{Config{MaskDecodeProvider: MaskDecodeProviderCUDA}, MaskDecodeProviderCUDA},
	} {
		if got := tc.in.maskDecodeProvider(); got != tc.want {
			t.Fatalf("maskDecodeProvider(%+v)=%q want %q", tc.in, got, tc.want)
		}
	}
}

func TestValidateMaskMetadataTypeShapes(t *testing.T) {
	shapes := []map[string]any{
		{"int64": []any{float64(1)}},
		{"bool": []any{}},
		{"float": []any{}},
	}
	if err := validateMaskMetadataTypeShapes(shapes); err != nil {
		t.Fatalf("mask scalar float metadata rejected: %v", err)
	}
	if err := validateMetadataTypeShapes(shapes); err == nil || !strings.Contains(err.Error(), "non-metadata element type") {
		t.Fatalf("decoder scalar float metadata error=%v want rejection", err)
	}
	multiFloat := []map[string]any{{"float": []any{float64(2)}}}
	if err := validateMaskMetadataTypeShapes(multiFloat); err == nil || !strings.Contains(err.Error(), "not scalar") {
		t.Fatalf("mask multi-element float error=%v want not scalar", err)
	}
	if err := validateMaskMetadataTypeShapes([]map[string]any{{"double": []any{float64(1)}}}); err == nil || !strings.Contains(err.Error(), "non-metadata") {
		t.Fatalf("mask double error=%v want rejection", err)
	}
	if err := validateMaskMetadataTypeShapes([]map[string]any{{"int64": []any{float64(5000)}}}); err == nil || !strings.Contains(err.Error(), "too large") {
		t.Fatalf("mask oversized metadata error=%v want too large", err)
	}
}

func TestCertifyMaskDecoderProfile(t *testing.T) {
	assignments := []ort.EPAssignedSubgraph{
		{EPName: cudaEPName, Nodes: []ort.EPAssignedNode{{Name: "conv_0", OperatorType: "Conv"}, {Name: "If_01905", OperatorType: "If"}}},
		{EPName: "CPUExecutionProvider", Nodes: []ort.EPAssignedNode{
			{Name: "shape_0", OperatorType: "Shape"},
			{Name: "cast_0", OperatorType: "Cast"},
			{Name: "greater_0", OperatorType: "Greater"},
			{Name: "or_0", OperatorType: "Or"},
		}},
	}
	writeProfile := func(t *testing.T, events []profileEvent) string {
		t.Helper()
		raw, err := json.Marshal(events)
		if err != nil {
			t.Fatal(err)
		}
		path := filepath.Join(t.TempDir(), "profile.json")
		if err := os.WriteFile(path, raw, 0o644); err != nil {
			t.Fatal(err)
		}
		return path
	}
	cudaEv := profileEvent{Cat: "Node", Name: "conv_0_kernel_time"}
	cudaEv.Args.Provider = cudaEPName
	cudaEv.Args.OpName = "Conv"
	cpuEv := profileEvent{Cat: "Node", Name: "cast_0_kernel_time"}
	cpuEv.Args.Provider = "CPUExecutionProvider"
	cpuEv.Args.OpName = "Cast"
	cpuEv.Args.InputTypeShape = []map[string]any{{"int64": []any{float64(1)}}}
	cpuEv.Args.OutputTypeShape = []map[string]any{{"float": []any{}}}
	good := writeProfile(t, []profileEvent{cudaEv, cpuEv})
	if err := certifyMaskDecoderProfile(assignments, good); err != nil {
		t.Fatalf("valid mask profile rejected: %v", err)
	}

	cases := []struct {
		name    string
		mutate  func([]profileEvent) []profileEvent
		wantSub string
		noFile  bool
	}{
		{"empty-assignment", nil, "EP graph assignment is empty", true},
		{"no-cuda-assigned", nil, "no CUDA nodes", true},
		{"empty-profile-path", nil, "empty path", true},
		{"no-cuda-executed", func(ev []profileEvent) []profileEvent { return ev[1:] }, "no executed CUDA nodes", false},
		{"unexpected-provider", func(ev []profileEvent) []profileEvent {
			ev[1].Args.Provider = "TensorrtExecutionProvider"
			return ev
		}, "unexpected provider", false},
		{"disallowed-profile-cpu-op", func(ev []profileEvent) []profileEvent {
			ev[1].Args.OpName = "MatMul"
			return ev
		}, "disallowed op_type", false},
		{"non-scalar-float-output", func(ev []profileEvent) []profileEvent {
			ev[1].Args.OutputTypeShape = []map[string]any{{"float": []any{float64(2)}}}
			return ev
		}, "not scalar", false},
		{"unknown-profiled-cpu-node", func(ev []profileEvent) []profileEvent {
			ev[1].Name = "other_kernel_time"
			return ev
		}, "not in graph-assigned CPU nodes", false},
		{"cpu-op-mismatch", func(ev []profileEvent) []profileEvent {
			ev[1].Name = "shape_0_kernel_time"
			return ev
		}, "op mismatch", false},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			assign := assignments
			path := good
			if tc.noFile {
				switch tc.name {
				case "empty-assignment":
					assign = nil
				case "no-cuda-assigned":
					assign = []ort.EPAssignedSubgraph{{EPName: "CPUExecutionProvider", Nodes: []ort.EPAssignedNode{{Name: "shape_0", OperatorType: "Shape"}}}}
				case "empty-profile-path":
					path = ""
				}
			} else {
				events := []profileEvent{cudaEv, cpuEv}
				path = writeProfile(t, tc.mutate(events))
			}
			err := certifyMaskDecoderProfile(assign, path)
			if err == nil || !strings.Contains(err.Error(), tc.wantSub) {
				t.Fatalf("certifyMaskDecoderProfile err=%v want substring %q", err, tc.wantSub)
			}
		})
	}
	if err := certifyMaskDecoderCUDA(nil, ""); err == nil || !strings.Contains(err.Error(), "session is nil") {
		t.Fatalf("certifyMaskDecoderCUDA(nil) err=%v want nil-session error", err)
	}
}

func TestMaskProviderForInfo(t *testing.T) {
	cases := []struct {
		name string
		rs   *runtimeSessions
		want string
	}{
		{"nil", nil, ""},
		{"no-session", &runtimeSessions{}, ""},
		{"cpu", &runtimeSessions{maskSess: &ort.Session{}}, MaskDecodeProviderCPU},
		{"cuda", &runtimeSessions{maskSess: &ort.Session{}, maskOnGPU: true}, MaskDecodeProviderCUDA},
	}
	for _, tc := range cases {
		if got := maskProviderForInfo(tc.rs); got != tc.want {
			t.Errorf("%s: maskProviderForInfo=%q want %q", tc.name, got, tc.want)
		}
	}
}

func TestDestroyRemovesPendingMaskProfileDir(t *testing.T) {
	dir := filepath.Join(t.TempDir(), "profile")
	if err := os.MkdirAll(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	rs := &runtimeSessions{maskProfileDir: dir, maskCertified: true, maskCertErr: errors.New("sticky")}
	if err := rs.destroy(); err != nil {
		t.Fatalf("destroy: %v", err)
	}
	if rs.maskProfileDir != "" || rs.maskCertified || rs.maskCertErr != nil {
		t.Fatalf("destroy did not reset mask certification state: %+v", rs)
	}
	if _, err := os.Stat(dir); !os.IsNotExist(err) {
		t.Fatalf("profile dir still exists after destroy: err=%v", err)
	}
}

func TestMaskDecodeThreads(t *testing.T) {
	cases := []struct {
		cfg  Config
		want int
	}{
		{Config{}, 1},
		{Config{NumThreads: 3}, 3},
		{Config{MaskDecodeThreads: 8}, 8},
		{Config{NumThreads: 3, MaskDecodeThreads: 8}, 8},
	}
	for _, tc := range cases {
		if got := maskDecodeThreads(tc.cfg); got != tc.want {
			t.Fatalf("maskDecodeThreads(%+v)=%d want %d", tc.cfg, got, tc.want)
		}
	}
}

func TestConfigValidateRejectsNegativeMaskDecodeOptions(t *testing.T) {
	cfg := DefaultConfig()
	badChunk := cfg
	badChunk.MaskDecodeChunkSize = -1
	if err := badChunk.Validate(); err == nil || !strings.Contains(err.Error(), "MaskDecodeChunkSize") {
		t.Fatalf("Validate negative MaskDecodeChunkSize error=%v", err)
	}
	badThreads := cfg
	badThreads.MaskDecodeThreads = -1
	if err := badThreads.Validate(); err == nil || !strings.Contains(err.Error(), "MaskDecodeThreads") {
		t.Fatalf("Validate negative MaskDecodeThreads error=%v", err)
	}
	if err := cfg.Validate(); err != nil {
		t.Fatalf("DefaultConfig.Validate: %v", err)
	}
}
