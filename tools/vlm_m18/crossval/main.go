// Command crossval runs a Phase 18 cross-model comparison (v4): WeVisOne-VL
// segmentation (VLM task layer + chunked mask decoder) against a YOLO26
// segmentation reference model on envelope-safe example images and/or
// declared-resize bench200/extra402/val602 images. The explicit mask decode
// mode, mask provider (CPU baseline or certified CUDA opt-in), numerical
// tolerance and chunk/thread knobs are recorded in the protocol, and the
// command emits the m18-vlm-crossval-v4 report validated by
// tools/vlm_m18/crossvalcheck.
package main

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"flag"
	"fmt"
	"image"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"time"

	"github.com/DavidSche/raven-onnxruntime/tools/vlm_m18/internal/crossval"
	"github.com/DavidSche/raven-onnxruntime/vision/vlm"
	"github.com/DavidSche/raven-onnxruntime/vision/vlm/eval"
	"github.com/DavidSche/raven-onnxruntime/vision/wevisone"
	"github.com/DavidSche/raven-onnxruntime/vision/yolo26"
)

const (
	defaultVLMConfig = "models/vlm/wevisone-vl-2b-onnx"
	defaultYOLOModel = "models/yolo26/yolo26s-seg.onnx"
	defaultImagesDir = "D:/D6-45/20260704_D6_0405-yolo-split/val/images"
	defaultBenchGT   = "D:/workspace/rtsp-monitor-cline-autogit-sophon/results/_gt_review_bench200/gt_from_xany.json"
	defaultExtraGT   = "D:/workspace/rtsp-monitor-cline-autogit-sophon/results/_gt_review_extra402/gt_from_xany.json"
	defaultOut       = "tools/vlm_m5/out/phase18_crossval.json"
)

type gtFile struct {
	GeneratedAt string                  `json:"generated_at"`
	Dataset     string                  `json:"dataset"`
	Source      string                  `json:"source"`
	NImages     int                     `json:"n_images"`
	NBoxes      int                     `json:"n_boxes"`
	NEmpty      int                     `json:"n_empty"`
	Boxes       map[string][][4]float64 `json:"boxes"`

	path   string
	sha256 string
}

func main() {
	var (
		modelDir        = flag.String("model-dir", envDefault("RAVEN_VLM_MODEL_DIR", defaultVLMConfig), "WeVisOne ONNX model directory")
		ortLib          = flag.String("ort-lib", envDefault("RAVEN_ORT_LIB_PATH", ""), "ONNX Runtime shared library path (empty uses ort default)")
		variant         = flag.String("variant", envDefault("RAVEN_VLM_VARIANT", "fp16"), "VLM variant")
		policy          = flag.String("policy", envDefault("RAVEN_VLM_POLICY", "require_gpu"), "execution policy")
		skipHash        = flag.Bool("skip-hash", envDefault("RAVEN_VLM_SKIP_HASH", "0") == "1", "skip model file hash verification")
		allowUnverified = flag.Bool("allow-unverified", envDefault("RAVEN_VLM_ALLOW_UNVERIFIED", "0") == "1", "allow unverified variant")
		yoloModel       = flag.String("yolo-model", defaultYOLOModel, "YOLO26 segmentation ONNX model path")
		yoloCUDA        = flag.Bool("yolo-cuda", true, "configure YOLO26 session with CUDA")
		imagesDir       = flag.String("images-dir", defaultImagesDir, "revised-GT source image directory")
		examplesDir     = flag.String("examples-dir", "examples", "examples directory with sample images")
		benchGT         = flag.String("bench-gt", defaultBenchGT, "revised bench200 gt_from_xany.json")
		extraGT         = flag.String("extra-gt", defaultExtraGT, "revised extra402 gt_from_xany.json")
		sets            = flag.String("sets", "examples,bench200", "comma list: examples,bench200,extra402,val602")
		limit           = flag.Int("limit", 0, "max selected images per revised-GT dataset (0=all)")
		maxWidth        = flag.Int("max-width", eval.DefaultPreprocessWidth, "declared preprocessing max width")
		maxNewTokens    = flag.Int("max-new-tokens", crossval.DefaultMaxNewTokens, "VLM max new tokens")
		seed            = flag.Int64("seed", crossval.DefaultSeed, "VLM sampling seed (temperature 0)")
		maskDecodeMode  = flag.String("mask-decode", crossval.MaskDecodeModeFull, "mask decode mode: full or disabled (explicit box-only pass)")
		maskProvider    = flag.String("mask-provider", envDefault("RAVEN_VLM_MASK_PROVIDER", crossval.MaskProviderCPU), "mask decoder provider: cpu (default baseline) or cuda (explicit opt-in, requires -mask-decode full and first-decode certification)")
		maxMaskBoxes    = flag.Int("max-mask-boxes", crossval.DefaultMaxMaskBoxes, "explicit safety cap on paired <OBJ> mask queries (>0); above cap masks are skipped with a recorded reason")
		maskChunkSize   = flag.Int("mask-chunk-size", crossval.DefaultMaskDecodeChunkSize, "mask decoder query chunk size (>0)")
		maskThreads     = flag.Int("mask-threads", crossval.DefaultMaskDecodeThreads, "mask decoder FP32 CPU intra-op threads (>=0; 0 inherits NumThreads)")
		siblingResults  = flag.String("sibling-results", envDefault("RAVEN_SIBLING_RESULTS_DIR", ""), "read-only sibling results/ directory containing baseline summary JSONs")
		outPath         = flag.String("out", defaultOut, "output report JSON path")
		progressEvery   = flag.Int("progress-every", 10, "progress print interval (0 disables)")
	)
	flag.Parse()

	if *siblingResults == "" {
		fmt.Fprintln(os.Stderr, "crossval: -sibling-results or RAVEN_SIBLING_RESULTS_DIR is required")
		os.Exit(2)
	}
	if *maxWidth <= 0 || *maxWidth > 4096 {
		fmt.Fprintf(os.Stderr, "crossval: invalid -max-width %d\n", *maxWidth)
		os.Exit(2)
	}
	if *limit < 0 {
		fmt.Fprintf(os.Stderr, "crossval: invalid -limit %d\n", *limit)
		os.Exit(2)
	}
	if err := validateMaskOptions(*maskDecodeMode, *maxMaskBoxes, *maskChunkSize, *maskThreads, *maskProvider); err != nil {
		fmt.Fprintf(os.Stderr, "crossval: %v\n", err)
		os.Exit(2)
	}
	requestedSets, err := parseSets(*sets)
	if err != nil {
		fmt.Fprintf(os.Stderr, "crossval: %v\n", err)
		os.Exit(2)
	}
	if *maxWidth*1 > 0 && *maxWidth > 1280 {
		fmt.Fprintf(os.Stderr, "crossval: -max-width %d exceeds the reference 1280 contract\n", *maxWidth)
		os.Exit(2)
	}

	// Build the VLM engine (owns its ORT sessions; borrows the shared engine).
	cfg := wevisone.DefaultConfig()
	cfg.ModelDir = *modelDir
	if *ortLib != "" {
		cfg.OnnxRuntimeLibPath = *ortLib
	}
	cfg.Variant = *variant
	cfg.Policy = vlm.ExecutionPolicy(strings.ToLower(*policy))
	cfg.SkipFileHashVerify = *skipHash
	cfg.AllowUnverified = *allowUnverified
	cfg.MaskDecodeChunkSize = *maskChunkSize
	cfg.MaskDecodeThreads = *maskThreads
	cfg.MaskDecodeProvider = *maskProvider
	if err := cfg.Validate(); err != nil {
		fmt.Fprintf(os.Stderr, "crossval: vlm config: %v\n", err)
		os.Exit(1)
	}
	tLoad := time.Now()
	eng, err := wevisone.NewWeVisOneEngine(cfg)
	if err != nil {
		fmt.Fprintf(os.Stderr, "crossval: load VLM: %v\n", err)
		os.Exit(1)
	}
	defer func() {
		if derr := eng.Destroy(); derr != nil {
			fmt.Fprintf(os.Stderr, "crossval: destroy VLM engine: %v\n", derr)
		}
	}()
	vlmLoadMS := round3(msSince(tLoad))
	info := eng.ModelInfo()
	execInfo := eng.ExecutionInfo()
	if err := validateVLMPlacement(cfg, execInfo, *maskProvider); err != nil {
		fmt.Fprintf(os.Stderr, "crossval: %v\n", err)
		os.Exit(1)
	}

	// Build the reference YOLO26 segmentation engine.
	yoloCfg := yolo26.DefaultSegConfig()
	yoloCfg.ModelPath = *yoloModel
	if *ortLib != "" {
		yoloCfg.OnnxRuntimeLibPath = *ortLib
	}
	yoloCfg.UseCuda = *yoloCUDA
	yoloCfg.ConfThreshold = float32(0.45)
	yoloCfg.IOUThreshold = float32(0.45)
	yoloCfg.MaskThreshold = float32(0.50)
	yoloCfg.InputSize = 1280
	yoloCfg.NumThreads = 1
	yoloCfg.EnableCpuMemArena = false
	tYLoad := time.Now()
	seg, err := yolo26.NewSegEngine(yoloCfg)
	if err != nil {
		fmt.Fprintf(os.Stderr, "crossval: load YOLO26 seg: %v\n", err)
		os.Exit(1)
	}
	defer seg.Destroy()
	yoloLoadMS := round3(msSince(tYLoad))
	yoloModelSHA, err := fileSHA256(*yoloModel)
	if err != nil {
		fmt.Fprintf(os.Stderr, "crossval: hash YOLO model: %v\n", err)
		os.Exit(1)
	}

	envelope, err := eval.BuildEnvelope(cfg.ModelDir,
		eval.ModelFingerprint{
			Family:               info.ModelFamily,
			Revision:             info.ModelRevision,
			ArtifactID:           info.ArtifactID,
			GraphContractVersion: strconv.Itoa(info.GraphContractVersion),
		},
		eval.RuntimeFingerprint{
			Policy:             string(cfg.Policy),
			Variant:            execInfo.Variant,
			ActivationDType:    execInfo.ActivationDType,
			Provider:           execInfo.Provider,
			VisionProvider:     execInfo.VisionProvider,
			EmbedProvider:      execInfo.EmbedProvider,
			DecoderProvider:    execInfo.DecoderProvider,
			MaskProvider:       execInfo.MaskProvider,
			StrictEP:           execInfo.StrictEP,
			CUDAInitialized:    execInfo.CUDAInitialized,
			ORTReportedVersion: execInfo.ORTReportedVersion,
		},
	)
	if err != nil {
		fmt.Fprintf(os.Stderr, "crossval: build envelope: %v\n", err)
		os.Exit(1)
	}

	rep := &crossval.Report{
		ReportEnvelope: envelope,
		SchemaVersion:  crossval.SchemaVersion,
		Tool:           crossval.ToolName,
		GeneratedAt:    time.Now().UTC().Format(time.RFC3339),
		Protocol: crossval.Protocol{
			Task:                  crossval.TaskSegmentation,
			Query:                 crossval.QueryPerson,
			MaxNewTokens:          *maxNewTokens,
			MaskDecodeMode:        *maskDecodeMode,
			MaskProvider:          *maskProvider,
			MaskCertification:     crossval.MaskCertification(*maskProvider),
			MaskParityTolerance:   crossval.MaskParityTolerance(*maskProvider),
			MaxMaskBoxes:          *maxMaskBoxes,
			MaskDecodeChunkSize:   *maskChunkSize,
			MaskDecodeThreads:     *maskThreads,
			Temperature:           0,
			Seed:                  *seed,
			RejectWholeImageBoxes: false,
			ResponseProtocol:      "wevisone-native",
			BoxMatchIoU:           eval.IOUTh,
			MaskEval:              eval.DefaultMaskEvalOptions(),
		},
		Preprocess: crossval.PreprocessSpec{
			MaxWidth:                 *maxWidth,
			JPEGQuality:              eval.PreprocessJPEGQuality,
			RuntimeEnvelopeMaxPixels: crossval.RuntimeEnvelopeMax,
			ResizePolicy:             "vision/vlm/eval.PreprocessBenchImage: only images wider than 1280 px are area-resized to width 1280, then JPEG Q85 round-trip; runtime envelope max_image_pixels=1478656 (1216x1216) must hold for every working image.",
		},
		Models: crossval.Models{
			VLM: crossval.VLMRuntime{
				ModelDir:             cfg.ModelDir,
				Policy:               string(cfg.Policy),
				Variant:              execInfo.Variant,
				ActivationDType:      execInfo.ActivationDType,
				Provider:             execInfo.Provider,
				VisionProvider:       execInfo.VisionProvider,
				EmbedProvider:        execInfo.EmbedProvider,
				DecoderProvider:      execInfo.DecoderProvider,
				MaskProvider:         execInfo.MaskProvider,
				StrictEP:             execInfo.StrictEP,
				CUDAInitialized:      execInfo.CUDAInitialized,
				ORTReportedVersion:   execInfo.ORTReportedVersion,
				ArtifactID:           info.ArtifactID,
				GraphContractVersion: strconv.Itoa(info.GraphContractVersion),
				ModelFamily:          info.ModelFamily,
				ModelRevision:        info.ModelRevision,
				LoadMS:               vlmLoadMS,
			},
			ReferenceSeg: crossval.ReferenceSegSpec{
				Family:        "yolo26",
				ModelPath:     *yoloModel,
				ModelSHA256:   yoloModelSHA,
				InputSize:     yoloCfg.InputSize,
				UseCUDA:       *yoloCUDA,
				ConfThreshold: round3(float64(yoloCfg.ConfThreshold)),
				IOUThreshold:  round3(float64(yoloCfg.IOUThreshold)),
				MaskThreshold: round3(float64(yoloCfg.MaskThreshold)),
				ClassFilter:   []int{0},
				LoadMS:        yoloLoadMS,
			},
		},
		ComparisonSemantics: crossval.ComparisonSemantics{
			GTSource:      "revised human GT boxes from results/_gt_review_bench200/gt_from_xany.json (337 boxes / 14 empty) and results/_gt_review_extra402/gt_from_xany.json (919 boxes / 29 empty, one out-of-bounds box x2=1920.84 on 05-H06-02-00001.jpeg kept as-is); YOLO class==0 labels (235 instances on bench200) are not used as GT here.",
			MaskReference: "YOLO26s-seg masks are a pseudo-reference, not ground truth; they are binary *image.Gray masks thresholded at mask_threshold=0.50, while WeVisOne masks are soft alpha-matte probability maps thresholded at eval.DefaultMaskThreshold=0.50. Borderline pixels therefore have a thresholding asymmetry.",
			InputScaling:  "All revised-GT source images (1920x1088 or 2560x1440) exceed max_image_pixels=1478656 (1216x1216), so they are explicitly resized to width 1280 (JPEG Q85 round-trip) via vision/vlm/eval.PreprocessBenchImage; examples assets (person 1280x720, ship 963x681, test 800x534) are already inside the envelope and are only JPEG-round-tripped by the same function.",
			BaselineMode:  "Sibling baseline summaries under ../rtsp-monitor-cline-autogit-sophon/results are ingested as read-only JSON; they are not re-executed by this tool, and their prompts/tasks/configs differ (llama continues without masks; review arms use point/JSON/cascade protocols).",
			SampleVsFull:  "A revised_gt run with -limit selects an evenly spaced deterministic subset of the reviewed bench200 files (selected_images/available_images recorded in provenance); bench200 itself is a subset of val602 (200/602 files overlap), so any selected subset is also a subset of val602; sibling wevis_cap/wevis_llama runs cover all 602 val images while review_bench200 arms cover exactly 200. With -limit 0 (full run), selected_images equals available_images for bench200 (200), extra402 (402) and val602 (602).",
			MaskScope:     maskScopeText(*maskDecodeMode, *maskProvider),
			MaskNumerics:  maskNumericsText(*maskProvider),
		},
		Notes: []string{
			"Box agreement VLM vs YOLO and both vs revised GT use optimal Hungarian matching at IoU 0.50 (vision/vlm/eval.EvaluateImage); mean_iou is the mean IoU over all matched pairs.",
			"Mask metrics use vision/vlm/eval.EvaluateMask at working-image resolution: threshold=0.50, boundary_tolerance=2 px, mask pair matching uses bbox IoU >= 0.50.",
			"YOLO26s-seg is configured with conf=0.45, iou=0.45, mask threshold=0.50, class filter person only (class 0), and shares the same ORT DLL as the VLM; provider assignment for the reference session is not exposed by vision/yolo26, only configured_cuda=true is reported.",
			"examples/ images have no GT masks or boxes, so they contribute VLM-vs-YOLO agreement only; revised-GT datasets add GT box metrics and false-alarm rates.",
			"One revised-GT box in extra402 (05-H06-02-00001.jpeg, x2=1920.84 > 1920) is kept unchanged; no predicted box is out of image bounds.",
			"Baseline entries are context only and not directly comparable apples-to-apples: review_bench200/WeVisOne-2B uses the point protocol, Qwen3-VL-4B uses a different model, YOLO+Qwen3-VL-4B is a cascade, yolo26s baseline uses conf 0.65, and wevis_cap/wevis_llama cover full val602.",
			"This report is a report-consistency gate artifact: crossvalcheck revalidates schema, provenance, dataset summaries, mask-pair matching and baseline PRF arithmetic; mask pixel metrics themselves are produced by the real runner execution.",
			"Mask decoding uses the Phase 14 library chunking path: protocol.mask_decode_chunk_size sets MaskDecodeChunkSize (chunks share cnn_image/premerge features and self-attention boundaries match the official decoder_batch_size loop semantics), and protocol.mask_decode_threads sets MaskDecodeThreads for the FP32 CPU mask decoder session only. protocol.max_mask_boxes is an explicit safety cap (default 64), not a decoder limit: paired <OBJ> queries above it set vlm_mask_skip_reason and leave mask fields empty, while VLM boxes still count in box metrics. Each record reports vlm_mask_queries and the measured vlm_mask_decode_ms.",
			"When -limit is between 1 and available_images-1, the revised-GT dataset uses evenly_spaced_sorted selection and its summary covers only that deterministic subset; do not compare subset PRF/mask numbers directly with full-dataset sibling baselines (full-val602 and full-bench200 entries are context only).",
			maskDecodeModeNote(*maskDecodeMode, *maskProvider),
			maskProviderNote(*maskProvider),
			"Full-dataset revised-GT runs reuse evaluated records across overlapping bench200/extra402/val602 views in memory (keyed by image path and GT boxes) so validation can request all three datasets without running the VLM/YOLO inference twice for the same image; every dataset summary is still recomputed from its own sorted record slice by the gate.",
		},
	}

	// Load revised-GT JSONs only if needed for requested sets.
	needBench := containsString(requestedSets, "bench200") || containsString(requestedSets, "val602")
	needExtra := containsString(requestedSets, "extra402") || containsString(requestedSets, "val602")
	var benchFile, extraFile *gtFile
	if needBench {
		benchFile, err = loadGTFile(*benchGT)
		if err != nil {
			fmt.Fprintf(os.Stderr, "crossval: %v\n", err)
			os.Exit(1)
		}
	}
	if needExtra {
		extraFile, err = loadGTFile(*extraGT)
		if err != nil {
			fmt.Fprintf(os.Stderr, "crossval: %v\n", err)
			os.Exit(1)
		}
	}

	ctx := context.Background()
	cache := make(map[string]crossval.Record)
	for _, set := range requestedSets {
		var ds crossval.Dataset
		switch set {
		case "examples":
			ds, err = runExamples(ctx, eng, seg, *examplesDir, *maxWidth, *maxNewTokens, *seed, *progressEvery, *maxMaskBoxes, *maskDecodeMode)
		case "bench200":
			ds, err = runRevisedSet(ctx, eng, seg, "bench200", *imagesDir, []*gtFile{benchFile}, *limit, *maxWidth, *maxNewTokens, *seed, *progressEvery, *maxMaskBoxes, *maskDecodeMode, *maskProvider, cache)
		case "extra402":
			ds, err = runRevisedSet(ctx, eng, seg, "extra402", *imagesDir, []*gtFile{extraFile}, *limit, *maxWidth, *maxNewTokens, *seed, *progressEvery, *maxMaskBoxes, *maskDecodeMode, *maskProvider, cache)
		case "val602":
			ds, err = runRevisedSet(ctx, eng, seg, "val602", *imagesDir, []*gtFile{benchFile, extraFile}, *limit, *maxWidth, *maxNewTokens, *seed, *progressEvery, *maxMaskBoxes, *maskDecodeMode, *maskProvider, cache)
		}
		if err != nil {
			fmt.Fprintf(os.Stderr, "crossval: dataset %s: %v\n", set, err)
			os.Exit(1)
		}
		rep.Datasets = append(rep.Datasets, ds)
		printDatasetSummary(ds)
	}

	if *maskProvider == crossval.MaskProviderCUDA && !eng.MaskCUDAcertified() {
		fmt.Fprintln(os.Stderr, "crossval: CUDA mask decoder was not certified after mask decode")
		os.Exit(1)
	}
	rep.Models.VLM.MaskCertified = eng.MaskCUDAcertified()

	baselines, err := loadBaselines(*siblingResults)
	if err != nil {
		fmt.Fprintf(os.Stderr, "crossval: baselines: %v\n", err)
		os.Exit(1)
	}
	rep.Baselines = baselines

	if err := os.MkdirAll(filepath.Dir(*outPath), 0o755); err != nil {
		fmt.Fprintf(os.Stderr, "crossval: mkdir out: %v\n", err)
		os.Exit(1)
	}
	data, err := json.MarshalIndent(rep, "", " ")
	if err != nil {
		fmt.Fprintf(os.Stderr, "crossval: marshal report: %v\n", err)
		os.Exit(1)
	}
	if err := os.WriteFile(*outPath, append(data, '\n'), 0o644); err != nil {
		fmt.Fprintf(os.Stderr, "crossval: write report: %v\n", err)
		os.Exit(1)
	}
	fmt.Fprintf(os.Stderr, "crossval: wrote %s (%d datasets, %d baselines)\n", *outPath, len(rep.Datasets), len(rep.Baselines))
}

func maskScopeText(mode, provider string) string {
	if mode == crossval.MaskDecodeModeDisabled {
		return "Box-only comparison: VLM and YOLO box predictions are evaluated against revised human GT; mask decoding is disabled by protocol.mask_decode_mode=disabled, all mask fields are zero, and this is NOT a mask quality result."
	}
	return fmt.Sprintf("Full comparison: box agreement plus VLM-vs-YOLO pseudo-reference mask pixel metrics at working resolution (threshold 0.50, boundary tolerance 2 px) using mask_provider=%s; mask metrics are not human-GT mask quality.", provider)
}

func maskDecodeModeNote(mode, provider string) string {
	if mode == crossval.MaskDecodeModeDisabled {
		return "protocol.mask_decode_mode=disabled is an explicit box-only pass: the mask decoder is skipped, vlm_mask_queries/vlm_masks/vlm_mask_decode_ms remain zero and vlm_mask_skip_reason is empty; mask quality must not be inferred from these records. In disabled mode protocol.max_mask_boxes, protocol.mask_decode_chunk_size (MaskDecodeChunkSize) and protocol.mask_decode_threads (MaskDecodeThreads) are recorded compatibility knobs only because no mask decoder session is exercised; protocol.mask_provider must remain the CPU baseline."
	}
	if provider == crossval.MaskProviderCUDA {
		return "protocol.mask_decode_mode=full with protocol.mask_provider=cuda executes the explicit CUDA mask decoder opt-in: the first DecodeMasks call must pass fail-closed EP-assignment plus ORT profiling certification (protocol.mask_certification=cuda-first-decode-profile) before any masks are accepted. MaskDecodeChunkSize bounds Q per run; MaskDecodeThreads controls the session intra-op thread count and is recorded for completeness. For the hybrid CUDA session small chunks are recommended: the Phase 17 probes and Phase 18 smoke runs observed severe super-linear latency and allocation failure at larger Q (Q>=6), whereas chunk_size=1 decodes about 0.15 s/query and remains OOM-safe; larger chunk sizes also change transformer self-attention peer context. records populate vlm_mask_queries/masks/decode_ms unless the safety cap records vlm_mask_skip_reason."
	}
	return "protocol.mask_decode_mode=full with protocol.mask_provider=cpu executes the default FP32 CPU mask decoder path (max_mask_boxes cap, MaskDecodeChunkSize query chunks, MaskDecodeThreads CPU intra-op threads); records populate vlm_mask_queries/masks/decode_ms unless the safety cap records vlm_mask_skip_reason."
}

func maskProviderNote(provider string) string {
	if provider == crossval.MaskProviderCUDA {
		return "protocol.mask_provider=cuda is an explicit opt-in hybrid CUDA mask decoder; protocol.mask_certification=cuda-first-decode-profile records the first-decode fail-closed certification and protocol.mask_parity_tolerance=0.005 records the manifest M6 probability max_abs numerical budget. models.vlm.mask_certified (MaskCertified) reports the observed runtime certification state after the run. CUDA mask probabilities are not byte-identical to the CPU FP32 baseline; do not compare them at the stricter 2e-3 CPU golden tolerance."
	}
	return "protocol.mask_provider=cpu is the default FP32 CPU mask decoder baseline; protocol.mask_certification=cpu-baseline requires no CUDA certification and protocol.mask_parity_tolerance=0.002 records the strict CPU golden parity tolerance. models.vlm.mask_certified (MaskCertified) is always false for the CPU baseline."
}

func maskNumericsText(provider string) string {
	if provider == crossval.MaskProviderCUDA {
		return "CUDA opt-in hybrid mask decoder: first-decode EP-assignment+profile certification is fail-closed; numerical divergence from the CPU FP32 reference is bounded by the manifest M6 probability max_abs budget 0.005 (5e-3) and this report does not claim byte-identical CPU parity. Full mask metrics remain VLM-vs-YOLO pseudo-reference metrics, not human-GT mask quality."
	}
	return "CPU baseline FP32 mask decoder with strict golden parity tolerance 0.002 (2e-3); no CUDA opt-in and no CUDA certification. Full mask metrics remain VLM-vs-YOLO pseudo-reference metrics, not human-GT mask quality."
}

func evalCacheKey(path string, gtBoxes [][4]float64, maskDecodeMode, maskProvider string, maxWidth, maxNewTokens int, seed int64, maxMaskBoxes int) string {
	return fmt.Sprintf("%s|%v|%s|%s|%d|%d|%d|%d", path, gtBoxes, maskDecodeMode, maskProvider, maxWidth, maxNewTokens, seed, maxMaskBoxes)
}

func cloneRecord(rec crossval.Record) crossval.Record {
	out := rec
	out.VLMBoxes = append([][4]float64{}, rec.VLMBoxes...)
	out.VLMMaskBoxesWork = append([][4]float64{}, rec.VLMMaskBoxesWork...)
	out.YOLOBoxes = append([][4]float64{}, rec.YOLOBoxes...)
	out.YOLOMaskBoxesWork = append([][4]float64{}, rec.YOLOMaskBoxesWork...)
	out.MaskPairs = append([]crossval.MaskPair{}, rec.MaskPairs...)
	out.GTBoxes = append([][4]float64{}, rec.GTBoxes...)
	return out
}

func validateVLMPlacement(cfg wevisone.Config, info vlm.ExecutionInfo, maskProvider string) error {
	if string(cfg.Policy) != "require_gpu" || !info.StrictEP || !info.CUDAInitialized || info.Provider != "cuda" || info.VisionProvider != "cuda" || info.DecoderProvider != "cuda" || info.MaskProvider != maskProvider {
		return fmt.Errorf("VLM runtime placement is not the required strict require_gpu setup: policy=%s provider=%s vision=%s embed=%s decoder=%s mask=%s want_mask=%s strict=%t cuda=%t",
			cfg.Policy, info.Provider, info.VisionProvider, info.EmbedProvider, info.DecoderProvider, info.MaskProvider, maskProvider, info.StrictEP, info.CUDAInitialized)
	}
	if cfg.MaskDecodeProvider != maskProvider {
		return fmt.Errorf("VLM configured MaskDecodeProvider=%q does not match requested mask provider %q", cfg.MaskDecodeProvider, maskProvider)
	}
	return nil
}

func validateMaskOptions(mode string, maxMaskBoxes, chunkSize, threads int, provider string) error {
	if !crossval.ValidMaskDecodeMode(mode) {
		return fmt.Errorf("invalid -mask-decode %q (want full or disabled)", mode)
	}
	if !crossval.ValidMaskProvider(provider) {
		return fmt.Errorf("invalid -mask-provider %q (want cpu or cuda)", provider)
	}
	if provider == crossval.MaskProviderCUDA && mode == crossval.MaskDecodeModeDisabled {
		return fmt.Errorf("invalid -mask-provider %q with -mask-decode %q (CUDA opt-in requires full mask decode)", provider, mode)
	}
	if maxMaskBoxes <= 0 {
		return fmt.Errorf("invalid -max-mask-boxes %d (want > 0)", maxMaskBoxes)
	}
	if chunkSize <= 0 {
		return fmt.Errorf("invalid -mask-chunk-size %d (want > 0)", chunkSize)
	}
	if threads < 0 {
		return fmt.Errorf("invalid -mask-threads %d (want >= 0)", threads)
	}
	return nil
}

func runExamples(ctx context.Context, eng *wevisone.Engine, seg *yolo26.SegEngine, dir string, maxWidth, maxNewTokens int, seed int64, progressEvery, maxMaskBoxes int, maskDecodeMode string) (crossval.Dataset, error) {
	files := []string{"person.jpg", "ship.jpg", "test.png"}
	records := make([]crossval.Record, 0, len(files))
	for i, file := range files {
		path := filepath.Join(dir, file)
		if _, err := os.Stat(path); err != nil {
			return crossval.Dataset{}, fmt.Errorf("example %s: %w", file, err)
		}
		rec := evalOne(ctx, eng, seg, file, path, nil, maxWidth, maxNewTokens, seed, maxMaskBoxes, maskDecodeMode)
		if rec.Error != "" {
			fmt.Fprintf(os.Stderr, "crossval: examples %s error: %s\n", file, rec.Error)
		}
		records = append(records, rec)
		if progressEvery > 0 && (i+1)%progressEvery == 0 {
			fmt.Fprintf(os.Stderr, "crossval: examples %d/%d\n", i+1, len(files))
		}
	}
	ds := crossval.Dataset{
		Name: "examples",
		Kind: crossval.KindExamples,
		Provenance: crossval.DatasetProvenance{
			ImageDir:        filepath.ToSlash(filepath.Clean(dir)),
			AvailableImages: len(files),
			SelectedImages:  len(records),
			SelectionMethod: crossval.SelectionFixedExamples,
			RequestedLimit:  0,
			GTFiles:         []crossval.GTFileProvenance{},
		},
		Records: records,
		Summary: crossval.Summarize(crossval.KindExamples, records),
	}
	return ds, nil
}

func runRevisedSet(ctx context.Context, eng *wevisone.Engine, seg *yolo26.SegEngine, name, imageDir string, gts []*gtFile, limit, maxWidth, maxNewTokens int, seed int64, progressEvery, maxMaskBoxes int, maskDecodeMode, maskProvider string, cache map[string]crossval.Record) (crossval.Dataset, error) {
	boxesByFile := map[string][][4]float64{}
	provFiles := make([]crossval.GTFileProvenance, 0, len(gts))
	for _, gt := range gts {
		if gt == nil {
			return crossval.Dataset{}, fmt.Errorf("dataset %s: nil GT file", name)
		}
		provFiles = append(provFiles, gt.provenance())
		for file, boxes := range gt.Boxes {
			if _, exists := boxesByFile[file]; exists {
				return crossval.Dataset{}, fmt.Errorf("dataset %s: duplicate GT file key %q across sources", name, file)
			}
			boxesByFile[file] = boxes
		}
	}
	allFiles := make([]string, 0, len(boxesByFile))
	for file := range boxesByFile {
		allFiles = append(allFiles, file)
	}
	sort.Strings(allFiles)
	selected := allFiles
	method := crossval.SelectionAllSorted
	if limit > 0 && limit < len(allFiles) {
		selected = selectEvenlySpaced(allFiles, limit)
		method = crossval.SelectionEvenlySpaced
	}
	records := make([]crossval.Record, 0, len(selected))
	for i, file := range selected {
		path := filepath.Join(imageDir, file)
		if _, err := os.Stat(path); err != nil {
			return crossval.Dataset{}, fmt.Errorf("dataset %s image %s: %w", name, file, err)
		}
		key := evalCacheKey(path, boxesByFile[file], maskDecodeMode, maskProvider, maxWidth, maxNewTokens, seed, maxMaskBoxes)
		var rec crossval.Record
		cached := false
		if cache != nil {
			if prev, ok := cache[key]; ok {
				rec = cloneRecord(prev)
				cached = true
			}
		}
		if !cached {
			rec = evalOne(ctx, eng, seg, file, path, boxesByFile[file], maxWidth, maxNewTokens, seed, maxMaskBoxes, maskDecodeMode)
			if cache != nil {
				cache[key] = cloneRecord(rec)
			}
		}
		if !cached && progressEvery > 0 && (i+1)%progressEvery == 0 {
			fmt.Fprintf(os.Stderr, "crossval: %s %d/%d\n", name, i+1, len(selected))
		}
		if rec.Error != "" {
			fmt.Fprintf(os.Stderr, "crossval: %s %s error: %s\n", name, file, rec.Error)
		}
		records = append(records, rec)
	}
	ds := crossval.Dataset{
		Name: name,
		Kind: crossval.KindRevisedGT,
		Provenance: crossval.DatasetProvenance{
			ImageDir:        filepath.ToSlash(filepath.Clean(imageDir)),
			AvailableImages: len(allFiles),
			SelectedImages:  len(records),
			SelectionMethod: method,
			RequestedLimit:  limit,
			GTFiles:         provFiles,
		},
		Records: records,
		Summary: crossval.Summarize(crossval.KindRevisedGT, records),
	}
	return ds, nil
}

func evalOne(ctx context.Context, eng *wevisone.Engine, seg *yolo26.SegEngine, file, path string, gtBoxes [][4]float64, maxWidth, maxNewTokens int, seed int64, maxMaskBoxes int, maskDecodeMode string) crossval.Record {
	rec := crossval.Record{
		File:              file,
		GTBoxes:           [][4]float64{},
		VLMBoxes:          [][4]float64{},
		VLMMaskBoxesWork:  [][4]float64{},
		YOLOBoxes:         [][4]float64{},
		YOLOMaskBoxesWork: [][4]float64{},
		MaskPairs:         []crossval.MaskPair{},
	}
	if len(gtBoxes) > 0 {
		rec.GTBoxes = append(rec.GTBoxes, gtBoxes...)
	}
	raw, err := os.ReadFile(path)
	if err != nil {
		rec.Error = "read image: " + err.Error()
		return rec
	}
	rec.ImageSHA256 = sha256Hex(raw)
	rec.ImageBytes = len(raw)
	cfgImg, _, err := image.DecodeConfig(bytes.NewReader(raw))
	if err != nil {
		rec.Error = "decode image config: " + err.Error()
		return rec
	}
	rec.SourceWidth, rec.SourceHeight = cfgImg.Width, cfgImg.Height

	tPre := time.Now()
	work, workW, workH, err := eval.PreprocessBenchImage(raw, maxWidth)
	rec.PreprocessMS = round3(msSince(tPre))
	if err != nil {
		rec.Error = "preprocess: " + err.Error()
		return rec
	}
	rec.WorkWidth, rec.WorkHeight, rec.WorkPixels = workW, workH, workW*workH
	rec.Resized = workW != rec.SourceWidth || workH != rec.SourceHeight

	// Run the same official segmentation prompt through the task-layer pieces
	// (BuildPrompt / BuildGenerationChatText / ParseTaskItems / ParseSegBoxes)
	// so pathological high-Q responses can skip the memory-hungry mask decoder
	// explicitly instead of failing the whole record inside RunTask.
	var vlmMasks []*vlm.MaskMap
	tVLM := time.Now()
	userPrompt, promptErr := wevisone.BuildPrompt(string(wevisone.TaskSegmentation), wevisone.PromptOptions{Query: crossval.QueryPerson})
	if promptErr != nil {
		rec.Error = appendErr(rec.Error, "vlm: "+promptErr.Error())
	}
	chatText, chatErr := wevisone.BuildGenerationChatText(userPrompt, true)
	if chatErr != nil {
		rec.Error = appendErr(rec.Error, "vlm: "+chatErr.Error())
	}
	var gen *vlm.GenerationResult
	if rec.Error == "" {
		var vlmErr error
		gen, vlmErr = eng.Generate(ctx, work, vlm.Request{
			Prompt:              chatText,
			MaxNewTokens:        maxNewTokens,
			Temperature:         0,
			Seed:                seed,
			CollectObjectHidden: true,
			CollectMaskFeatures: true,
		})
		if vlmErr != nil {
			rec.Error = appendErr(rec.Error, "vlm: "+vlmErr.Error())
		}
	}
	if gen != nil {
		rec.VLMText = gen.Text
		rec.VLMFinishReason = string(gen.FinishReason)
		rec.VLMImageTokens = gen.Usage.ImageTokens
		rec.VLMPromptTokens = gen.Usage.PromptTokens
		rec.VLMGenerated = gen.Usage.GeneratedTokens
		items := wevisone.ParseTaskItems(gen.Text)
		rec.VLMCount = len(items)
		for _, item := range items {
			if !validNormalizedBox(item.Box) {
				rec.VLMInvalidBoxes++
				continue
			}
			rec.VLMBoxes = append(rec.VLMBoxes, normBoxToPixels(item.Box, rec.SourceWidth, rec.SourceHeight))
		}
		if maskDecodeMode != crossval.MaskDecodeModeDisabled {
			boxes := wevisone.ParseSegBoxes(gen.Text)
			hiddens := gen.ObjectHiddens
			n := len(boxes)
			if len(hiddens) < n {
				n = len(hiddens)
			}
			if n > 0 {
				rec.VLMMaskQueries = n
				boxes = boxes[:n]
				hiddens = hiddens[:n]
				if n > maxMaskBoxes {
					rec.VLMMaskSkipReason = fmt.Sprintf("paired <OBJ> boxes %d exceed configured max_mask_boxes=%d safety cap; mask decoder skipped", n, maxMaskBoxes)
				} else {
					tMask := time.Now()
					masks, derr := eng.DecodeMasks(ctx, vlm.MaskDecodeInput{
						Image:            work,
						Boxes:            boxes,
						ObjectHiddens:    hiddens,
						PremergeFeatures: gen.PremergeFeatures,
					})
					rec.VLMMaskDecodeMS = round3(msSince(tMask))
					if derr != nil {
						rec.Error = appendErr(rec.Error, "vlm: decode masks: "+derr.Error())
					} else {
						for i := range masks {
							m := &masks[i]
							if m.Width != workW || m.Height != workH {
								rec.Error = appendErr(rec.Error, fmt.Sprintf("vlm mask %d dimensions %dx%d do not match working image %dx%d", i, m.Width, m.Height, workW, workH))
								continue
							}
							if !validNormalizedBox(m.Box) {
								rec.Error = appendErr(rec.Error, fmt.Sprintf("vlm mask %d has invalid normalized box %v", i, m.Box))
								continue
							}
							vlmMaskBox := normBoxToPixels(m.Box, workW, workH)
							rec.VLMMaskBoxesWork = append(rec.VLMMaskBoxesWork, vlmMaskBox)
							vlmMasks = append(vlmMasks, m)
						}
						rec.VLMMasks = len(vlmMasks)
					}
				}
			}
		}
	}
	rec.VLMRunMS = round3(msSince(tVLM))

	// Reference YOLO26 segmentation on the same working image.
	tYOLO := time.Now()
	segResults, yoloErr := seg.Predict(work)
	rec.YOLORunMS = round3(msSince(tYOLO))
	if yoloErr != nil {
		rec.Error = appendErr(rec.Error, "yolo_seg: "+yoloErr.Error())
	}
	yoloMasks := make([]*eval.MaskImage, 0, len(segResults))
	for i, sr := range segResults {
		if sr.ClassID != 0 { // person only, matching revised GT person boxes
			continue
		}
		boxWork := rectToBox(sr.Box)
		if boxWork[2] <= boxWork[0] || boxWork[3] <= boxWork[1] {
			continue
		}
		rec.YOLOBoxes = append(rec.YOLOBoxes, scaleBoxTo(workW, workH, rec.SourceWidth, rec.SourceHeight, boxWork))
		rec.YOLOMasks++
		if sr.Mask == nil {
			rec.Error = appendErr(rec.Error, fmt.Sprintf("yolo seg %d has nil mask", i))
			continue
		}
		mi, err := eval.MaskFromImage(sr.Mask)
		if err != nil {
			rec.Error = appendErr(rec.Error, fmt.Sprintf("yolo seg %d mask: %v", i, err))
			continue
		}
		if mi.Width != workW || mi.Height != workH {
			rec.Error = appendErr(rec.Error, fmt.Sprintf("yolo seg %d mask dimensions %dx%d do not match working image %dx%d", i, mi.Width, mi.Height, workW, workH))
			continue
		}
		rec.YOLOMaskBoxesWork = append(rec.YOLOMaskBoxesWork, boxWork)
		yoloMasks = append(yoloMasks, mi)
	}

	// Match masks by bbox IoU and evaluate pixel overlap. Both mask sets are
	// aligned with their *_mask_boxes_work arrays (the runner drops errored
	// masks from both the boxes and the mask slice together).
	opts := eval.DefaultMaskEvalOptions()
	pairs := eval.MatchPairsOpt(rec.VLMMaskBoxesWork, rec.YOLOMaskBoxesWork, opts.MatchThreshold)
	rec.MaskPairs = make([]crossval.MaskPair, 0, len(pairs))
	for _, p := range pairs {
		if p.Pred < 0 || p.Pred >= len(vlmMasks) || p.GT < 0 || p.GT >= len(yoloMasks) {
			rec.Error = appendErr(rec.Error, fmt.Sprintf("mask pair indices out of range: pred=%d gt=%d", p.Pred, p.GT))
			continue
		}
		mm, err := eval.EvaluateMask(vlmMasks[p.Pred].Probabilities, yoloMasks[p.GT].Probabilities, workW, workH, opts)
		if err != nil {
			rec.Error = appendErr(rec.Error, fmt.Sprintf("mask pair %d/%d: %v", p.Pred, p.GT, err))
			continue
		}
		rec.MaskPairs = append(rec.MaskPairs, crossval.MaskPair{
			VLMIndex:   p.Pred,
			YOLOIndex:  p.GT,
			BoxIOU:     p.IOU,
			MaskIoU:    mm.IoU,
			MaskDice:   mm.Dice,
			MaskMAE:    mm.MAE,
			BoundaryF1: mm.BoundaryF1,
		})
	}
	return rec
}

// loadGTFile loads a revised GT JSON and validates its metadata against its
// boxes map. The one out-of-bounds box in extra402 is intentionally accepted.
func loadGTFile(path string) (*gtFile, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("read GT %s: %w", path, err)
	}
	var gt gtFile
	if err := json.Unmarshal(data, &gt); err != nil {
		return nil, fmt.Errorf("parse GT %s: %w", path, err)
	}
	if len(gt.Boxes) == 0 {
		return nil, fmt.Errorf("GT %s has no boxes map", path)
	}
	if gt.NImages != len(gt.Boxes) {
		return nil, fmt.Errorf("GT %s n_images=%d does not match boxes map count=%d", path, gt.NImages, len(gt.Boxes))
	}
	total, empty := 0, 0
	for file, boxes := range gt.Boxes {
		total += len(boxes)
		if len(boxes) == 0 {
			empty++
		}
		for i, b := range boxes {
			if !validPositiveBox(b) || !finiteBox(b) {
				return nil, fmt.Errorf("GT %s file %s box[%d]=%v is invalid", path, file, i, b)
			}
		}
	}
	if gt.NBoxes != total {
		return nil, fmt.Errorf("GT %s n_boxes=%d does not match boxes total=%d", path, gt.NBoxes, total)
	}
	if gt.NEmpty != empty {
		return nil, fmt.Errorf("GT %s n_empty=%d does not match empty files=%d", path, gt.NEmpty, empty)
	}
	gt.path = path
	gt.sha256 = sha256Hex(data)
	return &gt, nil
}

func (g *gtFile) provenance() crossval.GTFileProvenance {
	return crossval.GTFileProvenance{
		Path:        filepath.ToSlash(g.path),
		SHA256:      g.sha256,
		GeneratedAt: g.GeneratedAt,
		Source:      g.Source,
		Dataset:     g.Dataset,
		Images:      g.NImages,
		Boxes:       g.NBoxes,
		Empty:       g.NEmpty,
	}
}

func loadBaselines(root string) ([]crossval.Baseline, error) {
	if root == "" {
		return nil, fmt.Errorf("empty sibling results root")
	}
	var out []crossval.Baseline

	add := func(name, rel string, build func(*siblingSummary) (program, version, generatedAt, dataset string, n, gt int, metrics map[string]float64, notes []string, err error)) error {
		path := filepath.Join(root, filepath.FromSlash(rel))
		data, err := os.ReadFile(path)
		if err != nil {
			return fmt.Errorf("read baseline %s: %w", path, err)
		}
		var sum siblingSummary
		if err := json.Unmarshal(data, &sum); err != nil {
			return fmt.Errorf("parse baseline %s: %w", path, err)
		}
		program, version, generatedAt, dataset, n, gt, metrics, notes, err := build(&sum)
		if err != nil {
			return fmt.Errorf("baseline %s: %w", name, err)
		}
		if metrics == nil {
			metrics = map[string]float64{}
		}
		out = append(out, crossval.Baseline{
			Name:        name,
			Path:        filepath.ToSlash(rel),
			SHA256:      sha256Hex(data),
			Program:     program,
			Version:     version,
			GeneratedAt: generatedAt,
			Dataset:     dataset,
			NImages:     n,
			GTPersons:   gt,
			Metrics:     metrics,
			Notes:       notes,
		})
		return nil
	}

	if err := add("wevis_cap_val602/count_box", "wevis_cap_val602_rerun/summary.json", func(s *siblingSummary) (string, string, string, string, int, int, map[string]float64, []string, error) {
		o := s.Count.Overall
		if o.BoxDetection == nil {
			return "", "", "", "", 0, 0, nil, nil, fmt.Errorf("missing count.overall.box_detection")
		}
		m := prfMap(*o.BoxDetection)
		m["count_mae"] = o.MAE
		m["count_rmse"] = o.RMSE
		m["count_exact_rate"] = o.ExactRate
		m["count_within1_rate"] = o.Within1Rate
		m["count_boxes_count_mae"] = o.BoxesCountMAE
		m["count_false_alarm_rate"] = o.FalseAlarmRate
		return s.Program, s.Version, s.GeneratedAt, s.Dataset.SelectedSet, s.Count.Overall.NRecords, o.GTPersons, m, []string{
			"sibling val602 count_box protocol (detection boxes, full 602 images, revised GT 1256 persons, GT boxes rounded to 1 decimal)",
		}, nil
	}); err != nil {
		return nil, err
	}

	if err := add("wevis_cap_val602/segmentation_box", "wevis_cap_val602_rerun/summary.json", func(s *siblingSummary) (string, string, string, string, int, int, map[string]float64, []string, error) {
		seg := s.Segmentation.Overall
		if seg.PersonLevelDetection == nil {
			return "", "", "", "", 0, 0, nil, nil, fmt.Errorf("missing segmentation.overall.person_level_detection")
		}
		m := prfMap(*seg.PersonLevelDetection)
		m["box_coverage_recall"] = seg.BoxCoverageRecall
		m["range_ok_over_all_gt"] = seg.RangeOKOverAllGT
		m["false_mask_on_empty_rate"] = seg.FalseMaskOnEmptyRate
		return s.Program, s.Version, s.GeneratedAt, s.Dataset.SelectedSet, s.Count.Overall.NRecords, s.Count.Overall.GTPersons, m, []string{
			"sibling val602 segmentation person-level box detection (box IoU >= 0.50, full 602 images)",
		}, nil
	}); err != nil {
		return nil, err
	}

	if err := add("wevis_cap_val602/segmentation_mask", "wevis_cap_val602_rerun/summary.json", func(s *siblingSummary) (string, string, string, string, int, int, map[string]float64, []string, error) {
		seg := s.Segmentation.Overall
		if seg.MaskLevelDetection == nil {
			return "", "", "", "", 0, 0, nil, nil, fmt.Errorf("missing segmentation.overall.mask_level_detection")
		}
		m := prfMap(*seg.MaskLevelDetection)
		m["mask_coverage_recall"] = seg.MaskCoverageRecall
		m["mask_precision"] = seg.MaskPrecision
		m["false_mask_on_empty_rate"] = seg.FalseMaskOnEmptyRate
		if st := seg.MatchedMaskStats.MaskBBoxIOUGT; st != nil {
			m["matched_mask_bbox_iou_gt_mean"] = st.Mean
		}
		if st := seg.MatchedMaskStats.OutsideLeak; st != nil {
			m["matched_mask_outside_leak_mean"] = st.Mean
		}
		return s.Program, s.Version, s.GeneratedAt, s.Dataset.SelectedSet, s.Count.Overall.NRecords, s.Count.Overall.GTPersons, m, []string{
			"sibling val602 segmentation mask-level detection against GT person boxes/mask-proxy metrics (matched by mask binary bbox IoU >= 0.50, full 602 images)",
		}, nil
	}); err != nil {
		return nil, err
	}

	if err := add("wevis_llama_val602/count_box", "wevis_llama_val602/summary.json", func(s *siblingSummary) (string, string, string, string, int, int, map[string]float64, []string, error) {
		o := s.Count.Overall
		if o.BoxDetection == nil {
			return "", "", "", "", 0, 0, nil, nil, fmt.Errorf("missing count.overall.box_detection")
		}
		m := prfMap(*o.BoxDetection)
		m["count_mae"] = o.MAE
		m["count_rmse"] = o.RMSE
		m["count_exact_rate"] = o.ExactRate
		m["count_within1_rate"] = o.Within1Rate
		m["count_boxes_count_mae"] = o.BoxesCountMAE
		m["count_false_alarm_rate"] = o.FalseAlarmRate
		return s.Program, s.Version, s.GeneratedAt, s.Dataset.SelectedSet, o.NRecords, o.GTPersons, m, []string{
			"sibling val602 llama-server GGUF count_box baseline (box/protocol proxy, no mask output); prompt/config differs from Go runtime",
		}, nil
	}); err != nil {
		return nil, err
	}

	if err := add("wevis_llama_val602/segmentation_box", "wevis_llama_val602/summary.json", func(s *siblingSummary) (string, string, string, string, int, int, map[string]float64, []string, error) {
		seg := s.Segmentation.Overall
		prf := seg.BoxDetection
		if prf == nil {
			prf = seg.PersonLevelDetection
		}
		if prf == nil {
			return "", "", "", "", 0, 0, nil, nil, fmt.Errorf("missing segmentation.overall box_detection/person_level_detection")
		}
		m := prfMap(*prf)
		m["box_coverage_recall"] = seg.BoxCoverageRecall
		m["false_mask_on_empty_rate"] = seg.FalseMaskOnEmptyRate
		return s.Program, s.Version, s.GeneratedAt, s.Dataset.SelectedSet, s.Count.Overall.NRecords, s.Count.Overall.GTPersons, m, []string{
			"sibling val602 llama-server GGUF segmentation box-level proxy only; llama-server GGUF has no mask decoder so pixel/mask metrics are unavailable",
		}, nil
	}); err != nil {
		return nil, err
	}

	if err := add("review_bench200/WeVisOne-2B", "_review_bench200/summary.json", func(s *siblingSummary) (string, string, string, string, int, int, map[string]float64, []string, error) {
		arm, ok := s.Arms["WeVisOne-2B"]
		if !ok {
			return "", "", "", "", 0, 0, nil, nil, fmt.Errorf("missing arms.WeVisOne-2B")
		}
		return "_review_bench200", "review", s.GeneratedAt, "bench200", s.NImages, s.GTPersons, armMetrics(arm), []string{
			"sibling review bench200 arm: WeVisOne-2B point protocol; GT revised 337 persons; not re-executed",
		}, nil
	}); err != nil {
		return nil, err
	}

	if err := add("review_bench200/Qwen3-VL-4B", "_review_bench200/summary.json", func(s *siblingSummary) (string, string, string, string, int, int, map[string]float64, []string, error) {
		arm, ok := s.Arms["Qwen3-VL-4B"]
		if !ok {
			return "", "", "", "", 0, 0, nil, nil, fmt.Errorf("missing arms.Qwen3-VL-4B")
		}
		return "_review_bench200", "review", s.GeneratedAt, "bench200", s.NImages, s.GTPersons, armMetrics(arm), []string{
			"sibling review bench200 arm: Qwen3-VL-4B JSON protocol; GT revised 337 persons; not re-executed",
		}, nil
	}); err != nil {
		return nil, err
	}

	if err := add("review_bench200/YOLO+Qwen3-VL-4B", "_review_bench200/summary.json", func(s *siblingSummary) (string, string, string, string, int, int, map[string]float64, []string, error) {
		arm, ok := s.Arms["YOLO+Qwen3-VL-4B"]
		if !ok {
			return "", "", "", "", 0, 0, nil, nil, fmt.Errorf("missing arms.YOLO+Qwen3-VL-4B")
		}
		return "_review_bench200", "review", s.GeneratedAt, "bench200", s.NImages, s.GTPersons, armMetrics(arm), []string{
			"sibling review bench200 arm: YOLO+Qwen3-VL-4B cascade; GT revised 337 persons; not re-executed",
		}, nil
	}); err != nil {
		return nil, err
	}

	if err := add("review_bench200_3model/yolo26s", "_review_bench200_3model/summary.json", func(s *siblingSummary) (string, string, string, string, int, int, map[string]float64, []string, error) {
		arm, ok := s.Arms["yolo26s"]
		if !ok {
			return "", "", "", "", 0, 0, nil, nil, fmt.Errorf("missing arms.yolo26s")
		}
		return "_review_bench200_3model", "review", s.GeneratedAt, "bench200", s.NImages, s.GTPersons, armMetrics(arm), []string{
			"sibling review bench200 3-model arm: yolo26s at conf threshold 0.65; GT revised 337 persons; not re-executed",
		}, nil
	}); err != nil {
		return nil, err
	}

	return out, nil
}

type siblingSummary struct {
	Program     string         `json:"program"`
	Version     string         `json:"version"`
	GeneratedAt string         `json:"generated_at"`
	NImages     int            `json:"n_images"`
	GTPersons   int            `json:"gt_persons"`
	Dataset     siblingDataset `json:"dataset"`
	Count       struct {
		Overall struct {
			NRecords       int         `json:"n_records"`
			GTPersons      int         `json:"gt_persons"`
			MAE            float64     `json:"mae"`
			RMSE           float64     `json:"rmse"`
			ExactRate      float64     `json:"exact_rate"`
			Within1Rate    float64     `json:"within1_rate"`
			BoxesCountMAE  float64     `json:"boxes_count_mae"`
			FalseAlarmRate float64     `json:"false_alarm_rate"`
			BoxDetection   *siblingPRF `json:"box_detection"`
		} `json:"overall"`
	} `json:"count"`
	Segmentation struct {
		Overall struct {
			BoxCoverageRecall    float64                 `json:"box_coverage_recall"`
			MaskCoverageRecall   float64                 `json:"mask_coverage_recall"`
			MaskPrecision        float64                 `json:"mask_precision"`
			RangeOKOverAllGT     float64                 `json:"range_ok_over_all_gt"`
			FalseMaskOnEmptyRate float64                 `json:"false_mask_on_empty_rate"`
			PersonLevelDetection *siblingPRF             `json:"person_level_detection"`
			MaskLevelDetection   *siblingPRF             `json:"mask_level_detection"`
			BoxDetection         *siblingPRF             `json:"box_detection"`
			MatchedMaskStats     siblingMatchedMaskStats `json:"matched_mask_stats"`
		} `json:"overall"`
	} `json:"segmentation"`
	Arms map[string]siblingArm `json:"arms"`
}

type siblingPRF struct {
	TP        int     `json:"tp"`
	FP        int     `json:"fp"`
	FN        int     `json:"fn"`
	Precision float64 `json:"precision"`
	Recall    float64 `json:"recall"`
	F1        float64 `json:"f1"`
}

// siblingDataset accepts either a string dataset name (review summaries) or
// an object carrying selected_set (wevis_cap/wevis_llama summaries).
type siblingDataset struct {
	SelectedSet string
}

func (d *siblingDataset) UnmarshalJSON(data []byte) error {
	var name string
	if err := json.Unmarshal(data, &name); err == nil {
		d.SelectedSet = name
		return nil
	}
	var obj struct {
		SelectedSet string `json:"selected_set"`
	}
	if err := json.Unmarshal(data, &obj); err != nil {
		return err
	}
	d.SelectedSet = obj.SelectedSet
	return nil
}

type siblingMatchedMaskStats struct {
	N             int              `json:"n"`
	MaskBBoxIOUGT *siblingMaskStat `json:"mask_bbox_iou_gt"`
	OutsideLeak   *siblingMaskStat `json:"outside_leak"`
	RangeOKRate   float64          `json:"range_ok_rate"`
	LeakLE010Rate float64          `json:"leak_le_0.10_rate"`
}

type siblingMaskStat struct {
	N    int     `json:"n"`
	Mean float64 `json:"mean"`
	P50  float64 `json:"p50"`
	P90  float64 `json:"p90"`
	P95  float64 `json:"p95"`
	Max  float64 `json:"max"`
}

type siblingArm struct {
	TP          int     `json:"tp"`
	FP          int     `json:"fp"`
	FN          int     `json:"fn"`
	Precision   float64 `json:"precision"`
	Recall      float64 `json:"recall"`
	F1          float64 `json:"f1"`
	MissPersons int     `json:"miss_persons"`
	AlertNeg    int     `json:"alert_neg"`
	IOUMed      float64 `json:"iou_med"`
}

func prfMap(p siblingPRF) map[string]float64 {
	return map[string]float64{
		"tp":        float64(p.TP),
		"fp":        float64(p.FP),
		"fn":        float64(p.FN),
		"precision": p.Precision,
		"recall":    p.Recall,
		"f1":        p.F1,
	}
}

func armMetrics(a siblingArm) map[string]float64 {
	m := map[string]float64{
		"tp":        float64(a.TP),
		"fp":        float64(a.FP),
		"fn":        float64(a.FN),
		"precision": a.Precision,
		"recall":    a.Recall,
		"f1":        a.F1,
	}
	if a.IOUMed > 0 {
		m["iou_med"] = a.IOUMed
	}
	if a.MissPersons > 0 {
		m["miss_persons"] = float64(a.MissPersons)
	}
	return m
}

func parseSets(s string) ([]string, error) {
	out := make([]string, 0, 8)
	seen := map[string]bool{}
	for _, part := range strings.Split(s, ",") {
		name := strings.TrimSpace(part)
		if name == "" {
			continue
		}
		switch name {
		case "examples", "bench200", "extra402", "val602":
		default:
			return nil, fmt.Errorf("unknown dataset %q (want examples,bench200,extra402,val602)", name)
		}
		if seen[name] {
			return nil, fmt.Errorf("duplicate dataset %q", name)
		}
		seen[name] = true
		out = append(out, name)
	}
	if len(out) == 0 {
		return nil, fmt.Errorf("empty -sets")
	}
	return out, nil
}

func containsString(xs []string, want string) bool {
	for _, x := range xs {
		if x == want {
			return true
		}
	}
	return false
}

func selectEvenlySpaced(files []string, limit int) []string {
	if limit <= 0 || limit >= len(files) {
		return append([]string(nil), files...)
	}
	if limit == 1 {
		return []string{files[0]}
	}
	out := make([]string, 0, limit)
	for i := 0; i < limit; i++ {
		idx := int(math.Round(float64(i) * float64(len(files)-1) / float64(limit-1)))
		out = append(out, files[idx])
	}
	return out
}

func validNormalizedBox(b [4]float64) bool {
	if math.IsNaN(b[0]) || math.IsNaN(b[1]) || math.IsNaN(b[2]) || math.IsNaN(b[3]) || math.IsInf(b[0], 0) || math.IsInf(b[1], 0) || math.IsInf(b[2], 0) || math.IsInf(b[3], 0) {
		return false
	}
	return b[0] >= 0 && b[1] >= 0 && b[2] <= 1 && b[3] <= 1 && b[2] > b[0] && b[3] > b[1]
}

func normBoxToPixels(b [4]float64, w, h int) [4]float64 {
	return [4]float64{b[0] * float64(w), b[1] * float64(h), b[2] * float64(w), b[3] * float64(h)}
}

func scaleBoxTo(fromW, fromH, toW, toH int, b [4]float64) [4]float64 {
	sx := float64(toW) / float64(fromW)
	sy := float64(toH) / float64(fromH)
	return [4]float64{b[0] * sx, b[1] * sy, b[2] * sx, b[3] * sy}
}

func rectToBox(r image.Rectangle) [4]float64 {
	return [4]float64{float64(r.Min.X), float64(r.Min.Y), float64(r.Max.X), float64(r.Max.Y)}
}

func validPositiveBox(b [4]float64) bool {
	return b[2] > b[0] && b[3] > b[1]
}

func finiteBox(b [4]float64) bool {
	for _, v := range b {
		if math.IsNaN(v) || math.IsInf(v, 0) {
			return false
		}
	}
	return true
}

func appendErr(prev, msg string) string {
	if prev == "" {
		return msg
	}
	return prev + "; " + msg
}

func fileSHA256(path string) (string, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return "", err
	}
	return sha256Hex(data), nil
}

func sha256Hex(data []byte) string {
	sum := sha256.Sum256(data)
	return hex.EncodeToString(sum[:])
}

func msSince(t time.Time) float64 {
	return float64(time.Since(t).Nanoseconds()) / 1e6
}

func round3(v float64) float64 { return math.Round(v*1000) / 1000 }

func envDefault(key, def string) string {
	if v := os.Getenv(key); v != "" {
		return v
	}
	return def
}

func printDatasetSummary(ds crossval.Dataset) {
	s := ds.Summary
	fmt.Fprintf(os.Stderr, "[%s] kind=%s n=%d errors=%d vlm_boxes=%d vlm_masks=%d yolo_boxes=%d yolo_masks=%d mask_pairs=%d | vlm_vs_yolo P=%.3f R=%.3f F1=%.3f | mask mean_iou=%.3f dice=%.3f boundary_f1=%.3f | pre p50=%.1fms vlm p50=%.1fms yolo p50=%.1fms\n",
		ds.Name, ds.Kind, s.Images, s.Errors, s.VLMBoxes, s.VLMMasks, s.YOLOBoxes, s.YOLOMasks, s.MaskPairs,
		s.VLMvsYOLO.Precision, s.VLMvsYOLO.Recall, s.VLMvsYOLO.F1, s.MaskMeanIoU, s.MaskMeanDice, s.MaskMeanBoundaryF1,
		s.PreprocessMSP50, s.VLMRequestMSP50, s.YOLORequestMSP50)
	if s.GTEval != nil {
		g := s.GTEval
		fmt.Fprintf(os.Stderr, "  GT: boxes=%d empty=%d | VLM P=%.3f R=%.3f F1=%.3f TP/FP/FN=%d/%d/%d mIoU=%.3f count_mae=%.3f exact=%.3f false_alarm_imgs=%d | YOLO P=%.3f R=%.3f F1=%.3f TP/FP/FN=%d/%d/%d mIoU=%.3f count_mae=%.3f exact=%.3f false_alarm_imgs=%d\n",
			g.GTBoxes, g.EmptyGTImages,
			g.VLMBoxes.Precision, g.VLMBoxes.Recall, g.VLMBoxes.F1, g.VLMBoxes.TP, g.VLMBoxes.FP, g.VLMBoxes.FN, g.VLMBoxes.MeanIoU, g.VLMCountMAE, g.VLMCountExactRate, g.VLMFalseAlarmImages,
			g.YOLOBoxes.Precision, g.YOLOBoxes.Recall, g.YOLOBoxes.F1, g.YOLOBoxes.TP, g.YOLOBoxes.FP, g.YOLOBoxes.FN, g.YOLOBoxes.MeanIoU, g.YOLOCountMAE, g.YOLOCountExactRate, g.YOLOFalseAlarmImages)
	}
}
