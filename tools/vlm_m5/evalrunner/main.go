// Command evalrunner runs the M5 Detection Benchmark (bench200 / val602)
// against the Go vision/wevisone runtime and writes a JSON report.
//
// This is a Go-native alternative to the Python /e/vlm_bench runner for the
// model path, so CUDA evidence comes from the Go runtime. Preprocessing follows
// the reference contract: resize longest side to width 1280 with area
// interpolation (only when original width > 1280), then JPEG quality 85.
// Metrics use vision/vlm/eval (IoU=0.50, greedy + optimal Hungarian matching).
package main

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"image"
	_ "image/jpeg"
	_ "image/png"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"time"

	"github.com/DavidSche/raven-onnxruntime/vision/vlm"
	"github.com/DavidSche/raven-onnxruntime/vision/vlm/eval"
	"github.com/DavidSche/raven-onnxruntime/vision/wevisone"
)

const (
	maxNewTokens     = 300
	defaultBenchRoot = `D:\D6-45\20260704_D6_0405-yolo-split\bench200`
	defaultValImages = `D:\D6-45\20260704_D6_0405-yolo-split\val\images`
	defaultValLabels = `D:\D6-45\20260704_D6_0405-yolo-split\val\labels`
)

type runtimeEvidence struct {
	ModelDir             string   `json:"model_dir"`
	RequestedVariant     string   `json:"requested_variant"`
	Policy               string   `json:"policy"`
	Provider             string   `json:"provider"`
	VisionProvider       string   `json:"vision_provider"`
	EmbedProvider        string   `json:"embed_provider"`
	DecoderProvider      string   `json:"decoder_provider"`
	MaskProvider         string   `json:"mask_provider,omitempty"`
	StrictEP             bool     `json:"strict_ep"`
	FallbackReason       string   `json:"fallback_reason"`
	ORTReportedVersion   string   `json:"ort_reported_version"`
	CUDAInitialized      bool     `json:"cuda_initialized"`
	Variant              string   `json:"variant"`
	ActivationDType      string   `json:"activation_dtype"`
	ArtifactID           string   `json:"artifact_id"`
	GraphContractVersion string   `json:"graph_contract_version"`
	ModelFamily          string   `json:"model_family"`
	ModelRevision        string   `json:"model_revision"`
	HiddenSize           int      `json:"hidden_size"`
	NumLayers            int      `json:"num_layers"`
	NumAttentionHeads    int      `json:"num_attention_heads"`
	NumKeyValueHeads     int      `json:"num_key_value_heads"`
	HeadDim              int      `json:"head_dim"`
	VocabSize            int      `json:"vocab_size"`
	MaxTextLen           int      `json:"max_text_len"`
	MaxNewTokens         int      `json:"max_new_tokens"`
	MinPixels            int      `json:"min_pixels"`
	MaxPixels            int      `json:"max_pixels"`
	VerifiedTasks        []string `json:"verified_tasks"`
}

type report struct {
	eval.ReportEnvelope
	SchemaVersion   string                            `json:"schema_version"`
	Tool            string                            `json:"tool"`
	GeneratedAt     string                            `json:"generated_at"`
	Protocol        string                            `json:"protocol"`
	Prompt          string                            `json:"prompt"`
	PromptName      string                            `json:"prompt_name"`
	PreprocessWidth int                               `json:"preprocess_width"`
	PreprocessJPEGQ int                               `json:"preprocess_jpeg_quality"`
	MaxNewTokens    int                               `json:"max_new_tokens"`
	Temperature     float32                           `json:"temperature"`
	LoadMS          float64                           `json:"model_load_ms"`
	Runtime         runtimeEvidence                   `json:"runtime"`
	Datasets        map[string]*eval.DetectionSummary `json:"datasets"`
	Notes           []string                          `json:"notes"`
}

func main() {
	datasetsFlag := flag.String("datasets", "bench200,val602", "comma-separated datasets: bench200,val602")
	limit := flag.Int("limit", 0, "limit images per dataset (0 = all, for smoke tests)")
	preWidth := flag.Int("preprocess-width", 1280, "resize images wider than this width (reference contract: 1280)")
	protocol := flag.String("protocol", "native", "output protocol: native (WeVisOne detection task) or json (reference PROMPT_V1 JSON)")
	modelDir := flag.String("model-dir", os.Getenv("RAVEN_VLM_MODEL_DIR"), "VLM artifact directory (default RAVEN_VLM_MODEL_DIR)")
	ortLib := flag.String("ort-lib", os.Getenv("RAVEN_ORT_LIB_PATH"), "ONNX Runtime shared library path")
	variantFlag := flag.String("variant", os.Getenv("RAVEN_VLM_VARIANT"), "artifact variant (empty = manifest active_variant)")
	policyFlag := flag.String("policy", envDefault("RAVEN_VLM_POLICY", string(vlm.ExecutionAuto)), "execution policy: auto|require_gpu|cpu_only")
	skipHash := flag.Bool("skip-hash", os.Getenv("RAVEN_VLM_SKIP_HASH") == "1", "skip manifest file SHA-256 verification")
	allowUnverified := flag.Bool("allow-unverified", os.Getenv("RAVEN_VLM_ALLOW_UNVERIFIED") == "1", "allow unverified variant")
	benchRoot := flag.String("bench-root", defaultBenchRoot, "bench200 directory containing manifest.json and images/")
	valImages := flag.String("val-images", defaultValImages, "val images directory")
	valLabels := flag.String("val-labels", defaultValLabels, "val labels directory")
	outPath := flag.String("out", "tools/vlm_m5/out/m5_detection.json", "output JSON report path")
	includeRecords := flag.Bool("include-records", true, "include per-image records in the JSON report")
	progressEvery := flag.Int("progress-every", 20, "progress print interval")
	failureSampleLimit := flag.Int("failure-sample-limit", eval.DefaultFailureSampleLimit, "max failure samples stored per failure category (0 disables)")
	flag.Parse()

	if *modelDir == "" {
		fmt.Fprintln(os.Stderr, "evalrunner: -model-dir or RAVEN_VLM_MODEL_DIR is required")
		os.Exit(2)
	}
	cfg := wevisone.DefaultConfig()
	cfg.ModelDir = *modelDir
	if *ortLib != "" {
		cfg.OnnxRuntimeLibPath = *ortLib
	}
	cfg.Variant = *variantFlag
	cfg.Policy = vlm.ExecutionPolicy(strings.ToLower(*policyFlag))
	cfg.SkipFileHashVerify = *skipHash
	cfg.AllowUnverified = *allowUnverified
	if err := cfg.Validate(); err != nil {
		fmt.Fprintf(os.Stderr, "evalrunner: invalid config: %v\n", err)
		os.Exit(2)
	}

	fmt.Fprintf(os.Stderr, "evalrunner: loading model %s policy=%s variant=%q\n", cfg.ModelDir, cfg.Policy, cfg.Variant)
	tLoad := time.Now()
	eng, err := wevisone.NewWeVisOneEngine(cfg)
	if err != nil {
		fmt.Fprintf(os.Stderr, "evalrunner: NewWeVisOneEngine: %v\n", err)
		os.Exit(1)
	}
	loadMS := msSince(tLoad)
	defer func() {
		if err := eng.Destroy(); err != nil {
			fmt.Fprintf(os.Stderr, "evalrunner: Destroy: %v\n", err)
		}
	}()

	proto := strings.ToLower(strings.TrimSpace(*protocol))
	if proto != "native" && proto != "json" {
		fmt.Fprintf(os.Stderr, "evalrunner: unknown -protocol %q (want native or json)\n", *protocol)
		os.Exit(2)
	}
	repPrompt := eval.PromptV1
	repPromptName := "v1"
	if proto == "native" {
		repPrompt = "Locate all the instances that match the following description: person."
		repPromptName = "wevisone-native-detection"
	}
	rep := &report{
		SchemaVersion:   "m5-detection-eval-v1",
		Tool:            "tools/vlm_m5/evalrunner",
		GeneratedAt:     time.Now().UTC().Format(time.RFC3339),
		Protocol:        proto,
		Prompt:          repPrompt,
		PromptName:      repPromptName,
		PreprocessWidth: *preWidth,
		PreprocessJPEGQ: eval.PreprocessJPEGQuality,
		MaxNewTokens:    maxNewTokens,
		Temperature:     0,
		LoadMS:          round3(loadMS),
		Datasets:        map[string]*eval.DetectionSummary{},
		Notes: []string{
			"Preprocessing follows /e/vlm_bench: resize width to -preprocess-width when wider (area; reference contract 1280), JPEG Q85; Go JPEG encoder differs slightly from OpenCV.",
			"GT for val602 is loaded from YOLO labels with class==0 only and rounded to 1 decimal, matching /e/vlm_bench/dataset.py.",
			"Primary box metric is optimal Hungarian matching (eval.summary primary_match=opt); greedy is retained for historical comparison.",
			"Latency covers Go preprocess + model generation; prefill_ms is a TTFT proxy excluding first-token sampling; decode_tokens_per_sec_excluding_first uses GeneratedTokens-1 over DecodeDuration.",
			"Report envelope records manifest_sha256, model artifact fingerprint, runtime fingerprint, and up to -failure-sample-limit deterministic samples per failure category.",
		},
	}
	if proto == "native" {
		rep.Notes = append(rep.Notes,
			"WeVisOne-VL-2B is trained on the native WeVisOne response protocol (<ref>/<box>/<OBJ>), so the primary run uses TaskDetection with Query \"person\" and ParseTaskItems; the reference JSON PROMPT_V1 run is recorded separately with -protocol json.",
			"Native run converts normalized 0..1000 coordinates parsed from <box> into pixels on the original image dimensions; GT boxes remain in original pixel space.")
	} else {
		rep.Notes = append(rep.Notes,
			"JSON PROMPT_V1 matches /e/vlm_bench; note that WeVisOne-VL-2B tends to answer its native <ref>/<box> protocol instead of JSON, which yields zero parsed boxes under this protocol.")
	}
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
		fmt.Fprintf(os.Stderr, "evalrunner: report envelope: %v\n", err)
		os.Exit(1)
	}
	rep.ReportEnvelope = envelope
	rep.Runtime = runtimeEvidence{
		ModelDir:             cfg.ModelDir,
		RequestedVariant:     cfg.Variant,
		Policy:               string(cfg.Policy),
		Provider:             exec.Provider,
		VisionProvider:       exec.VisionProvider,
		EmbedProvider:        exec.EmbedProvider,
		DecoderProvider:      exec.DecoderProvider,
		MaskProvider:         exec.MaskProvider,
		StrictEP:             exec.StrictEP,
		FallbackReason:       exec.FallbackReason,
		ORTReportedVersion:   exec.ORTReportedVersion,
		CUDAInitialized:      exec.CUDAInitialized,
		Variant:              exec.Variant,
		ActivationDType:      exec.ActivationDType,
		ArtifactID:           exec.ModelArtifactID,
		GraphContractVersion: exec.GraphContractVersion,
		ModelFamily:          info.ModelFamily,
		ModelRevision:        info.ModelRevision,
		HiddenSize:           info.HiddenSize,
		NumLayers:            info.NumLayers,
		NumAttentionHeads:    info.NumAttentionHeads,
		NumKeyValueHeads:     info.NumKeyValueHeads,
		HeadDim:              info.HeadDim,
		VocabSize:            info.VocabSize,
		MaxTextLen:           info.MaxTextLen,
		MaxNewTokens:         info.MaxNewTokens,
		MinPixels:            info.MinPixels,
		MaxPixels:            info.MaxPixels,
		VerifiedTasks:        info.VerifiedTasks,
	}
	fmt.Fprintf(os.Stderr, "evalrunner: loaded in %.1fms provider=%s strict_ep=%t variant=%s dtype=%s\n",
		loadMS, exec.Provider, exec.StrictEP, exec.Variant, exec.ActivationDType)

	ctx := context.Background()
	for _, name := range strings.Split(*datasetsFlag, ",") {
		name = strings.TrimSpace(name)
		if name == "" {
			continue
		}
		var recs []eval.DetectionRecord
		var missing int
		switch name {
		case "bench200":
			recs, missing, err = runBench(ctx, eng, proto, *benchRoot, *limit, *progressEvery, *preWidth)
		case "val602", "val":
			recs, missing, err = runVal(ctx, eng, proto, *valImages, *valLabels, *limit, *progressEvery, *preWidth)
			if name == "val" {
				name = "val602"
			}
		default:
			err = fmt.Errorf("unknown dataset %q", name)
		}
		if err != nil {
			fmt.Fprintf(os.Stderr, "evalrunner: dataset %s: %v\n", name, err)
			os.Exit(1)
		}
		sum := eval.AggregateDetection(name, recs, false)
		sum.Prompt = repPromptName
		sum.DatasetStats.MissingLabels = missing
		if *includeRecords {
			sum.Records = recs
		}
		rep.Datasets[name] = sum
		rep.FailureSamples = append(rep.FailureSamples, eval.SelectFailureSamples(name, recs, *failureSampleLimit)...)
		printSummary(sum)
	}

	if err := os.MkdirAll(filepath.Dir(*outPath), 0o755); err != nil {
		fmt.Fprintf(os.Stderr, "evalrunner: mkdir out: %v\n", err)
		os.Exit(1)
	}
	data, err := json.MarshalIndent(rep, "", " ")
	if err != nil {
		fmt.Fprintf(os.Stderr, "evalrunner: marshal report: %v\n", err)
		os.Exit(1)
	}
	if err := os.WriteFile(*outPath, append(data, '\n'), 0o644); err != nil {
		fmt.Fprintf(os.Stderr, "evalrunner: write report: %v\n", err)
		os.Exit(1)
	}
	fmt.Fprintf(os.Stderr, "evalrunner: wrote %s\n", *outPath)
}

func envDefault(key, def string) string {
	if v := os.Getenv(key); v != "" {
		return v
	}
	return def
}

func msSince(t time.Time) float64 { return round3(float64(time.Since(t).Nanoseconds()) / 1e6) }

func round3(v float64) float64 { return math.Round(v*1000) / 1000 }

func round1(v float64) float64 { return math.Round(v*10) / 10 }

func printSummary(s *eval.DetectionSummary) {
	o := s.Optimal
	g := s.Greedy
	fmt.Fprintf(os.Stderr, "[%s] n=%d gt=%d pred=%d | OPT P=%.2f%% R=%.2f%% F1=%.2f%% TP/FP/FN=%d/%d/%d | greedy F1=%.2f%% | count_exact=%.1f%% MAE=%.2f clean=%.1f%% errors=%d | wall p50=%.1fms p95=%.1fms image_tokens p50=%.0f\n",
		s.Dataset, s.N, s.GTTotal, s.PredTotal,
		o.Precision*100, o.Recall*100, o.F1*100, o.TP, o.FP, o.FN,
		g.F1*100, s.CountExactRate*100, s.CountMAE, s.FormatCleanRate*100, s.Errors,
		s.WallMS.P50, s.WallMS.P95, s.ImageTokens.P50)
	fmt.Fprintf(os.Stderr, "  size recall opt: small=%.1f%% (%d/%d) medium=%.1f%% (%d/%d) large=%.1f%% (%d/%d) | emptyGT=%d emptyPred=%d emptyPredRate=%.1f%%\n",
		s.SizeRecall.Small.RecallOptimal*100, s.SizeRecall.Small.TPOptimal, s.SizeRecall.Small.GTTotal,
		s.SizeRecall.Medium.RecallOptimal*100, s.SizeRecall.Medium.TPOptimal, s.SizeRecall.Medium.GTTotal,
		s.SizeRecall.Large.RecallOptimal*100, s.SizeRecall.Large.TPOptimal, s.SizeRecall.Large.GTTotal,
		s.EmptyGTImages, s.EmptyPred, s.EmptyPredRate*100)
}

func genConfig() vlm.Request {
	return vlm.Request{MaxNewTokens: maxNewTokens, Temperature: 0}
}

func evalOne(ctx context.Context, eng *wevisone.Engine, proto, path string, id int, file string, w, h int, gt [][4]float64, scene string, priority bool, cls, vl map[string]any, maxWidth int) eval.DetectionRecord {
	rec := eval.DetectionRecord{
		ID: id, File: file, Scene: scene, Priority: priority,
		W: w, H: h, GT: gt, GTCount: len(gt), Cls: cls, VL: vl,
	}
	tPre := time.Now()
	img, workW, workH, err := eval.PreprocessBenchFile(path, maxWidth)
	rec.WorkW, rec.WorkH = workW, workH
	rec.Model.PreprocessMS = round3(float64(time.Since(tPre).Nanoseconds()) / 1e6)
	if err != nil {
		rec.Error = "preprocess: " + err.Error()
		rec.Parsed = eval.ParseResponse("", w, h)
		rec.Model.WallMS = rec.Model.PreprocessMS
		return rec
	}
	tGen := time.Now()
	var raw string
	var finish vlm.FinishReason
	var usage vlm.Usage
	var tokenCount int
	var genErr error
	if proto == "native" {
		var res *wevisone.TaskResult
		res, genErr = eng.RunTask(ctx, img, wevisone.TaskDetection, wevisone.TaskRequest{Query: "person", Generation: genConfig()})
		if res != nil && res.Raw != nil {
			raw = res.Raw.Text
			finish = res.Raw.FinishReason
			usage = res.Raw.Usage
			tokenCount = len(res.Raw.TokenIDs)
		}
	} else {
		var res *vlm.GenerationResult
		res, genErr = eng.RunPrompt(ctx, img, eval.PromptV1, genConfig())
		if res != nil {
			raw = res.Text
			finish = res.FinishReason
			usage = res.Usage
			tokenCount = len(res.TokenIDs)
		}
	}
	rec.Model.WallMS = round3(rec.Model.PreprocessMS + float64(time.Since(tGen).Nanoseconds())/1e6)
	if genErr != nil {
		rec.Error = genErr.Error()
		rec.Content = ""
		if proto == "native" {
			rec.Parsed = &eval.Parsed{Fmt: "none", Issues: []string{"generation_error"}}
		} else {
			rec.Parsed = eval.ParseResponse("", w, h)
		}
		rec.PredPixels = rec.Parsed.ToPixels(w, h)
		rec.PredCount = len(rec.PredPixels)
		ev := eval.EvaluateImage(rec.PredPixels, rec.GT, eval.IOUTh)
		rec.Eval = &ev
		return rec
	}
	rec.Content = raw
	rec.Finish = string(finish)
	rec.Truncated = finish == vlm.FinishMaxTokens
	rec.Model.ImageTokens = usage.ImageTokens
	rec.Model.PromptTokens = usage.PromptTokens
	rec.Model.GeneratedTokens = usage.GeneratedTokens
	rec.Model.TokenCount = tokenCount
	rec.Model.PrefillMS = round3(float64(usage.PrefillDuration.Nanoseconds()) / 1e6)
	rec.Model.DecodeMS = round3(float64(usage.DecodeDuration.Nanoseconds()) / 1e6)
	var p *eval.Parsed
	if proto == "native" {
		items := wevisone.ParseTaskItems(raw)
		boxes := make([]eval.Box, 0, len(items))
		for _, it := range items {
			if it.Box[2] > it.Box[0] && it.Box[3] > it.Box[1] &&
				it.Box[0] >= 0 && it.Box[1] >= 0 && it.Box[2] <= 1 && it.Box[3] <= 1 {
				boxes = append(boxes, eval.Box{it.Box[0], it.Box[1], it.Box[2], it.Box[3]})
			}
		}
		p = &eval.Parsed{
			Boxes:    boxes,
			Count:    len(boxes),
			HasCount: true,
			Fmt:      "native",
			Clean:    wevisone.ResponseSyntaxOK(raw),
		}
	} else {
		p = eval.ParseResponse(raw, w, h)
	}
	rec.Parsed = p
	rec.PredPixels = p.ToPixels(w, h)
	rec.PredCount = len(rec.PredPixels)
	ev := eval.EvaluateImage(rec.PredPixels, rec.GT, eval.IOUTh)
	rec.Eval = &ev
	return rec
}

func runBench(ctx context.Context, eng *wevisone.Engine, proto, root string, limit, progressEvery, maxWidth int) ([]eval.DetectionRecord, int, error) {
	manifest := filepath.Join(root, "manifest.json")
	items, err := eval.LoadBenchManifest(manifest)
	if err != nil {
		return nil, 0, err
	}
	sort.SliceStable(items, func(i, j int) bool { return items[i].File < items[j].File })
	if limit > 0 && limit < len(items) {
		items = items[:limit]
	}
	recs := make([]eval.DetectionRecord, 0, len(items))
	start := time.Now()
	for i, it := range items {
		path, err := eval.ResolveBenchImage(root, it.File)
		if err != nil {
			recs = append(recs, evalOne(ctx, eng, proto, "", it.ID, it.File, it.W, it.H, it.GT, it.Scene, it.Priority, it.Cls, it.VL, maxWidth))
			recs[len(recs)-1].Error = err.Error()
		} else {
			recs = append(recs, evalOne(ctx, eng, proto, path, it.ID, it.File, it.W, it.H, it.GT, it.Scene, it.Priority, it.Cls, it.VL, maxWidth))
		}
		if progressEvery > 0 && ((i+1)%progressEvery == 0 || i+1 == len(items)) {
			el := time.Since(start).Seconds()
			fmt.Fprintf(os.Stderr, "[bench200] %d/%d %.2fs/img pred=%d err=%q remaining~%.1fmin\n",
				i+1, len(items), el/float64(i+1), recs[len(recs)-1].PredCount, recs[len(recs)-1].Error,
				el/float64(i+1)*float64(len(items)-i-1)/60)
		}
	}
	return recs, 0, nil
}

func runVal(ctx context.Context, eng *wevisone.Engine, proto, imagesDir, labelsDir string, limit, progressEvery, maxWidth int) ([]eval.DetectionRecord, int, error) {
	files, err := eval.ListImageFiles(imagesDir)
	if err != nil {
		return nil, 0, err
	}
	if limit > 0 && limit < len(files) {
		files = files[:limit]
	}
	recs := make([]eval.DetectionRecord, 0, len(files))
	missing := 0
	start := time.Now()
	for i, name := range files {
		path := filepath.Join(imagesDir, name)
		w, h, err := imageSize(path)
		if err != nil {
			recs = append(recs, eval.DetectionRecord{File: name, Error: "image size: " + err.Error(), Parsed: eval.ParseResponse("", 1, 1)})
			continue
		}
		labelPath := eval.LabelPathForImage(labelsDir, path)
		var gt [][4]float64
		if _, statErr := os.Stat(labelPath); statErr != nil {
			missing++
		} else {
			boxes, err := eval.LoadYOLOLabelFile(labelPath, w, h)
			if err != nil {
				recs = append(recs, evalOne(ctx, eng, proto, "", i, name, w, h, nil, "", false, nil, nil, maxWidth))
				recs[len(recs)-1].Error = err.Error()
				continue
			}
			for _, b := range boxes {
				if b.Class != 0 {
					continue
				}
				gt = append(gt, [4]float64{round1(b.Box[0]), round1(b.Box[1]), round1(b.Box[2]), round1(b.Box[3])})
			}
		}
		recs = append(recs, evalOne(ctx, eng, proto, path, i, name, w, h, gt, "", false, nil, nil, maxWidth))
		if progressEvery > 0 && ((i+1)%progressEvery == 0 || i+1 == len(files)) {
			el := time.Since(start).Seconds()
			fmt.Fprintf(os.Stderr, "[val602] %d/%d %.2fs/img pred=%d err=%q remaining~%.1fmin\n",
				i+1, len(files), el/float64(i+1), recs[len(recs)-1].PredCount, recs[len(recs)-1].Error,
				el/float64(i+1)*float64(len(files)-i-1)/60)
		}
	}
	return recs, missing, nil
}

func imageSize(path string) (int, int, error) {
	f, err := os.Open(path)
	if err != nil {
		return 0, 0, err
	}
	defer func() { _ = f.Close() }()
	cfg, _, err := image.DecodeConfig(f)
	if err != nil {
		return 0, 0, err
	}
	return cfg.Width, cfg.Height, nil
}
