// Command cocoseg runs a reproducible human-annotated COCO validation subset
// segmentation evaluation for WeVisOne-VL-2B on the locally staged 96 COCO
// val2017 images (category person). It emits the m28-coco-person-seg-v1 report
// validated by tools/vlm_m28/cocosegcheck.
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
	_ "image/jpeg"
	_ "image/png"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"time"

	"github.com/DavidSche/raven-onnxruntime/tools/vlm_m28/internal/cocomask"
	"github.com/DavidSche/raven-onnxruntime/tools/vlm_m28/internal/cocosegresult"
	"github.com/DavidSche/raven-onnxruntime/vision/vlm"
	"github.com/DavidSche/raven-onnxruntime/vision/vlm/eval"
	"github.com/DavidSche/raven-onnxruntime/vision/wevisone"
)

const (
	defaultVLMConfig   = "models/vlm/wevisone-vl-2b-onnx"
	defaultImagesDir   = "models/coco/val2017"
	defaultAnnotations = "models/coco/annotations/instances_val2017.json"
	defaultOut         = "tools/vlm_m28/out/coco_person_seg_staged96.json"
	cocoPersonCategory = 1
	runtimeEnvelopePx  = vlm.DefaultSafeMaxImagePixels
)

type cocoImage struct {
	ID       int64  `json:"id"`
	FileName string `json:"file_name"`
	Width    int    `json:"width"`
	Height   int    `json:"height"`
}

type cocoSegmentation struct {
	Polygons [][]float64
	RLE      bool
}

// UnmarshalJSON accepts COCO polygon-list segmentations ([x,y,...] or
// [[x,y,...],...]) and records RLE dicts without failing the whole annotation
// decode; selected person non-crowd annotations must still be polygon lists.
func (s *cocoSegmentation) UnmarshalJSON(data []byte) error {
	trimmed := bytes.TrimSpace(data)
	if len(trimmed) == 0 || bytes.Equal(trimmed, []byte("null")) {
		return nil
	}
	switch trimmed[0] {
	case '{':
		s.RLE = true
		return nil
	case '[':
		var raw []json.RawMessage
		if err := json.Unmarshal(trimmed, &raw); err != nil {
			return err
		}
		if len(raw) == 0 {
			return nil
		}
		first := bytes.TrimSpace(raw[0])
		if len(first) > 0 && first[0] == '[' {
			s.Polygons = make([][]float64, 0, len(raw))
			for _, r := range raw {
				var ring []float64
				if err := json.Unmarshal(r, &ring); err != nil {
					return fmt.Errorf("polygon ring: %w", err)
				}
				s.Polygons = append(s.Polygons, ring)
			}
			return nil
		}
		var flat []float64
		if err := json.Unmarshal(trimmed, &flat); err != nil {
			return fmt.Errorf("flat polygon: %w", err)
		}
		s.Polygons = [][]float64{flat}
		return nil
	default:
		return fmt.Errorf("unsupported segmentation encoding")
	}
}

type cocoAnnotation struct {
	ID           int64            `json:"id"`
	ImageID      int64            `json:"image_id"`
	CategoryID   int64            `json:"category_id"`
	BBox         [4]float64       `json:"bbox"`
	Segmentation cocoSegmentation `json:"segmentation"`
	IsCrowd      int              `json:"iscrowd"`
}

type cocoFile struct {
	Images      []cocoImage      `json:"images"`
	Annotations []cocoAnnotation `json:"annotations"`
}

type gtInstance struct {
	ID       int64
	Box      [4]float64
	Polygons [][]float64
}

type datasetEntry struct {
	File    string
	Raw     []byte
	SHA256  string
	Bytes   int
	SourceW int
	SourceH int
	GT      []gtInstance
}

func main() {
	var (
		modelDir        = flag.String("model-dir", envDefault("RAVEN_VLM_MODEL_DIR", defaultVLMConfig), "WeVisOne ONNX model directory")
		ortLib          = flag.String("ort-lib", envDefault("RAVEN_ORT_LIB_PATH", ""), "ONNX Runtime shared library path (empty uses ort default)")
		variant         = flag.String("variant", envDefault("RAVEN_VLM_VARIANT", "fp16"), "VLM variant")
		policy          = flag.String("policy", envDefault("RAVEN_VLM_POLICY", "require_gpu"), "execution policy")
		skipHash        = flag.Bool("skip-hash", envDefault("RAVEN_VLM_SKIP_HASH", "0") == "1", "skip model file hash verification")
		allowUnverified = flag.Bool("allow-unverified", envDefault("RAVEN_VLM_ALLOW_UNVERIFIED", "0") == "1", "allow unverified variant")
		imagesDir       = flag.String("images-dir", defaultImagesDir, "directory containing the staged COCO val2017 images")
		annPath         = flag.String("ann", defaultAnnotations, "COCO instances_val2017.json annotation path")
		outPath         = flag.String("out", defaultOut, "output report JSON path")
		maxWidth        = flag.Int("max-width", cocosegresult.DefaultMaxWidth, "declared preprocessing max width")
		maxNewTokens    = flag.Int("max-new-tokens", cocosegresult.DefaultMaxNew, "VLM max new tokens")
		seed            = flag.Int64("seed", cocosegresult.DefaultSeed, "VLM sampling seed (temperature 0)")
		limit           = flag.Int("limit", 0, "max selected images (0=all; deterministic sorted prefix)")
		progressEvery   = flag.Int("progress-every", 1, "progress print interval (0 disables)")
	)
	flag.Parse()

	if *maxWidth <= 0 || *maxWidth > 1280 {
		fmt.Fprintf(os.Stderr, "cocoseg: invalid -max-width %d (want 1..1280)\n", *maxWidth)
		os.Exit(2)
	}
	if *maxNewTokens <= 0 {
		fmt.Fprintf(os.Stderr, "cocoseg: invalid -max-new-tokens %d\n", *maxNewTokens)
		os.Exit(2)
	}
	if *limit < 0 {
		fmt.Fprintf(os.Stderr, "cocoseg: invalid -limit %d\n", *limit)
		os.Exit(2)
	}

	entries, datasetInfo, err := loadCOCODataset(*imagesDir, *annPath, *limit)
	if err != nil {
		fmt.Fprintf(os.Stderr, "cocoseg: dataset: %v\n", err)
		os.Exit(1)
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
	cfg.MaskDecodeProvider = vlm.MaskDecodeProviderCPU
	cfg.MaskDecodeChunkSize = cocosegresult.DefaultMaskChunkSize
	cfg.MaskDecodeThreads = cocosegresult.DefaultMaskThreads
	if err := cfg.Validate(); err != nil {
		fmt.Fprintf(os.Stderr, "cocoseg: vlm config: %v\n", err)
		os.Exit(1)
	}
	eng, err := wevisone.NewWeVisOneEngine(cfg)
	if err != nil {
		fmt.Fprintf(os.Stderr, "cocoseg: load VLM: %v\n", err)
		os.Exit(1)
	}
	defer func() {
		if derr := eng.Destroy(); derr != nil {
			fmt.Fprintf(os.Stderr, "cocoseg: destroy VLM engine: %v\n", derr)
		}
	}()
	info := eng.ModelInfo()
	execInfo := eng.ExecutionInfo()
	if err := validateVLMPlacement(cfg, execInfo); err != nil {
		fmt.Fprintf(os.Stderr, "cocoseg: %v\n", err)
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
		fmt.Fprintf(os.Stderr, "cocoseg: build envelope: %v\n", err)
		os.Exit(1)
	}

	ctx := context.Background()
	records := make([]cocosegresult.Record, 0, len(entries))
	tStart := time.Now()
	for i := range entries {
		entry := &entries[i]
		tPre := time.Now()
		work, workW, workH, err := eval.PreprocessBenchImage(entry.Raw, *maxWidth)
		preMS := round3(msSince(tPre))
		if err != nil {
			fmt.Fprintf(os.Stderr, "cocoseg: preprocess %s: %v\n", entry.File, err)
			os.Exit(1)
		}
		if workW*workH > runtimeEnvelopePx {
			fmt.Fprintf(os.Stderr, "cocoseg: %s working pixels %d exceed runtime envelope %d\n", entry.File, workW*workH, runtimeEnvelopePx)
			os.Exit(1)
		}

		gtBoxes := make([][4]float64, len(entry.GT))
		gtIDs := make([]int64, len(entry.GT))
		gtAreas := make([]int, len(entry.GT))
		gtMasks := make([]*eval.MaskImage, len(entry.GT))
		for j := range entry.GT {
			probs, area, rerr := cocomask.RasterizePolygons(entry.GT[j].Polygons, entry.SourceW, entry.SourceH, workW, workH)
			if rerr != nil {
				fmt.Fprintf(os.Stderr, "cocoseg: rasterize %s gt[%d] id=%d: %v\n", entry.File, j, entry.GT[j].ID, rerr)
				os.Exit(1)
			}
			if area <= 0 {
				fmt.Fprintf(os.Stderr, "cocoseg: rasterize %s gt[%d] id=%d produced empty mask for polygon area\n", entry.File, j, entry.GT[j].ID)
				os.Exit(1)
			}
			gtBoxes[j] = entry.GT[j].Box
			gtIDs[j] = entry.GT[j].ID
			gtAreas[j] = area
			gtMasks[j] = &eval.MaskImage{Width: workW, Height: workH, Probabilities: probs}
		}

		rec := cocosegresult.Record{
			File:            entry.File,
			ImageSHA256:     entry.SHA256,
			ImageBytes:      entry.Bytes,
			SourceWidth:     entry.SourceW,
			SourceHeight:    entry.SourceH,
			WorkWidth:       workW,
			WorkHeight:      workH,
			Resized:         workW != entry.SourceW || workH != entry.SourceH,
			PreprocessMS:    preMS,
			GTBoxes:         gtBoxes,
			GTAnnotationIDs: gtIDs,
			GTMaskAreas:     gtAreas,
		}
		rec.Segmentation, rec.MaskInstances = runSegmentation(ctx, eng, work, &rec, gtMasks, *maxNewTokens, *seed)
		records = append(records, rec)
		if *progressEvery > 0 && (i+1)%*progressEvery == 0 {
			fmt.Fprintf(os.Stderr, "cocoseg: %d/%d %s masks=%d gt=%d duration_ms=%.0f elapsed=%s\n",
				i+1, len(entries), entry.File, rec.Segmentation.Masks, len(gtBoxes),
				rec.Segmentation.DurationMS, time.Since(tStart).Round(time.Second))
		}
	}

	counts := cocosegresult.ComputeDatasetCounts(records)
	datasetInfo.Images = len(records)
	datasetInfo.GTImages = counts.GTImages
	datasetInfo.EmptyGTImages = counts.EmptyGTImages
	datasetInfo.GTPersons = counts.GTPersons
	datasetInfo.MaxPersonsPerImage = counts.MaxPersonsPerImage
	datasetInfo.GTMaskPixelsTotal = counts.GTMaskPixelsTotal

	report := &cocosegresult.Report{
		ReportEnvelope: envelope,
		SchemaVersion:  cocosegresult.SchemaVersion,
		Tool:           cocosegresult.ToolName,
		GeneratedAt:    time.Now().UTC().Format(time.RFC3339),
		Dataset:        datasetInfo,
		Protocol: cocosegresult.Protocol{
			Tasks:                 []string{"segmentation"},
			Query:                 cocosegresult.QueryPerson,
			MaxNewTokens:          *maxNewTokens,
			MaxWidth:              *maxWidth,
			JPEGQuality:           cocosegresult.DefaultJPEGQuality,
			Preprocess:            "vision/vlm/eval.PreprocessBenchImage: only images wider than max_width are area-resized, then JPEG Q85 round-trip; runtime envelope max_image_pixels=1478656 must hold for every working image.",
			Temperature:           0,
			Seed:                  *seed,
			MaskThreshold:         cocosegresult.MaskThreshold,
			MaskBoundaryTolerance: cocosegresult.MaskBoundaryTolerance,
			MaskMatchIOU:          cocosegresult.MaskMatchIOU,
			MaskDecodeProvider:    cocosegresult.DefaultMaskProvider,
			MaskDecodeChunkSize:   cocosegresult.DefaultMaskChunkSize,
			MaskDecodeThreads:     cocosegresult.DefaultMaskThreads,
			Rasterization:         cocosegresult.Rasterization,
			Matcher:               "eval.EvaluateMaskInstances (Hungarian max-cardinality max-IoU over binary masks at threshold 0.5 with MatchThreshold 0.5), PRF summed over images then computed; per-image means averaged over matched pairs",
			ResponseProtocol:      "wevisone-native",
		},
		Records: records,
		Limitations: []string{
			fmt.Sprintf("Local COCO val2017 subset: %d staged images, %d decodable/evaluated (%d with person, %d empty, %d person instances), %d excluded as truncated JPEGs for the pure-Go decoder; this is a small human-annotated smoke evaluation, not the full 5000-image COCO val2017 benchmark.",
				datasetInfo.StagedImages, datasetInfo.Images, datasetInfo.GTImages, datasetInfo.EmptyGTImages, datasetInfo.GTPersons, len(datasetInfo.ExcludedImages)),
			"Only COCO category person (category_id=1, iscrowd=0) is evaluated. No other COCO categories, keypoints, COCO mask AP/AR, OCR, referring, counting-point, VQA or matting are covered.",
			"GT masks come from human-annotated COCO polygon segmentations rasterized by the pure-Go scanline even-odd pixel-center convention documented in protocol.rasterization; this is a deterministic binary GT, not pycocotools' polygon rasterization, so mask boundary pixels can differ by at most a small boundary tolerance from COCO's Python tooling.",
			"Segmentation runs through the verified task API Engine.Segment with the manifest-declared CPU mask decoder (chunk size 8, 16 threads). DurationMS includes both VLM generation and mask decoding and is not a pure generation latency benchmark.",
			"Metrics are instance-level optimal matching at IoU>=0.50 with binary threshold 0.50 and 2 px boundary tolerance; PRF is computed from TP/FP/FN summed across images (not official COCO AP).",
			"No model artifact, manifest safety envelope or capability signature is changed; the report is bound to the existing frozen manifest SHA. count_box is not evaluated here and remains undeclared in manifest capabilities.tasks.",
			"Single host/GPU runtime only (Windows x64, NVIDIA RTX 4070 Ti, fp16 strict CUDA placement, CPU mask provider).",
		},
	}
	report.Summary = cocosegresult.Summarize(report.Records)
	if err := cocosegresult.ValidateBasic(report); err != nil {
		fmt.Fprintf(os.Stderr, "cocoseg: report basic validation: %v\n", err)
		os.Exit(1)
	}
	if report.Summary.Errors == 0 {
		if err := cocosegresult.ValidateFull(report); err != nil {
			fmt.Fprintf(os.Stderr, "cocoseg: report full validation: %v\n", err)
			os.Exit(1)
		}
	}

	if err := os.MkdirAll(filepath.Dir(*outPath), 0o755); err != nil {
		fmt.Fprintf(os.Stderr, "cocoseg: mkdir out: %v\n", err)
		os.Exit(1)
	}
	data, err := json.MarshalIndent(report, "", " ")
	if err != nil {
		fmt.Fprintf(os.Stderr, "cocoseg: marshal report: %v\n", err)
		os.Exit(1)
	}
	if err := os.WriteFile(*outPath, append(data, '\n'), 0o644); err != nil {
		fmt.Fprintf(os.Stderr, "cocoseg: write report: %v\n", err)
		os.Exit(1)
	}
	fmt.Fprintf(os.Stderr, "cocoseg: wrote %s: images=%d gt_persons=%d errors=%d masks P=%.4f R=%.4f F1=%.4f mean_iou=%.4f mean_dice=%.4f mean_boundary_f1=%.4f\n",
		*outPath, report.Summary.Images, report.Dataset.GTPersons, report.Summary.Errors,
		report.Summary.MaskDetection.Precision, report.Summary.MaskDetection.Recall, report.Summary.MaskDetection.F1,
		report.Summary.MaskDetection.MeanIoU, report.Summary.MaskDetection.MeanDice, report.Summary.MaskDetection.MeanBoundaryF1)
	if report.Summary.Errors > 0 {
		os.Exit(1)
	}
}

func runSegmentation(ctx context.Context, eng *wevisone.Engine, work image.Image, rec *cocosegresult.Record, gtMasks []*eval.MaskImage, maxNewTokens int, seed int64) (cocosegresult.RunRecord, eval.MaskInstanceResult) {
	out := cocosegresult.RunRecord{Boxes: make([][4]float64, 0)}
	t0 := time.Now()
	res, err := eng.Segment(ctx, work, wevisone.TaskRequest{
		Query: cocosegresult.QueryPerson,
		Generation: vlm.Request{
			MaxNewTokens: maxNewTokens,
			Temperature:  0,
			Seed:         seed,
		},
	})
	out.DurationMS = round3(msSince(t0))
	if err != nil {
		out.Error = err.Error()
		return out, eval.MaskInstanceResult{}
	}
	if res == nil || res.Raw == nil {
		out.Error = "nil segmentation result"
		return out, eval.MaskInstanceResult{}
	}
	out.Text = res.Raw.Text
	out.FinishReason = string(res.Raw.FinishReason)
	out.PromptTokens = res.Raw.Usage.PromptTokens
	out.GeneratedTokens = res.Raw.Usage.GeneratedTokens
	out.ImageTokens = res.Raw.Usage.ImageTokens
	out.ParsedItems = len(res.Items)
	out.Masks = len(res.Masks)

	// Each decoded MaskMap carries the normalized box paired with its hidden
	// state in response order, so prediction indices align exactly with masks.
	predMasks := make([]*eval.MaskImage, 0, len(res.Masks))
	for i := range res.Masks {
		m := &res.Masks[i]
		box, ok := normalizedBoxToSourcePixels(m.Box, rec.SourceWidth, rec.SourceHeight)
		if !ok {
			out.InvalidBoxes++
			continue
		}
		if m.Width != rec.WorkWidth || m.Height != rec.WorkHeight {
			out.Error = fmt.Sprintf("mask[%d] dimensions %dx%d != work %dx%d", i, m.Width, m.Height, rec.WorkWidth, rec.WorkHeight)
			return out, eval.MaskInstanceResult{}
		}
		out.Boxes = append(out.Boxes, box)
		predMasks = append(predMasks, &eval.MaskImage{
			Width:         m.Width,
			Height:        m.Height,
			Probabilities: m.Probabilities,
		})
	}
	out.Count = len(out.Boxes)
	if out.Masks != out.Count {
		out.Error = fmt.Sprintf("segmentation masks=%d valid_boxes=%d mismatch", out.Masks, out.Count)
	}
	if res.Count != len(res.Items) {
		out.Error = appendErr(out.Error, fmt.Sprintf("segmentation result count=%d items=%d mismatch", res.Count, len(res.Items)))
	}
	if out.ParsedItems > out.Count && out.InvalidBoxes == 0 {
		out.InvalidBoxes = out.ParsedItems - out.Count
	}
	if out.ParsedItems < out.Count+out.InvalidBoxes {
		out.Error = appendErr(out.Error, fmt.Sprintf("parsed_items=%d count=%d invalid_boxes=%d inconsistent", out.ParsedItems, out.Count, out.InvalidBoxes))
	}
	if out.Error != "" {
		return out, eval.MaskInstanceResult{}
	}
	inst, eerr := eval.EvaluateMaskInstances(predMasks, gtMasks, eval.DefaultMaskEvalOptions())
	if eerr != nil {
		out.Error = "evaluate masks: " + eerr.Error()
		return out, eval.MaskInstanceResult{}
	}
	return out, inst
}

func appendErr(existing, msg string) string {
	if existing == "" {
		return msg
	}
	return existing + "; " + msg
}

func loadCOCODataset(imagesDir, annPath string, limit int) ([]datasetEntry, cocosegresult.DatasetInfo, error) {
	var info cocosegresult.DatasetInfo
	info.Name = cocosegresult.DatasetName
	info.Source = "COCO 2017 val instances annotations (human-annotated)"
	info.ImageDir = filepath.ToSlash(filepath.Clean(imagesDir))
	info.AnnotationsPath = filepath.ToSlash(filepath.Clean(annPath))
	info.AnnotationFilter = "category_id=1 and iscrowd=0"
	info.CategoryID = cocoPersonCategory
	info.CategoryName = cocosegresult.QueryPerson
	info.ExcludedImages = make([]cocosegresult.ExcludedImage, 0)

	dirEntries, err := os.ReadDir(imagesDir)
	if err != nil {
		return nil, info, fmt.Errorf("read images dir: %w", err)
	}
	files := make([]string, 0, len(dirEntries))
	for _, e := range dirEntries {
		if e.IsDir() {
			continue
		}
		name := e.Name()
		ext := strings.ToLower(filepath.Ext(name))
		if ext == ".jpg" || ext == ".jpeg" || ext == ".png" {
			files = append(files, name)
		}
	}
	sort.Strings(files)
	if len(files) == 0 {
		return nil, info, fmt.Errorf("no images in %s", imagesDir)
	}
	if limit > 0 && limit < len(files) {
		files = files[:limit]
	}
	info.StagedImages = len(files)

	rawAnn, err := os.ReadFile(annPath)
	if err != nil {
		return nil, info, fmt.Errorf("read annotations: %w", err)
	}
	info.AnnotationsSHA256 = sha256Hex(rawAnn)
	var coco cocoFile
	if err := json.Unmarshal(rawAnn, &coco); err != nil {
		return nil, info, fmt.Errorf("decode annotations: %w", err)
	}
	imageByFile := make(map[string]cocoImage, len(coco.Images))
	for _, im := range coco.Images {
		imageByFile[im.FileName] = im
	}
	idToFile := make(map[int64]string, len(files))
	for _, f := range files {
		im, ok := imageByFile[f]
		if !ok {
			return nil, info, fmt.Errorf("staged image %q is not in COCO images list", f)
		}
		idToFile[im.ID] = f
	}
	gtByFile := make(map[string][]gtInstance, len(files))
	for _, a := range coco.Annotations {
		if a.CategoryID != cocoPersonCategory || a.IsCrowd != 0 {
			continue
		}
		file, ok := idToFile[a.ImageID]
		if !ok {
			continue
		}
		if a.ID <= 0 {
			return nil, info, fmt.Errorf("annotation for %s has non-positive id %d", file, a.ID)
		}
		if len(a.BBox) != 4 || a.BBox[2] <= 0 || a.BBox[3] <= 0 {
			return nil, info, fmt.Errorf("annotation id=%d for %s has invalid bbox %v", a.ID, file, a.BBox)
		}
		box := [4]float64{a.BBox[0], a.BBox[1], a.BBox[0] + a.BBox[2], a.BBox[1] + a.BBox[3]}
		for _, v := range box {
			if math.IsNaN(v) || math.IsInf(v, 0) {
				return nil, info, fmt.Errorf("annotation id=%d for %s has non-finite bbox %v", a.ID, file, box)
			}
		}
		if a.Segmentation.RLE || len(a.Segmentation.Polygons) == 0 {
			return nil, info, fmt.Errorf("annotation id=%d for %s: selected person annotation is not a polygon segmentation", a.ID, file)
		}
		polys := make([][]float64, len(a.Segmentation.Polygons))
		for pi, ring := range a.Segmentation.Polygons {
			if len(ring) < 6 || len(ring)%2 != 0 {
				return nil, info, fmt.Errorf("annotation id=%d for %s polygon[%d] invalid coordinate count %d", a.ID, file, pi, len(ring))
			}
			for _, v := range ring {
				if math.IsNaN(v) || math.IsInf(v, 0) {
					return nil, info, fmt.Errorf("annotation id=%d for %s polygon[%d] has non-finite coordinate", a.ID, file, pi)
				}
			}
			polys[pi] = ring
		}
		gtByFile[file] = append(gtByFile[file], gtInstance{ID: a.ID, Box: box, Polygons: polys})
	}

	entries := make([]datasetEntry, 0, len(files))
	for _, f := range files {
		raw, err := os.ReadFile(filepath.Join(imagesDir, f))
		if err != nil {
			return nil, info, fmt.Errorf("read staged image %s: %w", f, err)
		}
		img, _, err := image.Decode(bytes.NewReader(raw))
		if err != nil {
			info.ExcludedImages = append(info.ExcludedImages, cocosegresult.ExcludedImage{
				File:   f,
				SHA256: sha256Hex(raw),
				Bytes:  len(raw),
				Reason: "Go image/jpeg decode failed (staged JPEG truncated): " + err.Error(),
			})
			continue
		}
		bounds := img.Bounds()
		sw, sh := bounds.Dx(), bounds.Dy()
		gt := gtByFile[f]
		if gt == nil {
			gt = make([]gtInstance, 0)
		}
		sort.Slice(gt, func(i, j int) bool {
			for k := 0; k < 4; k++ {
				if gt[i].Box[k] != gt[j].Box[k] {
					return gt[i].Box[k] < gt[j].Box[k]
				}
			}
			return gt[i].ID < gt[j].ID
		})
		for _, g := range gt {
			if !validSourceBox(g.Box, sw, sh) {
				return nil, info, fmt.Errorf("annotation id=%d box=%v invalid for image %s %dx%d", g.ID, g.Box, f, sw, sh)
			}
		}
		if len(gt) > 0 {
			info.GTImages++
			info.GTPersons += len(gt)
			if len(gt) > info.MaxPersonsPerImage {
				info.MaxPersonsPerImage = len(gt)
			}
		} else {
			info.EmptyGTImages++
		}
		entries = append(entries, datasetEntry{
			File:    f,
			Raw:     raw,
			SHA256:  sha256Hex(raw),
			Bytes:   len(raw),
			SourceW: sw,
			SourceH: sh,
			GT:      gt,
		})
	}
	info.Images = len(entries)
	return entries, info, nil
}

func normalizedBoxToSourcePixels(b [4]float64, w, h int) ([4]float64, bool) {
	for _, v := range b {
		if math.IsNaN(v) || math.IsInf(v, 0) {
			return [4]float64{}, false
		}
	}
	if b[0] < 0 || b[1] < 0 || b[2] > 1 || b[3] > 1 || b[2] <= b[0] || b[3] <= b[1] {
		return [4]float64{}, false
	}
	box := [4]float64{b[0] * float64(w), b[1] * float64(h), b[2] * float64(w), b[3] * float64(h)}
	if box[2] <= box[0] || box[3] <= box[1] {
		return [4]float64{}, false
	}
	return box, true
}

func validSourceBox(b [4]float64, w, h int) bool {
	for _, v := range b {
		if math.IsNaN(v) || math.IsInf(v, 0) {
			return false
		}
	}
	return b[0] >= 0 && b[1] >= 0 && b[2] <= float64(w) && b[3] <= float64(h) && b[2] > b[0] && b[3] > b[1]
}

func validateVLMPlacement(cfg wevisone.Config, info vlm.ExecutionInfo) error {
	if string(cfg.Policy) != "require_gpu" || !info.StrictEP || !info.CUDAInitialized ||
		info.Provider != "cuda" || info.VisionProvider != "cuda" || info.DecoderProvider != "cuda" || info.MaskProvider != "cpu" {
		return fmt.Errorf("VLM runtime placement is not the required strict require_gpu setup: policy=%s provider=%s vision=%s embed=%s decoder=%s mask=%s strict=%t cuda=%t",
			cfg.Policy, info.Provider, info.VisionProvider, info.EmbedProvider, info.DecoderProvider, info.MaskProvider, info.StrictEP, info.CUDAInitialized)
	}
	return nil
}

func sha256Hex(data []byte) string {
	sum := sha256.Sum256(data)
	return hex.EncodeToString(sum[:])
}

func round3(v float64) float64 {
	return math.Round(v*1000) / 1000
}

func msSince(t time.Time) float64 {
	return float64(time.Since(t).Nanoseconds()) / 1e6
}

func envDefault(key, fallback string) string {
	if v := strings.TrimSpace(os.Getenv(key)); v != "" {
		return v
	}
	return fallback
}
