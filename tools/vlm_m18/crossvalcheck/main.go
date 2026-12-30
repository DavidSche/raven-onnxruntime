// Command crossvalcheck is the pure-Go report-consistency gate for the
// m18-vlm-crossval-v4 report produced by tools/vlm_m18/crossval. Exit codes:
// 0 = all reports valid, 1 = report validation failure, 2 = usage/flag error.
package main

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"math"
	"os"
	"regexp"
	"strconv"
	"strings"
	"time"

	"github.com/DavidSche/raven-onnxruntime/tools/vlm_m18/internal/crossval"
	"github.com/DavidSche/raven-onnxruntime/vision/vlm/eval"
)

const usageString = "usage: crossvalcheck [-manifest PATH] REPORT..."

var (
	artifactSHAPattern = regexp.MustCompile(`#manifest-sha256:([0-9a-f]{64})$`)
	sha256Pattern      = regexp.MustCompile(`^[0-9a-f]{64}$`)
)

var requiredTopLevel = []string{
	"envelope_version", "manifest_sha256", "model", "runtime_fingerprint",
	"schema_version", "tool", "generated_at", "protocol", "preprocess",
	"models", "datasets", "baselines", "comparison_semantics", "notes",
}

var requiredBaselineNames = []string{
	"wevis_cap_val602/segmentation_box",
	"wevis_cap_val602/segmentation_mask",
	"wevis_llama_val602/segmentation_box",
	"review_bench200/WeVisOne-2B",
	"review_bench200_3model/yolo26s",
}

type manifestFile struct {
	FormatVersion string `json:"format_version"`
	Params        struct {
		MaxPixels int `json:"max_pixels"`
	} `json:"params"`
	VLM struct {
		GraphContractVersion int `json:"graph_contract_version"`
		Quantization         struct {
			Variants map[string]struct {
				Verified        bool   `json:"verified"`
				ActivationDType string `json:"activation_dtype"`
			} `json:"variants"`
		} `json:"quantization"`
		Capabilities struct {
			MaskDecoder bool     `json:"mask_decoder"`
			Tasks       []string `json:"tasks"`
		} `json:"capabilities"`
	} `json:"vlm"`
}

type manifestBinding struct {
	Path                 string
	SHA256               string
	GraphContractVersion int
	ActivationDType      string
}

func main() {
	manifestPath := flag.String("manifest", "", "bind report provenance to manifest.json")
	flag.Usage = func() { fmt.Fprintln(os.Stderr, usageString) }
	flag.Parse()
	if len(flag.Args()) == 0 {
		fmt.Fprintln(os.Stderr, usageString)
		os.Exit(2)
	}
	var binding *manifestBinding
	if *manifestPath != "" {
		b, err := loadManifestBinding(*manifestPath)
		if err != nil {
			fmt.Fprintf(os.Stderr, "crossvalcheck: %v\n", err)
			os.Exit(2)
		}
		binding = b
	}
	passed, failed := 0, 0
	for _, path := range flag.Args() {
		rep, sha, err := validateFile(path, binding)
		if err != nil {
			fmt.Fprintf(os.Stderr, "FAIL %s: %v\n", path, err)
			failed++
			continue
		}
		fmt.Printf("OK   %s schema=%s datasets=%d baselines=%d manifest_sha256=%s\n", path, rep.SchemaVersion, len(rep.Datasets), len(rep.Baselines), sha)
		passed++
	}
	fmt.Printf("crossvalcheck: validated %d report(s): passed=%d failed=%d\n", passed+failed, passed, failed)
	if failed > 0 {
		os.Exit(1)
	}
}

func loadManifestBinding(path string) (*manifestBinding, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("read manifest %s: %w", path, err)
	}
	var m manifestFile
	if err := json.Unmarshal(raw, &m); err != nil {
		return nil, fmt.Errorf("parse manifest %s: %w", path, err)
	}
	if m.FormatVersion != "1.0" {
		return nil, fmt.Errorf("manifest %s format_version=%q (want 1.0)", path, m.FormatVersion)
	}
	if m.VLM.GraphContractVersion <= 0 {
		return nil, fmt.Errorf("manifest %s graph_contract_version must be > 0", path)
	}
	if m.Params.MaxPixels <= 0 {
		return nil, fmt.Errorf("manifest %s params.max_pixels must be > 0", path)
	}
	v, ok := m.VLM.Quantization.Variants["fp16"]
	if !ok {
		return nil, fmt.Errorf("manifest %s missing quantization variant %q", path, "fp16")
	}
	if !v.Verified {
		return nil, fmt.Errorf("manifest %s variant fp16 is not verified", path)
	}
	if v.ActivationDType != "float16" {
		return nil, fmt.Errorf("manifest %s variant fp16 activation_dtype=%q (want float16)", path, v.ActivationDType)
	}
	if !m.VLM.Capabilities.MaskDecoder {
		return nil, fmt.Errorf("manifest %s vlm.capabilities.mask_decoder must be true", path)
	}
	found := false
	for _, t := range m.VLM.Capabilities.Tasks {
		if t == "segmentation" {
			found = true
			break
		}
	}
	if !found {
		return nil, fmt.Errorf("manifest %s vlm.capabilities.tasks must include segmentation", path)
	}
	sum := sha256.Sum256(raw)
	return &manifestBinding{
		Path:                 path,
		SHA256:               hex.EncodeToString(sum[:]),
		GraphContractVersion: m.VLM.GraphContractVersion,
		ActivationDType:      v.ActivationDType,
	}, nil
}

func validateFile(path string, binding *manifestBinding) (*crossval.Report, string, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, "", err
	}
	if len(raw) > 256<<20 {
		return nil, "", fmt.Errorf("report is too large (%d bytes)", len(raw))
	}
	var top map[string]json.RawMessage
	if err := json.Unmarshal(raw, &top); err != nil {
		return nil, "", fmt.Errorf("parse top-level JSON: %w", err)
	}
	for _, k := range requiredTopLevel {
		v, ok := top[k]
		if !ok {
			return nil, "", fmt.Errorf("%s is missing", k)
		}
		if bytes.Equal(bytes.TrimSpace(v), []byte("null")) {
			return nil, "", fmt.Errorf("%s must not be null", k)
		}
	}
	var rep crossval.Report
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.DisallowUnknownFields()
	if err := dec.Decode(&rep); err != nil {
		return nil, "", fmt.Errorf("parse report: %w", err)
	}
	var extra any
	if err := dec.Decode(&extra); err != io.EOF {
		return nil, "", fmt.Errorf("report has trailing JSON data")
	}
	if err := validateReport(&rep, binding); err != nil {
		return nil, "", err
	}
	sha := rep.ManifestSHA256
	return &rep, sha, nil
}

func validateReport(rep *crossval.Report, binding *manifestBinding) error {
	if err := eval.ValidateEnvelope(rep.ReportEnvelope); err != nil {
		return err
	}
	if rep.SchemaVersion != crossval.SchemaVersion {
		return fmt.Errorf("schema_version=%q (want %q)", rep.SchemaVersion, crossval.SchemaVersion)
	}
	if rep.Tool != crossval.ToolName {
		return fmt.Errorf("tool=%q (want %q)", rep.Tool, crossval.ToolName)
	}
	if _, err := time.Parse(time.RFC3339, rep.GeneratedAt); err != nil {
		return fmt.Errorf("generated_at=%q is not RFC3339: %v", rep.GeneratedAt, err)
	}
	artifactSHA := artifactSHAPattern.FindStringSubmatch(rep.Model.ArtifactID)
	if artifactSHA == nil {
		return fmt.Errorf("model.artifact_id=%q does not end with #manifest-sha256:<64 lowercase hex>", rep.Model.ArtifactID)
	}
	if artifactSHA[1] != rep.ManifestSHA256 {
		return fmt.Errorf("model.artifact_id manifest sha %s does not match manifest_sha256 %s", artifactSHA[1], rep.ManifestSHA256)
	}
	if rep.Model.GraphContractVersion == "" {
		return fmt.Errorf("model.graph_contract_version is empty")
	}
	if _, err := strconv.Atoi(rep.Model.GraphContractVersion); err != nil {
		return fmt.Errorf("model.graph_contract_version=%q is not an integer", rep.Model.GraphContractVersion)
	}
	rf := rep.RuntimeFingerprint
	if rf.Policy != "require_gpu" {
		return fmt.Errorf("runtime_fingerprint.policy=%q (want require_gpu)", rf.Policy)
	}
	if rf.Variant != "fp16" || rf.ActivationDType != "float16" {
		return fmt.Errorf("runtime_fingerprint variant/dtype=%q/%q (want fp16/float16)", rf.Variant, rf.ActivationDType)
	}
	if rf.Provider != "cuda" || rf.VisionProvider != "cuda" || rf.DecoderProvider != "cuda" {
		return fmt.Errorf("runtime_fingerprint providers provider=%q vision=%q decoder=%q (want cuda)", rf.Provider, rf.VisionProvider, rf.DecoderProvider)
	}
	if rf.EmbedProvider != "cpu" {
		return fmt.Errorf("runtime_fingerprint.embed_provider=%q (want cpu)", rf.EmbedProvider)
	}
	if !crossval.ValidMaskProvider(rf.MaskProvider) {
		return fmt.Errorf("runtime_fingerprint.mask_provider=%q (want cpu or cuda)", rf.MaskProvider)
	}
	if !rf.StrictEP || !rf.CUDAInitialized {
		return fmt.Errorf("runtime_fingerprint strict_ep=%t cuda_initialized=%t (want true/true)", rf.StrictEP, rf.CUDAInitialized)
	}
	if strings.TrimSpace(rf.ORTReportedVersion) == "" {
		return fmt.Errorf("runtime_fingerprint.ort_reported_version is empty")
	}

	m := rep.Models
	if m.VLM.ModelDir == "" {
		return fmt.Errorf("models.vlm.model_dir is empty")
	}
	if m.VLM.Policy != rf.Policy || m.VLM.Variant != rf.Variant || m.VLM.ActivationDType != rf.ActivationDType ||
		m.VLM.Provider != rf.Provider || m.VLM.VisionProvider != rf.VisionProvider || m.VLM.EmbedProvider != rf.EmbedProvider ||
		m.VLM.DecoderProvider != rf.DecoderProvider || m.VLM.MaskProvider != rf.MaskProvider ||
		m.VLM.StrictEP != rf.StrictEP || m.VLM.CUDAInitialized != rf.CUDAInitialized || m.VLM.ORTReportedVersion != rf.ORTReportedVersion {
		return fmt.Errorf("models.vlm runtime placement does not match runtime_fingerprint")
	}
	if m.VLM.ArtifactID != rep.Model.ArtifactID {
		return fmt.Errorf("models.vlm.artifact_id=%q does not match model.artifact_id=%q", m.VLM.ArtifactID, rep.Model.ArtifactID)
	}
	if m.VLM.ModelFamily != rep.Model.Family {
		return fmt.Errorf("models.vlm.model_family=%q does not match model.family=%q", m.VLM.ModelFamily, rep.Model.Family)
	}
	if m.VLM.ModelRevision != rep.Model.Revision {
		return fmt.Errorf("models.vlm.model_revision=%q does not match model.revision=%q", m.VLM.ModelRevision, rep.Model.Revision)
	}
	if m.VLM.GraphContractVersion != rep.Model.GraphContractVersion {
		return fmt.Errorf("models.vlm.graph_contract_version=%q does not match model.graph_contract_version=%q", m.VLM.GraphContractVersion, rep.Model.GraphContractVersion)
	}
	if m.VLM.GraphContractVersion != "3" {
		return fmt.Errorf("models.vlm.graph_contract_version=%q (want 3)", m.VLM.GraphContractVersion)
	}
	if err := requirePositiveFinite("models.vlm.model_load_ms", m.VLM.LoadMS); err != nil {
		return err
	}

	seg := m.ReferenceSeg
	if seg.Family != "yolo26" {
		return fmt.Errorf("models.reference_seg.family=%q (want yolo26)", seg.Family)
	}
	if seg.ModelPath == "" || !strings.HasSuffix(seg.ModelPath, ".onnx") || !strings.Contains(seg.ModelPath, "-seg") {
		return fmt.Errorf("models.reference_seg.model_path=%q is not a YOLO segmentation ONNX path", seg.ModelPath)
	}
	if !sha256Pattern.MatchString(seg.ModelSHA256) {
		return fmt.Errorf("models.reference_seg.model_sha256=%q is not 64 lowercase hex chars", seg.ModelSHA256)
	}
	if seg.InputSize <= 0 || seg.InputSize%32 != 0 {
		return fmt.Errorf("models.reference_seg.input_size=%d is invalid", seg.InputSize)
	}
	if !seg.UseCUDA {
		return fmt.Errorf("models.reference_seg.use_cuda must be true")
	}
	if seg.ConfThreshold != 0.45 || seg.IOUThreshold != 0.45 || seg.MaskThreshold != 0.50 {
		return fmt.Errorf("models.reference_seg thresholds conf/iou/mask=%g/%g/%g (want 0.45/0.45/0.5)", seg.ConfThreshold, seg.IOUThreshold, seg.MaskThreshold)
	}
	if len(seg.ClassFilter) != 1 || seg.ClassFilter[0] != 0 {
		return fmt.Errorf("models.reference_seg.class_filter=%v (want [0])", seg.ClassFilter)
	}
	if err := requirePositiveFinite("models.reference_seg.model_load_ms", seg.LoadMS); err != nil {
		return err
	}

	if err := validateProtocol(rep.Protocol); err != nil {
		return err
	}
	if rep.Protocol.MaskProvider != rf.MaskProvider {
		return fmt.Errorf("protocol.mask_provider=%q does not match runtime_fingerprint.mask_provider=%q", rep.Protocol.MaskProvider, rf.MaskProvider)
	}
	if rep.Protocol.MaskProvider == crossval.MaskProviderCUDA && !m.VLM.MaskCertified {
		return fmt.Errorf("models.vlm.mask_certified=false is invalid for mask_provider=cuda (first-decode certification is fail-closed)")
	}
	if rep.Protocol.MaskProvider == crossval.MaskProviderCPU && m.VLM.MaskCertified {
		return fmt.Errorf("models.vlm.mask_certified=true is invalid for mask_provider=cpu (CPU baseline requires no CUDA certification)")
	}
	if err := validatePreprocess(rep.Preprocess); err != nil {
		return err
	}
	if err := validateDatasets(rep.Datasets, rep.Protocol.MaxMaskBoxes, rep.Protocol.MaskDecodeMode); err != nil {
		return err
	}
	if rep.Protocol.MaskProvider == crossval.MaskProviderCUDA {
		totalMasks := 0
		for i := range rep.Datasets {
			totalMasks += rep.Datasets[i].Summary.VLMMasks
		}
		if totalMasks == 0 {
			return fmt.Errorf("mask_provider=cuda requires at least one decoded mask to prove first-decode certification")
		}
	}
	if err := validateBaselines(rep.Baselines); err != nil {
		return err
	}
	if err := validateSemantics(rep.ComparisonSemantics, rep.Protocol.MaskDecodeMode, rep.Protocol.MaskProvider); err != nil {
		return err
	}
	if len(rep.Notes) < 5 {
		return fmt.Errorf("notes has %d entries (want at least 5)", len(rep.Notes))
	}
	for i, n := range rep.Notes {
		if strings.TrimSpace(n) == "" {
			return fmt.Errorf("notes[%d] is empty", i)
		}
	}
	joinedNotes := strings.Join(rep.Notes, " ")
	for _, term := range []string{"max_mask_boxes", "MaskDecodeChunkSize", "MaskDecodeThreads", "mask_decode_mode", "mask_provider", "mask_certification", "mask_parity_tolerance", "mask_certified"} {
		if !strings.Contains(joinedNotes, term) {
			return fmt.Errorf("notes must document %s", term)
		}
	}
	if binding != nil {
		if rep.ManifestSHA256 != binding.SHA256 {
			return fmt.Errorf("manifest sha256 %s does not match manifest file %s sha256 %s", rep.ManifestSHA256, binding.Path, binding.SHA256)
		}
		wantGCV := strconv.Itoa(binding.GraphContractVersion)
		if rep.Model.GraphContractVersion != wantGCV {
			return fmt.Errorf("model.graph_contract_version=%q does not match manifest file graph_contract_version=%d", rep.Model.GraphContractVersion, binding.GraphContractVersion)
		}
		if m.VLM.ActivationDType != binding.ActivationDType {
			return fmt.Errorf("model file fp16 activation_dtype=%q does not match report %q", binding.ActivationDType, m.VLM.ActivationDType)
		}
	}
	return nil
}

func validateProtocol(p crossval.Protocol) error {
	if p.Task != crossval.TaskSegmentation {
		return fmt.Errorf("protocol.task=%q (want %q)", p.Task, crossval.TaskSegmentation)
	}
	if p.Query != crossval.QueryPerson {
		return fmt.Errorf("protocol.query=%q (want %q)", p.Query, crossval.QueryPerson)
	}
	if p.MaxNewTokens != crossval.DefaultMaxNewTokens {
		return fmt.Errorf("protocol.max_new_tokens=%d (want %d)", p.MaxNewTokens, crossval.DefaultMaxNewTokens)
	}
	if !crossval.ValidMaskDecodeMode(p.MaskDecodeMode) {
		return fmt.Errorf("protocol.mask_decode_mode=%q (want full or disabled)", p.MaskDecodeMode)
	}
	if !crossval.ValidMaskProvider(p.MaskProvider) {
		return fmt.Errorf("protocol.mask_provider=%q (want cpu or cuda)", p.MaskProvider)
	}
	if p.MaskProvider == crossval.MaskProviderCUDA && p.MaskDecodeMode == crossval.MaskDecodeModeDisabled {
		return fmt.Errorf("protocol.mask_provider=cuda is incompatible with protocol.mask_decode_mode=disabled")
	}
	if want := crossval.MaskCertification(p.MaskProvider); p.MaskCertification != want {
		return fmt.Errorf("protocol.mask_certification=%q (want %q for mask_provider=%s)", p.MaskCertification, want, p.MaskProvider)
	}
	if want := crossval.MaskParityTolerance(p.MaskProvider); math.Abs(p.MaskParityTolerance-want) > 1e-12 {
		return fmt.Errorf("protocol.mask_parity_tolerance=%v (want %v for mask_provider=%s)", p.MaskParityTolerance, want, p.MaskProvider)
	}
	if p.MaxMaskBoxes <= 0 {
		return fmt.Errorf("protocol.max_mask_boxes=%d (must be > 0)", p.MaxMaskBoxes)
	}
	if p.MaskDecodeChunkSize <= 0 {
		return fmt.Errorf("protocol.mask_decode_chunk_size=%d (must be > 0)", p.MaskDecodeChunkSize)
	}
	if p.MaskDecodeThreads < 0 {
		return fmt.Errorf("protocol.mask_decode_threads=%d (must be >= 0)", p.MaskDecodeThreads)
	}
	if p.Temperature != 0 {
		return fmt.Errorf("protocol.temperature=%g (want 0)", p.Temperature)
	}
	if p.Seed != crossval.DefaultSeed {
		return fmt.Errorf("protocol.seed=%d (want %d)", p.Seed, crossval.DefaultSeed)
	}
	if p.RejectWholeImageBoxes {
		return fmt.Errorf("protocol.reject_whole_image_boxes must be false")
	}
	if p.ResponseProtocol != "wevisone-native" {
		return fmt.Errorf("protocol.response_protocol=%q (want wevisone-native)", p.ResponseProtocol)
	}
	if p.BoxMatchIoU != eval.IOUTh {
		return fmt.Errorf("protocol.box_match_iou=%g (want %g)", p.BoxMatchIoU, eval.IOUTh)
	}
	d := eval.DefaultMaskEvalOptions()
	if p.MaskEval.Threshold != d.Threshold || p.MaskEval.BoundaryTolerance != d.BoundaryTolerance || p.MaskEval.MatchThreshold != d.MatchThreshold {
		return fmt.Errorf("protocol.mask_eval=%+v (want threshold=%g boundary_tolerance=%d match_iou_threshold=%g)", p.MaskEval, d.Threshold, d.BoundaryTolerance, d.MatchThreshold)
	}
	return nil
}

func validatePreprocess(p crossval.PreprocessSpec) error {
	if p.MaxWidth != eval.DefaultPreprocessWidth {
		return fmt.Errorf("preprocess.max_width=%d (want %d)", p.MaxWidth, eval.DefaultPreprocessWidth)
	}
	if p.JPEGQuality != eval.PreprocessJPEGQuality {
		return fmt.Errorf("preprocess.jpeg_quality=%d (want %d)", p.JPEGQuality, eval.PreprocessJPEGQuality)
	}
	if p.RuntimeEnvelopeMaxPixels != crossval.RuntimeEnvelopeMax {
		return fmt.Errorf("preprocess.runtime_envelope_max_pixels=%d (want %d)", p.RuntimeEnvelopeMaxPixels, crossval.RuntimeEnvelopeMax)
	}
	if !strings.Contains(p.ResizePolicy, "PreprocessBenchImage") || !strings.Contains(p.ResizePolicy, "1280") || !strings.Contains(p.ResizePolicy, "1478656") {
		return fmt.Errorf("preprocess.resize_policy does not declare PreprocessBenchImage/1280/1478656 contract")
	}
	return nil
}

func validateDatasets(datasets []crossval.Dataset, maxMaskBoxes int, maskDecodeMode string) error {
	if len(datasets) == 0 {
		return fmt.Errorf("datasets is empty")
	}
	names := map[string]bool{}
	haveExamples, haveRevised := false, false
	for i := range datasets {
		ds := &datasets[i]
		prefix := fmt.Sprintf("datasets[%d]", i)
		if strings.TrimSpace(ds.Name) == "" {
			return fmt.Errorf("%s.name is empty", prefix)
		}
		if names[ds.Name] {
			return fmt.Errorf("%s.name=%q is duplicated", prefix, ds.Name)
		}
		names[ds.Name] = true
		if ds.Kind != crossval.KindExamples && ds.Kind != crossval.KindRevisedGT {
			return fmt.Errorf("%s.kind=%q is invalid", prefix, ds.Kind)
		}
		if ds.Kind == crossval.KindExamples {
			haveExamples = true
		} else {
			haveRevised = true
		}
		if err := validateDataset(ds, prefix, maxMaskBoxes, maskDecodeMode); err != nil {
			return err
		}
	}
	if !haveExamples {
		return fmt.Errorf("datasets must include at least one examples dataset")
	}
	if !haveRevised {
		return fmt.Errorf("datasets must include at least one revised_gt dataset")
	}
	return nil
}

func validateDataset(ds *crossval.Dataset, prefix string, maxMaskBoxes int, maskDecodeMode string) error {
	p := ds.Provenance
	if strings.TrimSpace(p.ImageDir) == "" {
		return fmt.Errorf("%s.provenance.image_dir is empty", prefix)
	}
	if p.AvailableImages <= 0 {
		return fmt.Errorf("%s.provenance.available_images=%d must be > 0", prefix, p.AvailableImages)
	}
	if p.SelectedImages != len(ds.Records) {
		return fmt.Errorf("%s.provenance.selected_images=%d does not match len(records)=%d", prefix, p.SelectedImages, len(ds.Records))
	}
	if p.SelectedImages <= 0 || p.SelectedImages > p.AvailableImages {
		return fmt.Errorf("%s.provenance selected_images=%d invalid for available_images=%d", prefix, p.SelectedImages, p.AvailableImages)
	}
	if p.RequestedLimit < 0 {
		return fmt.Errorf("%s.provenance.requested_limit=%d must be >= 0", prefix, p.RequestedLimit)
	}
	switch ds.Kind {
	case crossval.KindExamples:
		if p.SelectionMethod != crossval.SelectionFixedExamples {
			return fmt.Errorf("%s.provenance.selection_method=%q (want fixed_examples)", prefix, p.SelectionMethod)
		}
		if p.RequestedLimit != 0 {
			return fmt.Errorf("%s.provenance.requested_limit=%d (want 0 for examples)", prefix, p.RequestedLimit)
		}
		if len(p.GTFiles) != 0 {
			return fmt.Errorf("%s.provenance.gt_files must be empty for examples", prefix)
		}
		if p.SelectedImages != p.AvailableImages {
			return fmt.Errorf("%s examples selected_images=%d != available_images=%d", prefix, p.SelectedImages, p.AvailableImages)
		}
	case crossval.KindRevisedGT:
		if p.SelectionMethod != crossval.SelectionAllSorted && p.SelectionMethod != crossval.SelectionEvenlySpaced {
			return fmt.Errorf("%s.provenance.selection_method=%q is invalid for revised_gt", prefix, p.SelectionMethod)
		}
		if len(p.GTFiles) == 0 {
			return fmt.Errorf("%s.provenance.gt_files is empty for revised_gt", prefix)
		}
		sumImages, sumBoxes, sumEmpty := 0, 0, 0
		for gi, gf := range p.GTFiles {
			gp := fmt.Sprintf("%s.provenance.gt_files[%d]", prefix, gi)
			if gf.Path == "" || strings.Contains(gf.Path, "\\") {
				return fmt.Errorf("%s.path=%q is invalid", gp, gf.Path)
			}
			if !sha256Pattern.MatchString(gf.SHA256) {
				return fmt.Errorf("%s.sha256=%q is not 64 lowercase hex chars", gp, gf.SHA256)
			}
			if gf.GeneratedAt == "" || gf.Source == "" || gf.Dataset == "" {
				return fmt.Errorf("%s missing generated_at/source/dataset", gp)
			}
			if gf.Images <= 0 || gf.Boxes <= 0 || gf.Empty < 0 || gf.Empty > gf.Images {
				return fmt.Errorf("%s counts images=%d boxes=%d empty=%d are invalid", gp, gf.Images, gf.Boxes, gf.Empty)
			}
			sumImages += gf.Images
			sumBoxes += gf.Boxes
			sumEmpty += gf.Empty
		}
		if sumImages != p.AvailableImages {
			return fmt.Errorf("%s.provenance gt_files images sum=%d does not match available_images=%d", prefix, sumImages, p.AvailableImages)
		}
		if sumBoxes <= 0 || sumEmpty > sumImages {
			return fmt.Errorf("%s.provenance gt_files boxes/empty counts are invalid", prefix)
		}
		switch p.SelectionMethod {
		case crossval.SelectionAllSorted:
			if p.RequestedLimit != 0 || p.SelectedImages != p.AvailableImages {
				return fmt.Errorf("%s.provenance all_sorted requires requested_limit=0 and selected_images=available_images", prefix)
			}
		case crossval.SelectionEvenlySpaced:
			if p.RequestedLimit <= 0 || p.RequestedLimit >= p.AvailableImages || p.SelectedImages != p.RequestedLimit {
				return fmt.Errorf("%s.provenance evenly_spaced requires 0 < requested_limit < available_images and selected_images=requested_limit", prefix)
			}
		}
	}
	prevFile := ""
	for j := range ds.Records {
		rec := &ds.Records[j]
		rp := fmt.Sprintf("%s.records[%d]", prefix, j)
		if err := validateRecord(rec, ds.Kind, p.SelectionMethod, p.RequestedLimit, rp, maxMaskBoxes, maskDecodeMode); err != nil {
			return err
		}
		if prevFile != "" && rec.File <= prevFile {
			return fmt.Errorf("%s.file=%q is not strictly sorted after %q", rp, rec.File, prevFile)
		}
		prevFile = rec.File
	}
	want := crossval.Summarize(ds.Kind, ds.Records)
	if err := compareSummary(prefix+".summary", &ds.Summary, &want); err != nil {
		return err
	}
	return nil
}

func validateRecord(rec *crossval.Record, kind, selection string, requestedLimit int, prefix string, maxMaskBoxes int, maskDecodeMode string) error {
	if rec.Error != "" {
		return fmt.Errorf("%s.error must be empty in a gate-clean report, got %q", prefix, rec.Error)
	}
	if rec.File == "" || strings.ContainsAny(rec.File, `/\`) {
		return fmt.Errorf("%s.file=%q is invalid", prefix, rec.File)
	}
	if rec.SourceWidth <= 0 || rec.SourceHeight <= 0 {
		return fmt.Errorf("%s source dimensions %dx%d are invalid", prefix, rec.SourceWidth, rec.SourceHeight)
	}
	if rec.WorkWidth <= 0 || rec.WorkHeight <= 0 {
		return fmt.Errorf("%s work dimensions %dx%d are invalid", prefix, rec.WorkWidth, rec.WorkHeight)
	}
	wantW, wantH := eval.BenchTargetSize(rec.SourceWidth, rec.SourceHeight, eval.DefaultPreprocessWidth)
	if rec.WorkWidth != wantW || rec.WorkHeight != wantH {
		return fmt.Errorf("%s work dimensions %dx%d do not match declared 1280 preprocess contract %dx%d", prefix, rec.WorkWidth, rec.WorkHeight, wantW, wantH)
	}
	if rec.WorkPixels != rec.WorkWidth*rec.WorkHeight {
		return fmt.Errorf("%s.work_pixels=%d does not match %dx%d", prefix, rec.WorkPixels, rec.WorkWidth, rec.WorkHeight)
	}
	if rec.WorkPixels > crossval.RuntimeEnvelopeMax {
		return fmt.Errorf("%s.work_pixels=%d exceeds runtime envelope max_image_pixels=%d", prefix, rec.WorkPixels, crossval.RuntimeEnvelopeMax)
	}
	if rec.Resized != (rec.WorkWidth != rec.SourceWidth || rec.WorkHeight != rec.SourceHeight) {
		return fmt.Errorf("%s.resized=%t is inconsistent with source/work dimensions", prefix, rec.Resized)
	}
	if !sha256Pattern.MatchString(rec.ImageSHA256) {
		return fmt.Errorf("%s.image_sha256=%q is not 64 lowercase hex chars", prefix, rec.ImageSHA256)
	}
	if rec.ImageBytes <= 0 {
		return fmt.Errorf("%s.image_bytes=%d must be > 0", prefix, rec.ImageBytes)
	}
	if err := requireNonNegativeFinite(prefix+".preprocess_ms", rec.PreprocessMS); err != nil {
		return err
	}
	if err := requirePositiveFinite(prefix+".vlm_run_ms", rec.VLMRunMS); err != nil {
		return err
	}
	if err := requirePositiveFinite(prefix+".yolo_run_ms", rec.YOLORunMS); err != nil {
		return err
	}
	if rec.VLMImageTokens < 0 || rec.VLMPromptTokens < 0 || rec.VLMGenerated < 0 || rec.VLMCount < 0 || rec.VLMInvalidBoxes < 0 || rec.VLMMasks < 0 || rec.YOLOMasks < 0 {
		return fmt.Errorf("%s has negative token/count/mask fields", prefix)
	}
	if strings.TrimSpace(rec.VLMFinishReason) == "" {
		return fmt.Errorf("%s.vlm_finish_reason is empty", prefix)
	}
	if len(rec.VLMBoxes)+rec.VLMInvalidBoxes != rec.VLMCount {
		return fmt.Errorf("%s vlm boxes %d + invalid %d != vlm_count %d", prefix, len(rec.VLMBoxes), rec.VLMInvalidBoxes, rec.VLMCount)
	}
	for bi, b := range rec.VLMBoxes {
		if err := validatePredBox(rec.VLMBoxes[bi], rec.SourceWidth, rec.SourceHeight, fmt.Sprintf("%s.vlm_boxes[%d]", prefix, bi)); err != nil {
			return err
		}
		_ = b
	}
	if rec.VLMMasks != len(rec.VLMMaskBoxesWork) {
		return fmt.Errorf("%s.vlm_masks=%d does not match len(vlm_mask_boxes_work)=%d", prefix, rec.VLMMasks, len(rec.VLMMaskBoxesWork))
	}
	if rec.VLMMaskQueries < 0 || rec.VLMMaskQueries > rec.VLMCount {
		return fmt.Errorf("%s.vlm_mask_queries=%d is invalid for vlm_count=%d", prefix, rec.VLMMaskQueries, rec.VLMCount)
	}
	if rec.VLMMasks > rec.VLMMaskQueries {
		return fmt.Errorf("%s.vlm_masks=%d exceeds vlm_mask_queries=%d", prefix, rec.VLMMasks, rec.VLMMaskQueries)
	}
	if err := requireNonNegativeFinite(prefix+".vlm_mask_decode_ms", rec.VLMMaskDecodeMS); err != nil {
		return err
	}
	if maskDecodeMode == crossval.MaskDecodeModeDisabled {
		if rec.VLMMaskQueries != 0 || rec.VLMMasks != 0 || len(rec.VLMMaskBoxesWork) != 0 || len(rec.MaskPairs) != 0 || rec.VLMMaskDecodeMS != 0 || rec.VLMMaskSkipReason != "" {
			return fmt.Errorf("%s has non-zero mask fields in mask_decode_mode=disabled (queries=%d masks=%d decode_ms=%v skip_reason=%q)", prefix, rec.VLMMaskQueries, rec.VLMMasks, rec.VLMMaskDecodeMS, rec.VLMMaskSkipReason)
		}
	} else {
		if rec.VLMMaskQueries == 0 {
			if rec.VLMMasks != 0 || len(rec.VLMMaskBoxesWork) != 0 || rec.VLMMaskDecodeMS != 0 {
				return fmt.Errorf("%s.vlm_mask_queries is 0 but mask fields are non-zero", prefix)
			}
		}
		if rec.VLMMasks > 0 && rec.VLMMaskDecodeMS <= 0 {
			return fmt.Errorf("%s.vlm_mask_decode_ms=%v must be > 0 when vlm_masks=%d", prefix, rec.VLMMaskDecodeMS, rec.VLMMasks)
		}
		if rec.VLMMaskSkipReason != "" {
			if rec.VLMMaskQueries <= maxMaskBoxes {
				return fmt.Errorf("%s.vlm_mask_skip_reason is set but vlm_mask_queries=%d <= max_mask_boxes=%d", prefix, rec.VLMMaskQueries, maxMaskBoxes)
			}
			if rec.VLMMasks != 0 || len(rec.VLMMaskBoxesWork) != 0 || len(rec.MaskPairs) != 0 || rec.VLMMaskDecodeMS != 0 {
				return fmt.Errorf("%s.vlm_mask_skip_reason is set but mask fields are non-empty", prefix)
			}
		} else if rec.VLMMaskQueries > maxMaskBoxes {
			return fmt.Errorf("%s.vlm_mask_queries=%d exceeds max_mask_boxes=%d without vlm_mask_skip_reason", prefix, rec.VLMMaskQueries, maxMaskBoxes)
		}
	}
	for bi, b := range rec.VLMMaskBoxesWork {
		if err := validatePredBox(b, rec.WorkWidth, rec.WorkHeight, fmt.Sprintf("%s.vlm_mask_boxes_work[%d]", prefix, bi)); err != nil {
			return err
		}
	}
	if len(rec.YOLOBoxes) != rec.YOLOMasks {
		return fmt.Errorf("%s.yolo_boxes=%d does not match yolo_masks=%d", prefix, len(rec.YOLOBoxes), rec.YOLOMasks)
	}
	for bi, b := range rec.YOLOBoxes {
		if err := validatePredBox(b, rec.SourceWidth, rec.SourceHeight, fmt.Sprintf("%s.yolo_boxes[%d]", prefix, bi)); err != nil {
			return err
		}
	}
	if rec.YOLOMasks != len(rec.YOLOMaskBoxesWork) {
		return fmt.Errorf("%s.yolo_masks=%d does not match len(yolo_mask_boxes_work)=%d", prefix, rec.YOLOMasks, len(rec.YOLOMaskBoxesWork))
	}
	for bi, b := range rec.YOLOMaskBoxesWork {
		if err := validatePredBox(b, rec.WorkWidth, rec.WorkHeight, fmt.Sprintf("%s.yolo_mask_boxes_work[%d]", prefix, bi)); err != nil {
			return err
		}
	}
	// Mask pairs must exactly equal the deterministic optimal bbox matching
	// recomputed from the working-frame mask boxes.
	opts := eval.DefaultMaskEvalOptions()
	expected := eval.MatchPairsOpt(rec.VLMMaskBoxesWork, rec.YOLOMaskBoxesWork, opts.MatchThreshold)
	if len(rec.MaskPairs) != len(expected) {
		return fmt.Errorf("%s.mask_pairs has %d entries (recomputed %d)", prefix, len(rec.MaskPairs), len(expected))
	}
	for mi := range expected {
		got := rec.MaskPairs[mi]
		want := expected[mi]
		mp := fmt.Sprintf("%s.mask_pairs[%d]", prefix, mi)
		if got.VLMIndex != want.Pred || got.YOLOIndex != want.GT {
			return fmt.Errorf("%s indices (%d,%d) do not match recomputed optimal pair (%d,%d)", mp, got.VLMIndex, got.YOLOIndex, want.Pred, want.GT)
		}
		if !nearFloat(got.BoxIOU, want.IOU, 1e-9) {
			return fmt.Errorf("%s.box_iou=%v does not match recomputed %v", mp, got.BoxIOU, want.IOU)
		}
		for name, v := range map[string]float64{
			"mask_iou": got.MaskIoU, "mask_dice": got.MaskDice, "mask_mae": got.MaskMAE, "boundary_f1": got.BoundaryF1,
		} {
			if math.IsNaN(v) || math.IsInf(v, 0) || v < 0 || v > 1 {
				return fmt.Errorf("%s.%s=%v is not a finite value in [0,1]", mp, name, v)
			}
		}
	}
	if kind == crossval.KindExamples {
		if len(rec.GTBoxes) != 0 {
			return fmt.Errorf("%s.gt_boxes must be empty for examples dataset", prefix)
		}
	} else {
		for bi, b := range rec.GTBoxes {
			if !finiteBox(b) || !validPositiveBox(b) {
				return fmt.Errorf("%s.gt_boxes[%d]=%v is invalid", prefix, bi, b)
			}
		}
	}
	return nil
}

func validatePredBox(b [4]float64, w, h int, prefix string) error {
	if !finiteBox(b) || !validPositiveBox(b) {
		return fmt.Errorf("%s=%v is not a finite positive-area box", prefix, b)
	}
	const eps = 1e-6
	if b[0] < -eps || b[1] < -eps || b[2] > float64(w)+eps || b[3] > float64(h)+eps {
		return fmt.Errorf("%s=%v is outside image bounds %dx%d", prefix, b, w, h)
	}
	return nil
}

func validateBaselines(bs []crossval.Baseline) error {
	if len(bs) == 0 {
		return fmt.Errorf("baselines is empty")
	}
	names := map[string]bool{}
	for i := range bs {
		b := &bs[i]
		prefix := fmt.Sprintf("baselines[%d]", i)
		if strings.TrimSpace(b.Name) == "" {
			return fmt.Errorf("%s.name is empty", prefix)
		}
		if names[b.Name] {
			return fmt.Errorf("%s.name=%q is duplicated", prefix, b.Name)
		}
		names[b.Name] = true
		if b.Path == "" || strings.HasPrefix(b.Path, "/") || strings.Contains(b.Path, "\\") || strings.Contains(b.Path, "..") {
			return fmt.Errorf("%s.path=%q is invalid", prefix, b.Path)
		}
		if !sha256Pattern.MatchString(b.SHA256) {
			return fmt.Errorf("%s.sha256=%q is not 64 lowercase hex chars", prefix, b.SHA256)
		}
		if strings.TrimSpace(b.Program) == "" || strings.TrimSpace(b.Version) == "" || strings.TrimSpace(b.GeneratedAt) == "" || strings.TrimSpace(b.Dataset) == "" {
			return fmt.Errorf("%s missing program/version/generated_at/dataset", prefix)
		}
		if b.NImages <= 0 || b.GTPersons <= 0 {
			return fmt.Errorf("%s n_images=%d gt_persons=%d must be > 0", prefix, b.NImages, b.GTPersons)
		}
		if len(b.Metrics) == 0 {
			return fmt.Errorf("%s.metrics is empty", prefix)
		}
		for k, v := range b.Metrics {
			if math.IsNaN(v) || math.IsInf(v, 0) {
				return fmt.Errorf("%s.metrics[%q]=%v must be finite", prefix, k, v)
			}
			if v < 0 {
				return fmt.Errorf("%s.metrics[%q]=%v must be >= 0", prefix, k, v)
			}
		}
		tp, err := metricInt(b.Metrics, "tp", prefix)
		if err != nil {
			return err
		}
		fp, err := metricInt(b.Metrics, "fp", prefix)
		if err != nil {
			return err
		}
		fn, err := metricInt(b.Metrics, "fn", prefix)
		if err != nil {
			return err
		}
		prf := eval.MakePRF(tp, fp, fn)
		for _, pair := range []struct {
			key  string
			want float64
		}{{"precision", prf.Precision}, {"recall", prf.Recall}, {"f1", prf.F1}} {
			got, ok := b.Metrics[pair.key]
			if !ok {
				return fmt.Errorf("%s.metrics[%q] is missing", prefix, pair.key)
			}
			if !nearFloat(got, pair.want, 1e-3) {
				return fmt.Errorf("%s.metrics[%q]=%v does not match recomputed %v from tp/fp/fn", prefix, pair.key, got, pair.want)
			}
		}
		if len(b.Notes) == 0 {
			return fmt.Errorf("%s.notes is empty", prefix)
		}
		for ni, n := range b.Notes {
			if strings.TrimSpace(n) == "" {
				return fmt.Errorf("%s.notes[%d] is empty", prefix, ni)
			}
		}
	}
	for _, req := range requiredBaselineNames {
		if !names[req] {
			return fmt.Errorf("baselines missing required entry %q", req)
		}
	}
	return nil
}

func metricInt(m map[string]float64, key, prefix string) (int, error) {
	v, ok := m[key]
	if !ok {
		return 0, fmt.Errorf("%s.metrics[%q] is missing", prefix, key)
	}
	if v < 0 || math.IsNaN(v) || math.IsInf(v, 0) || math.Trunc(v) != v || v > float64(math.MaxInt32) {
		return 0, fmt.Errorf("%s.metrics[%q]=%v is not a non-negative integer", prefix, key, v)
	}
	return int(v), nil
}

func validateSemantics(s crossval.ComparisonSemantics, maskDecodeMode, maskProvider string) error {
	if !strings.Contains(s.GTSource, "gt_from_xany.json") || !strings.Contains(s.GTSource, "337") || !strings.Contains(s.GTSource, "919") || !strings.Contains(s.GTSource, "1920.84") || !strings.Contains(s.GTSource, "235") {
		return fmt.Errorf("comparison_semantics.gt_source must declare revised GT (337/919, outlier 1920.84) and that YOLO 235 labels are not used")
	}
	lowerMask := strings.ToLower(s.MaskReference)
	if !strings.Contains(lowerMask, "not ground truth") || !strings.Contains(lowerMask, "binary") || !strings.Contains(lowerMask, "probability") {
		return fmt.Errorf("comparison_semantics.mask_reference must state pseudo-reference / binary vs probability thresholding")
	}
	if !strings.Contains(s.InputScaling, "1280") || !strings.Contains(s.InputScaling, "1478656") || !strings.Contains(s.InputScaling, "PreprocessBenchImage") || !strings.Contains(s.InputScaling, "1920x1088") || !strings.Contains(s.InputScaling, "2560x1440") {
		return fmt.Errorf("comparison_semantics.input_scaling must declare 1280/1478656/PreprocessBenchImage and source dimensions")
	}
	lowerBase := strings.ToLower(s.BaselineMode)
	if !strings.Contains(lowerBase, "read-only") || !strings.Contains(lowerBase, "not re-executed") {
		return fmt.Errorf("comparison_semantics.baseline_mode must state read-only and not re-executed")
	}
	if !strings.Contains(s.SampleVsFull, "subset") || !strings.Contains(s.SampleVsFull, "200/602") {
		return fmt.Errorf("comparison_semantics.sample_vs_full must state bench200 is a subset of val602 (200/602)")
	}
	lowerScope := strings.ToLower(s.MaskScope)
	if maskDecodeMode == crossval.MaskDecodeModeDisabled {
		if !strings.Contains(lowerScope, "box-only") || !strings.Contains(lowerScope, "disabled") || !strings.Contains(lowerScope, "not a mask quality") {
			return fmt.Errorf("comparison_semantics.mask_scope must declare box-only/disabled/not a mask quality for mask_decode_mode=disabled")
		}
	} else if !strings.Contains(lowerScope, "full comparison") || !strings.Contains(lowerScope, "pseudo-reference") || !strings.Contains(lowerScope, maskProvider) {
		return fmt.Errorf("comparison_semantics.mask_scope must declare full comparison pseudo-reference scope for mask_provider=%s", maskProvider)
	}
	lowerNum := strings.ToLower(s.MaskNumerics)
	if maskProvider == crossval.MaskProviderCUDA {
		if !strings.Contains(lowerNum, "cuda") || !strings.Contains(lowerNum, "opt-in") || (!strings.Contains(lowerNum, "0.005") && !strings.Contains(lowerNum, "5e-3")) || !strings.Contains(lowerNum, "pseudo-reference") {
			return fmt.Errorf("comparison_semantics.mask_numerics must declare CUDA opt-in 0.005/5e-3 M6 budget and pseudo-reference scope for mask_provider=cuda")
		}
	} else if !strings.Contains(lowerNum, "cpu") || (!strings.Contains(lowerNum, "0.002") && !strings.Contains(lowerNum, "2e-3")) || !strings.Contains(lowerNum, "pseudo-reference") {
		return fmt.Errorf("comparison_semantics.mask_numerics must declare CPU baseline 0.002/2e-3 tolerance and pseudo-reference scope for mask_provider=cpu")
	}
	for name, v := range map[string]string{
		"gt_source": s.GTSource, "mask_reference": s.MaskReference, "input_scaling": s.InputScaling,
		"baseline_mode": s.BaselineMode, "sample_vs_full": s.SampleVsFull, "mask_scope": s.MaskScope, "mask_numerics": s.MaskNumerics,
	} {
		if strings.TrimSpace(v) == "" {
			return fmt.Errorf("comparison_semantics.%s is empty", name)
		}
	}
	return nil
}

func compareSummary(prefix string, got, want *crossval.DatasetSummary) error {
	intFields := []struct {
		name      string
		got, want int
	}{
		{"images", got.Images, want.Images},
		{"errors", got.Errors, want.Errors},
		{"resized_images", got.ResizedImages, want.ResizedImages},
		{"vlm_boxes", got.VLMBoxes, want.VLMBoxes},
		{"vlm_masks", got.VLMMasks, want.VLMMasks},
		{"yolo_boxes", got.YOLOBoxes, want.YOLOBoxes},
		{"yolo_masks", got.YOLOMasks, want.YOLOMasks},
		{"vlm_truncated", got.VLMTruncated, want.VLMTruncated},
		{"mask_pairs", got.MaskPairs, want.MaskPairs},
	}
	for _, f := range intFields {
		if f.got != f.want {
			return fmt.Errorf("%s.%s=%d does not match recomputed %d", prefix, f.name, f.got, f.want)
		}
	}
	floatFields := []struct {
		name      string
		got, want float64
	}{
		{"mask_mean_iou", got.MaskMeanIoU, want.MaskMeanIoU},
		{"mask_mean_dice", got.MaskMeanDice, want.MaskMeanDice},
		{"mask_mean_mae", got.MaskMeanMAE, want.MaskMeanMAE},
		{"mask_mean_boundary_f1", got.MaskMeanBoundaryF1, want.MaskMeanBoundaryF1},
		{"mask_iou_p50", got.MaskIoUP50, want.MaskIoUP50},
		{"mask_dice_p50", got.MaskDiceP50, want.MaskDiceP50},
		{"preprocess_ms_p50", got.PreprocessMSP50, want.PreprocessMSP50},
		{"preprocess_ms_p95", got.PreprocessMSP95, want.PreprocessMSP95},
		{"vlm_request_ms_p50", got.VLMRequestMSP50, want.VLMRequestMSP50},
		{"vlm_request_ms_p95", got.VLMRequestMSP95, want.VLMRequestMSP95},
		{"yolo_request_ms_p50", got.YOLORequestMSP50, want.YOLORequestMSP50},
		{"yolo_request_ms_p95", got.YOLORequestMSP95, want.YOLORequestMSP95},
		{"total_wall_ms_p50", got.TotalWallMSP50, want.TotalWallMSP50},
		{"total_wall_ms_p95", got.TotalWallMSP95, want.TotalWallMSP95},
	}
	for _, f := range floatFields {
		if !nearFloat(f.got, f.want, 1e-7) {
			return fmt.Errorf("%s.%s=%v does not match recomputed %v", prefix, f.name, f.got, f.want)
		}
	}
	if err := comparePRF(prefix+".vlm_vs_yolo_boxes", got.VLMvsYOLO, want.VLMvsYOLO); err != nil {
		return err
	}
	if (got.GTEval == nil) != (want.GTEval == nil) {
		return fmt.Errorf("%s.gt_eval presence mismatch with recomputed summary", prefix)
	}
	if want.GTEval != nil {
		g, w := got.GTEval, want.GTEval
		for _, f := range []struct {
			name      string
			got, want any
		}{
			{"images", g.Images, w.Images},
			{"gt_boxes", g.GTBoxes, w.GTBoxes},
			{"empty_gt_images", g.EmptyGTImages, w.EmptyGTImages},
			{"vlm_false_alarm_images", g.VLMFalseAlarmImages, w.VLMFalseAlarmImages},
			{"yolo_false_alarm_images", g.YOLOFalseAlarmImages, w.YOLOFalseAlarmImages},
			{"vlm_count_mae", g.VLMCountMAE, w.VLMCountMAE},
			{"vlm_count_exact_rate", g.VLMCountExactRate, w.VLMCountExactRate},
			{"yolo_count_mae", g.YOLOCountMAE, w.YOLOCountMAE},
			{"yolo_count_exact_rate", g.YOLOCountExactRate, w.YOLOCountExactRate},
		} {
			if !sameValue(f.got, f.want, 1e-7) {
				return fmt.Errorf("%s.gt_eval.%s=%v does not match recomputed %v", prefix, f.name, f.got, f.want)
			}
		}
		if err := comparePRF(prefix+".gt_eval.vlm_boxes", g.VLMBoxes, w.VLMBoxes); err != nil {
			return err
		}
		if err := comparePRF(prefix+".gt_eval.yolo_boxes", g.YOLOBoxes, w.YOLOBoxes); err != nil {
			return err
		}
	}
	return nil
}

func comparePRF(prefix string, got, want crossval.PRFMetrics) error {
	if got.TP != want.TP || got.FP != want.FP || got.FN != want.FN {
		return fmt.Errorf("%s tp/fp/fn=%d/%d/%d does not match recomputed %d/%d/%d", prefix, got.TP, got.FP, got.FN, want.TP, want.FP, want.FN)
	}
	for _, f := range []struct {
		name      string
		got, want float64
	}{
		{"precision", got.Precision, want.Precision},
		{"recall", got.Recall, want.Recall},
		{"f1", got.F1, want.F1},
		{"mean_iou", got.MeanIoU, want.MeanIoU},
	} {
		if !nearFloat(f.got, f.want, 1e-7) {
			return fmt.Errorf("%s.%s=%v does not match recomputed %v", prefix, f.name, f.got, f.want)
		}
	}
	return nil
}

func sameValue(got, want any, tol float64) bool {
	switch g := got.(type) {
	case int:
		w, ok := want.(int)
		return ok && g == w
	case float64:
		w, ok := want.(float64)
		return ok && nearFloat(g, w, tol)
	default:
		return false
	}
}

func nearFloat(a, b, tol float64) bool {
	if math.IsNaN(a) || math.IsNaN(b) || math.IsInf(a, 0) || math.IsInf(b, 0) {
		return false
	}
	d := math.Abs(a - b)
	return d <= tol || d <= tol*math.Max(math.Abs(a), math.Abs(b))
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

func requirePositiveFinite(name string, v float64) error {
	if err := requireNonNegativeFinite(name, v); err != nil {
		return err
	}
	if v <= 0 {
		return fmt.Errorf("%s=%v must be > 0", name, v)
	}
	return nil
}

func requireNonNegativeFinite(name string, v float64) error {
	if math.IsNaN(v) || math.IsInf(v, 0) {
		return fmt.Errorf("%s=%v must be finite", name, v)
	}
	if v < 0 {
		return fmt.Errorf("%s=%v must be >= 0", name, v)
	}
	return nil
}
