// Command vlm61taskqualitycheck validates the frozen Phase 61 VLM task
// quality evidence: the M5 capability envelope and the M6 mask evaluation
// report. It binds report hashes, recomputes deterministic parser/semantic
// outcomes from raw responses and fixture metadata, re-evaluates mask PNGs
// against the frozen ground-truth masks, and enforces quality floors.
package main

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"
	"time"

	_ "image/png"

	"github.com/DavidSche/raven-onnxruntime/vision/vlm/eval"
)

const (
	manifest2BPath = "models/vlm/wevisone-vl-2b-onnx/manifest.json"
	manifest2BSHA  = "671924b98d4f6452078e2c08802f9340ac5efd7e1a947e78ce5b8ddd1bb75188"

	capabilityReportPath  = "tools/vlm_m5/out/m7_capability_envelope.json"
	capabilityReportSHA   = "1da9c8fd5bc134a5b8f8f4d71a5c434b1ad422dc0143d2c4be0c733a0606f403"
	capabilityReportBytes = 38826
	capabilityFixturesRel = "tools/vlm_m5/capability/fixtures.json"
	capabilityFixturesSHA = "48843e4eacf59ac203c27f6d5abf24851e9210811771e2a83a1015153671db2a"
	capabilityFixturesDir = "tools/vlm_m5/capability/fixtures"

	maskReportPath        = "tools/vlm_m6/out/mask_eval.json"
	maskReportSHA         = "775b4cf6198cda0f06841431c85853dde4c80726c13a836b543c469b6720a567"
	maskReportBytes       = 22017
	maskFixturesRel       = "tools/vlm_m6/fixtures/mask_eval/manifest.json"
	maskFixturesFileSHA   = "0ce5d9a28fc71e5ab0cda7865903d1e36d4f39ffbca3ee30efcfd53be1f25128"
	maskFixturesReportSHA = "3101383b4a14c39a631400f7dfdd5e8a8b78fcf106cece133a2b98a8565681a4"
	maskFixturesDir       = "tools/vlm_m6/fixtures/mask_eval"
	maskPredictionsIn     = "tools/vlm_m6/out"

	expectedModelFamily   = "wevisone-vl"
	expectedModelRevision = "tencent/WeVisOne-VL-2B@fcf8c8ca7fa481b514005ef591c8b72bed39618a"
	expectedArtifactID    = expectedModelFamily + "@" + expectedModelRevision + "#manifest-sha256:" + manifest2BSHA
	expectedGraphVersion  = "3"
	expectedORTVersion    = "1.32.0"
	expectedModelDir      = "models/vlm/wevisone-vl-2b-onnx"

	expectedCapabilityCases = 28
	expectedCapabilityPass  = 27
	expectedCapabilityFail  = "count/count_0"

	expectedMaskCases      = 6
	expectedMaskInstances  = 8
	maskMinMeanIoU         = 0.9
	maskMinMeanBoundaryF1  = 0.9
	maskMaxMeanMAE         = 0.05
	pngQuantizationMAETol  = 0.001
	reportedFloatTolerance = 1e-9
)

var canonicalVerifiedTasks = []string{"detection", "segmentation", "ocr"}

type gateSummary struct {
	CapabilityCases    int
	CapabilityPass     int
	CapabilityVerified int
	MaskCases          int
	MaskInstances      int
	MaskMeanIoU        float64
	MaskMeanBoundary   float64
	MaskMeanMAE        float64
}

type manifestBinding struct {
	present bool
	tasks   []string
}

type manifestMinimal struct {
	VLM struct {
		Capabilities struct {
			Tasks       []string `json:"tasks"`
			MaskDecoder bool     `json:"mask_decoder"`
		} `json:"capabilities"`
	} `json:"vlm"`
}

func main() {
	repoRoot := flag.String("repo-root", ".", "repository root directory")
	flag.Parse()
	if flag.NArg() != 0 {
		fmt.Fprintf(os.Stderr, "vlm61taskqualitycheck: unexpected positional args: %v\n", flag.Args())
		os.Exit(2)
	}
	sum, err := run(*repoRoot)
	if err != nil {
		fmt.Fprintf(os.Stderr, "vlm61taskqualitycheck: %v\n", err)
		os.Exit(1)
	}
	fmt.Printf("vlm61taskqualitycheck: OK capability=%d/%d verified=%d mask_cases=%d mask_instances=%d mask_mean_iou=%.6f mask_boundary_f1=%.6f mask_mean_mae=%.6f reports_frozen=true\n",
		sum.CapabilityCases, sum.CapabilityPass, sum.CapabilityVerified,
		sum.MaskCases, sum.MaskInstances, sum.MaskMeanIoU, sum.MaskMeanBoundary, sum.MaskMeanMAE)
}

func run(repoRoot string) (gateSummary, error) {
	manifest, err := loadManifestBinding(repoRoot)
	if err != nil {
		return gateSummary{}, err
	}
	capRaw, err := os.ReadFile(filepath.Join(repoRoot, filepath.FromSlash(capabilityReportPath)))
	if err != nil {
		return gateSummary{}, fmt.Errorf("read capability report: %w", err)
	}
	if err := validateFrozenFile("capability report", capRaw, capabilityReportSHA, capabilityReportBytes); err != nil {
		return gateSummary{}, err
	}
	capFxRaw, err := os.ReadFile(filepath.Join(repoRoot, filepath.FromSlash(capabilityFixturesRel)))
	if err != nil {
		return gateSummary{}, fmt.Errorf("read capability fixtures manifest: %w", err)
	}
	capSum, err := validateCapabilityReport(capRaw, capFxRaw, repoRoot, manifest.tasks)
	if err != nil {
		return gateSummary{}, fmt.Errorf("capability report: %w", err)
	}

	maskRaw, err := os.ReadFile(filepath.Join(repoRoot, filepath.FromSlash(maskReportPath)))
	if err != nil {
		return gateSummary{}, fmt.Errorf("read mask report: %w", err)
	}
	if err := validateFrozenFile("mask report", maskRaw, maskReportSHA, maskReportBytes); err != nil {
		return gateSummary{}, err
	}
	maskFxRaw, err := os.ReadFile(filepath.Join(repoRoot, filepath.FromSlash(maskFixturesRel)))
	if err != nil {
		return gateSummary{}, fmt.Errorf("read mask fixtures manifest: %w", err)
	}
	maskSum, err := validateMaskReport(maskRaw, maskFxRaw, repoRoot, manifest.tasks)
	if err != nil {
		return gateSummary{}, fmt.Errorf("mask report: %w", err)
	}
	return gateSummary{
		CapabilityCases:    capSum.Total,
		CapabilityPass:     capSum.Pass,
		CapabilityVerified: capSum.Verified,
		MaskCases:          maskSum.N,
		MaskInstances:      maskSum.InstanceTP,
		MaskMeanIoU:        maskSum.IoUMean,
		MaskMeanBoundary:   maskSum.BoundaryF1,
		MaskMeanMAE:        maskSum.MAEMean,
	}, nil
}

func loadManifestBinding(repoRoot string) (manifestBinding, error) {
	path := filepath.Join(repoRoot, filepath.FromSlash(manifest2BPath))
	raw, err := os.ReadFile(path)
	if os.IsNotExist(err) {
		return manifestBinding{present: false, tasks: append([]string(nil), canonicalVerifiedTasks...)}, nil
	}
	if err != nil {
		return manifestBinding{}, fmt.Errorf("read 2B manifest: %w", err)
	}
	if err := validateFrozenFile("2B manifest", raw, manifest2BSHA, -1); err != nil {
		return manifestBinding{}, err
	}
	var m manifestMinimal
	if err := decodeLooseSingleJSON(raw, &m); err != nil {
		return manifestBinding{}, fmt.Errorf("parse 2B manifest: %w", err)
	}
	if !m.VLM.Capabilities.MaskDecoder {
		return manifestBinding{}, fmt.Errorf("2B manifest capabilities.mask_decoder=false, want true")
	}
	if !equalStrings(m.VLM.Capabilities.Tasks, canonicalVerifiedTasks) {
		return manifestBinding{}, fmt.Errorf("2B manifest capabilities.tasks=%v, want %v", m.VLM.Capabilities.Tasks, canonicalVerifiedTasks)
	}
	return manifestBinding{present: true, tasks: append([]string(nil), m.VLM.Capabilities.Tasks...)}, nil
}

func validateFrozenFile(label string, raw []byte, wantSHA string, wantBytes int) error {
	if wantBytes >= 0 && len(raw) != wantBytes {
		return fmt.Errorf("%s bytes=%d, want %d", label, len(raw), wantBytes)
	}
	if got := sha256Hex(raw); got != wantSHA {
		return fmt.Errorf("%s sha256=%s, want %s", label, got, wantSHA)
	}
	return nil
}

func validateLFTextFile(label string, raw []byte, wantSHA string) error {
	normalized := bytes.ReplaceAll(raw, []byte("\r\n"), []byte("\n"))
	if got := sha256Hex(normalized); got != wantSHA {
		return fmt.Errorf("%s sha256(LF)=%s, want %s", label, got, wantSHA)
	}
	return nil
}

func decodeSingleJSON(raw []byte, dst any) error {
	return decodeJSON(raw, dst, true)
}

func decodeLooseSingleJSON(raw []byte, dst any) error {
	return decodeJSON(raw, dst, false)
}

func decodeJSON(raw []byte, dst any, strict bool) error {
	dec := json.NewDecoder(bytes.NewReader(raw))
	if strict {
		dec.DisallowUnknownFields()
	}
	if err := dec.Decode(dst); err != nil {
		return err
	}
	if err := dec.Decode(&struct{}{}); err != io.EOF {
		if err == nil {
			return fmt.Errorf("unexpected trailing JSON value")
		}
		return fmt.Errorf("trailing data: %w", err)
	}
	if len(bytes.TrimSpace(raw)) == 0 {
		return fmt.Errorf("empty JSON document")
	}
	return nil
}

func sha256Hex(data []byte) string {
	sum := sha256.Sum256(data)
	return hex.EncodeToString(sum[:])
}

func validateRFC3339(label, value string) error {
	if strings.TrimSpace(value) == "" {
		return fmt.Errorf("%s is empty", label)
	}
	if _, err := time.Parse(time.RFC3339, value); err != nil {
		return fmt.Errorf("%s=%q is not RFC3339: %w", label, value, err)
	}
	return nil
}

func normalizeSlashPath(p string) string {
	return filepath.ToSlash(strings.ReplaceAll(p, "\\", "/"))
}

func containsString(values []string, want string) bool {
	for _, v := range values {
		if v == want {
			return true
		}
	}
	return false
}

func equalStrings(a, b []string) bool {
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

func equalFloat(a, b, tol float64) bool {
	d := a - b
	if d < 0 {
		d = -d
	}
	return d <= tol
}

func equalJSON(a, b any) bool {
	aj, err := json.Marshal(a)
	if err != nil {
		return false
	}
	bj, err := json.Marshal(b)
	if err != nil {
		return false
	}
	return bytes.Equal(aj, bj)
}

func equalFailureSamples(a, b []eval.FailureSample) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if !equalJSON(a[i], b[i]) {
			return false
		}
	}
	return true
}

func checkEnvelope(label string, env eval.ReportEnvelope, tasks []string) error {
	if env.EnvelopeVersion != "vlm-eval-report-v1" {
		return fmt.Errorf("%s envelope_version=%q", label, env.EnvelopeVersion)
	}
	if env.ManifestSHA256 != manifest2BSHA {
		return fmt.Errorf("%s manifest_sha256=%s, want %s", label, env.ManifestSHA256, manifest2BSHA)
	}
	if env.Model.Family != expectedModelFamily || env.Model.Revision != expectedModelRevision ||
		env.Model.ArtifactID != expectedArtifactID || env.Model.GraphContractVersion != expectedGraphVersion {
		return fmt.Errorf("%s model fingerprint=%+v does not match frozen 2B artifact", label, env.Model)
	}
	rf := env.RuntimeFingerprint
	if rf.Policy != "require_gpu" || rf.Variant != "fp16" || rf.ActivationDType != "float16" ||
		rf.Provider != "cuda" || rf.VisionProvider != "cuda" || rf.EmbedProvider != "cpu" ||
		rf.DecoderProvider != "cuda" || rf.MaskProvider != "cpu" || !rf.StrictEP || !rf.CUDAInitialized ||
		rf.ORTReportedVersion != expectedORTVersion {
		return fmt.Errorf("%s runtime_fingerprint=%+v does not match frozen CUDA/fp16 runtime", label, rf)
	}
	if !equalStrings(tasks, canonicalVerifiedTasks) {
		return fmt.Errorf("%s verified tasks=%v, want %v", label, tasks, canonicalVerifiedTasks)
	}
	return nil
}
