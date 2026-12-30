package main

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
)

func reportcheckRepoRoot(t *testing.T) string {
	t.Helper()
	dir, err := os.Getwd()
	if err != nil {
		t.Fatalf("getwd: %v", err)
	}
	for {
		if _, err := os.Stat(filepath.Join(dir, "go.mod")); err == nil {
			return dir
		}
		parent := filepath.Dir(dir)
		if parent == dir {
			t.Fatal("go.mod not found")
		}
		dir = parent
	}
}

func runReportcheck(t *testing.T, args ...string) (int, string, string) {
	t.Helper()
	var stdout, stderr bytes.Buffer
	code := run(args, &stdout, &stderr)
	return code, stdout.String(), stderr.String()
}

func TestArchivedEnvelopeReportsValidate(t *testing.T) {
	root := reportcheckRepoRoot(t)
	paths := []string{
		filepath.Join(root, "tools", "vlm_m5", "out", "m7_capability_envelope.json"),
		filepath.Join(root, "tools", "vlm_m6", "out", "mask_eval.json"),
	}
	code, stdout, stderr := runReportcheck(t, paths...)
	if code != 0 {
		t.Fatalf("reportcheck exit=%d stdout=%s stderr=%s", code, stdout, stderr)
	}
	if strings.Count(stdout, "OK   ") != 2 {
		t.Fatalf("stdout missing OK lines: %s", stdout)
	}
	if !strings.Contains(stderr, "legacy_without_envelope=0") || !strings.Contains(stderr, "require_envelope=true") {
		t.Fatalf("stderr=%s", stderr)
	}
}

func TestArchivedLegacyReportsRequireAllowLegacy(t *testing.T) {
	root := reportcheckRepoRoot(t)
	legacy := []string{
		filepath.Join(root, "tools", "vlm_m5", "out", "m5_detection_native_1280_limit1.json"),
		filepath.Join(root, "tools", "vlm_m5", "out", "m5_detection_json_960_limit1.json"),
		filepath.Join(root, "tools", "vlm_m5", "out", "m5_capability.json"),
		filepath.Join(root, "tools", "vlm_m5", "out", "m5_capability_v1_strict_syntax.json"),
	}
	code, stdout, stderr := runReportcheck(t, append([]string{"-allow-legacy"}, legacy...)...)
	if code != 0 {
		t.Fatalf("allow-legacy exit=%d stdout=%s stderr=%s", code, stdout, stderr)
	}
	if strings.Count(stdout, "OK   ") != len(legacy) {
		t.Fatalf("stdout=%s", stdout)
	}
	if !strings.Contains(stderr, "legacy_without_envelope=4") {
		t.Fatalf("stderr=%s", stderr)
	}

	code, stdout, _ = runReportcheck(t, legacy[0])
	if code != 1 {
		t.Fatalf("strict legacy exit=%d want 1 (stdout=%s)", code, stdout)
	}
	if !strings.Contains(stdout, "FAIL ") || !strings.Contains(stdout, "missing report envelope") {
		t.Fatalf("stdout=%s", stdout)
	}
}

func TestArchiveRoundTripAndFailureHandling(t *testing.T) {
	root := reportcheckRepoRoot(t)
	maskPath := filepath.Join(root, "tools", "vlm_m6", "out", "mask_eval.json")
	raw, err := os.ReadFile(maskPath)
	if err != nil {
		t.Fatalf("read mask report: %v", err)
	}
	sum := sha256.Sum256(raw)
	wantSHA := hex.EncodeToString(sum[:])

	archiveDir := filepath.Join(t.TempDir(), "archive")
	code, stdout, stderr := runReportcheck(t, "-archive-dir", archiveDir, maskPath)
	if code != 0 {
		t.Fatalf("archive exit=%d stdout=%s stderr=%s", code, stdout, stderr)
	}
	copied, err := os.ReadFile(filepath.Join(archiveDir, "mask_eval.json"))
	if err != nil {
		t.Fatalf("read archived report: %v", err)
	}
	if !bytes.Equal(copied, raw) {
		t.Fatal("archived report bytes differ from source")
	}
	manifestRaw, err := os.ReadFile(filepath.Join(archiveDir, reportArchiveManifestName))
	if err != nil {
		t.Fatalf("read archive manifest: %v", err)
	}
	var manifest archiveManifest
	if err := json.Unmarshal(manifestRaw, &manifest); err != nil {
		t.Fatalf("unmarshal archive manifest: %v", err)
	}
	if manifest.SchemaVersion != reportArchiveManifestSchema || manifest.Tool != reportcheckTool || !manifest.RequireEnvelope {
		t.Fatalf("manifest header=%+v", manifest)
	}
	if len(manifest.Reports) != 1 {
		t.Fatalf("manifest reports=%d want 1", len(manifest.Reports))
	}
	entry := manifest.Reports[0]
	if entry.Archived != "mask_eval.json" || entry.SHA256 != wantSHA || entry.Bytes != int64(len(raw)) ||
		entry.SchemaVersion != "m6-mask-eval-v1" || entry.Tool != "tools/vlm_m6/eval_masks" || !entry.HasEnvelope || entry.Records != 6 {
		t.Fatalf("archive entry=%+v (want sha=%s)", entry, wantSHA)
	}

	// Same basename from two source directories must fail before writing.
	dirA := filepath.Join(t.TempDir(), "a")
	dirB := filepath.Join(t.TempDir(), "b")
	for _, dir := range []string{dirA, dirB} {
		if err := os.MkdirAll(dir, 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(dir, "mask_eval.json"), raw, 0o644); err != nil {
			t.Fatal(err)
		}
	}
	collisionArchive := filepath.Join(t.TempDir(), "collision")
	code, stdout, stderr = runReportcheck(t, "-archive-dir", collisionArchive,
		filepath.Join(dirA, "mask_eval.json"), filepath.Join(dirB, "mask_eval.json"))
	if code != 1 || !strings.Contains(stderr, "collision") {
		t.Fatalf("collision exit=%d stdout=%s stderr=%s", code, stdout, stderr)
	}
	if _, err := os.Stat(filepath.Join(collisionArchive, reportArchiveManifestName)); !os.IsNotExist(err) {
		t.Fatalf("collision wrote archive manifest (err=%v)", err)
	}

	// A failing report skips archiving entirely.
	badFile := filepath.Join(t.TempDir(), "bad.json")
	if err := os.WriteFile(badFile, []byte(`{"schema_version":"m5-capability-v1"}`), 0o644); err != nil {
		t.Fatal(err)
	}
	failArchive := filepath.Join(t.TempDir(), "failed")
	code, stdout, stderr = runReportcheck(t, "-archive-dir", failArchive, badFile)
	if code != 1 || !strings.Contains(stdout, "FAIL ") || !strings.Contains(stderr, "archive skipped") {
		t.Fatalf("failure exit=%d stdout=%s stderr=%s", code, stdout, stderr)
	}
	if _, err := os.Stat(filepath.Join(failArchive, reportArchiveManifestName)); !os.IsNotExist(err) {
		t.Fatalf("failed validation wrote archive manifest (err=%v)", err)
	}
}

func TestRequireEnvelopeFlagSwitchAndConflict(t *testing.T) {
	root := reportcheckRepoRoot(t)
	legacy := filepath.Join(root, "tools", "vlm_m5", "out", "m5_capability.json")
	envelope := filepath.Join(root, "tools", "vlm_m6", "out", "mask_eval.json")

	// The explicit switch mirrors -allow-legacy without changing default strictness.
	code, stdout, stderr := runReportcheck(t, "-require-envelope=false", legacy)
	if code != 0 {
		t.Fatalf("require-envelope=false exit=%d stdout=%s stderr=%s", code, stdout, stderr)
	}
	if !strings.Contains(stdout, "OK   ") || !strings.Contains(stderr, "legacy_without_envelope=1") || !strings.Contains(stderr, "require_envelope=false") {
		t.Fatalf("stdout=%s stderr=%s", stdout, stderr)
	}

	code, stdout, stderr = runReportcheck(t, "-allow-legacy", "-require-envelope=false", legacy)
	if code != 0 {
		t.Fatalf("redundant legacy flags exit=%d stdout=%s stderr=%s", code, stdout, stderr)
	}

	code, _, stderr = runReportcheck(t, "-allow-legacy", "-require-envelope=true", legacy)
	if code != 2 || !strings.Contains(stderr, "conflicts with -require-envelope=true") {
		t.Fatalf("conflicting flags exit=%d stderr=%s", code, stderr)
	}

	code, stdout, stderr = runReportcheck(t, "-require-envelope=true", envelope)
	if code != 0 || !strings.Contains(stderr, "require_envelope=true") {
		t.Fatalf("explicit envelope exit=%d stdout=%s stderr=%s", code, stdout, stderr)
	}

	// Archive manifests must record the effective envelope requirement.
	archiveDir := filepath.Join(t.TempDir(), "legacy-archive")
	code, stdout, stderr = runReportcheck(t, "-require-envelope=false", "-archive-dir", archiveDir, legacy)
	if code != 0 {
		t.Fatalf("legacy archive exit=%d stdout=%s stderr=%s", code, stdout, stderr)
	}
	manifestRaw, err := os.ReadFile(filepath.Join(archiveDir, reportArchiveManifestName))
	if err != nil {
		t.Fatalf("read archive manifest: %v", err)
	}
	var manifest archiveManifest
	if err := json.Unmarshal(manifestRaw, &manifest); err != nil {
		t.Fatalf("unmarshal archive manifest: %v", err)
	}
	if manifest.RequireEnvelope || len(manifest.Reports) != 1 || manifest.Reports[0].HasEnvelope {
		t.Fatalf("legacy archive manifest=%+v", manifest)
	}

	code, _, stderr = runReportcheck(t)
	if code != 2 || !strings.Contains(stderr, "-require-envelope") {
		t.Fatalf("usage missing -require-envelope: exit=%d stderr=%s", code, stderr)
	}
}

func TestDirectoryScanUsageAndErrors(t *testing.T) {
	root := reportcheckRepoRoot(t)
	maskPath := filepath.Join(root, "tools", "vlm_m6", "out", "mask_eval.json")
	capPath := filepath.Join(root, "tools", "vlm_m5", "out", "m7_capability_envelope.json")
	rawMask, err := os.ReadFile(maskPath)
	if err != nil {
		t.Fatal(err)
	}
	rawCap, err := os.ReadFile(capPath)
	if err != nil {
		t.Fatal(err)
	}
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "mask.json"), rawMask, 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "cap.json"), rawCap, 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "ignored.txt"), []byte("not json"), 0o644); err != nil {
		t.Fatal(err)
	}
	code, stdout, stderr := runReportcheck(t, dir)
	if code != 0 || strings.Count(stdout, "OK   ") != 2 {
		t.Fatalf("directory scan exit=%d stdout=%s stderr=%s", code, stdout, stderr)
	}

	emptyDir := t.TempDir()
	code, _, stderr = runReportcheck(t, emptyDir)
	if code != 1 || !strings.Contains(stderr, "no report files found") {
		t.Fatalf("empty dir exit=%d stderr=%s", code, stderr)
	}
	code, _, stderr = runReportcheck(t)
	if code != 2 || !strings.Contains(stderr, reportCheckUsage) {
		t.Fatalf("no args exit=%d stderr=%s", code, stderr)
	}
	code, _, stderr = runReportcheck(t, "-unknown-flag")
	if code != 2 || !strings.Contains(stderr, "unknown-flag") {
		t.Fatalf("unknown flag exit=%d stderr=%s", code, stderr)
	}
	code, _, stderr = runReportcheck(t, filepath.Join(t.TempDir(), "missing.json"))
	if code != 1 || !strings.Contains(stderr, "stat ") {
		t.Fatalf("missing file exit=%d stderr=%s", code, stderr)
	}
}

func TestArtifactValidationReportsValidateAndArchive(t *testing.T) {
	root := reportcheckRepoRoot(t)
	modelDir := filepath.Join(root, "models", "vlm", "wevisone-vl-2b-onnx")
	if _, err := os.Stat(modelDir); err != nil {
		if os.IsNotExist(err) {
			t.Skip("model artifact directory not present; artifact validation reports are gated offline")
		}
		t.Fatalf("stat model dir: %v", err)
	}
	paths, err := filepath.Glob(filepath.Join(modelDir, "validation-report-*.json"))
	if err != nil {
		t.Fatalf("glob validation reports: %v", err)
	}
	if len(paths) == 0 {
		t.Skip("model artifact validation reports not present; reporting gate covered by eval fixture tests")
	}
	if len(paths) < 7 {
		t.Fatalf("expected at least 7 artifact validation reports when model dir is present, got %d (%v)", len(paths), paths)
	}

	code, stdout, stderr := runReportcheck(t, paths...)
	if code != 0 {
		t.Fatalf("artifact validation reportcheck exit=%d stdout=%s stderr=%s", code, stdout, stderr)
	}
	if strings.Count(stdout, "OK   ") != len(paths) {
		t.Fatalf("stdout missing OK lines: %s", stdout)
	}
	if !strings.Contains(stdout, "type=vlm_m1_validation") || !strings.Contains(stdout, "type=vlm_m6_mask_decoder_validation") {
		t.Fatalf("stdout missing report types: %s", stdout)
	}
	if !strings.Contains(stderr, "legacy_without_envelope=0") ||
		!strings.Contains(stderr, "artifact_validation_reports="+strconv.Itoa(len(paths))) ||
		!strings.Contains(stderr, "require_envelope=true") {
		t.Fatalf("stderr=%s", stderr)
	}

	// Archiving a validation report records the artifact report metadata.
	var visionPath string
	for _, p := range paths {
		if strings.Contains(filepath.Base(p), "fp32-L1-L2-vision") {
			visionPath = p
			break
		}
	}
	if visionPath == "" {
		t.Fatal("fp32 L1-L2 vision validation report not found")
	}
	archiveDir := filepath.Join(t.TempDir(), "artifact-archive")
	code, stdout, stderr = runReportcheck(t, "-archive-dir", archiveDir, visionPath)
	if code != 0 {
		t.Fatalf("artifact archive exit=%d stdout=%s stderr=%s", code, stdout, stderr)
	}
	manifestRaw, err := os.ReadFile(filepath.Join(archiveDir, reportArchiveManifestName))
	if err != nil {
		t.Fatalf("read archive manifest: %v", err)
	}
	var manifest archiveManifest
	if err := json.Unmarshal(manifestRaw, &manifest); err != nil {
		t.Fatalf("unmarshal archive manifest: %v", err)
	}
	if len(manifest.Reports) != 1 {
		t.Fatalf("archive reports=%d want 1", len(manifest.Reports))
	}
	entry := manifest.Reports[0]
	if entry.ReportType != "vlm_m1_validation" || entry.SchemaVersion != "1" ||
		entry.Tool != "tools/vlm_m1/04_validate_vision.py" || entry.HasEnvelope ||
		strings.Join(entry.Levels, ",") != "L1,L2" || entry.Precision != "fp32" ||
		entry.Samples != 12 || !entry.Pass {
		t.Fatalf("artifact archive entry=%+v", entry)
	}

	// A tampered validation report (pass=false) must fail closed.
	raw, err := os.ReadFile(visionPath)
	if err != nil {
		t.Fatalf("read validation report: %v", err)
	}
	var doc map[string]any
	if err := json.Unmarshal(raw, &doc); err != nil {
		t.Fatalf("unmarshal validation report: %v", err)
	}
	doc["pass"] = false
	tampered, err := json.Marshal(doc)
	if err != nil {
		t.Fatalf("marshal tampered validation report: %v", err)
	}
	badPath := filepath.Join(t.TempDir(), "validation-report-tampered.json")
	if err := os.WriteFile(badPath, tampered, 0o644); err != nil {
		t.Fatal(err)
	}
	code, stdout, stderr = runReportcheck(t, badPath)
	if code != 1 || !strings.Contains(stdout, "pass is false") {
		t.Fatalf("tampered validation report exit=%d stdout=%s stderr=%s", code, stdout, stderr)
	}
}
