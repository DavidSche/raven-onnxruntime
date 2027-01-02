package main

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"reflect"
	"time"

	"github.com/DavidSche/raven-onnxruntime/tools/vlm_m65/internal/gate"
)

const (
	reportRelPath      = "tools/vlm_m65/out/m65_runtime_contract.json"
	manifestFixtureRel = "tools/vlm_m65/fixtures/runtime_manifest_fixture.json"
	m5MatrixRel        = "tools/vlm_m5/out/m5_ort_dll_matrix.json"
	m31ProfileRel      = "tools/vlm_m31/out/cross_task_profile.json"
	m35L5ReportRel     = "tools/vlm_m35/out/cuda-report-fp16-L5-e2e.json"
	m37BenchmarkRel    = "tools/vlm_m37/out/benchmark-report-fp16.json"

	frozenFixtureBytes  = 15873
	frozenFixtureSHA256 = "f91803c919490ad3426f3d13f6ac8745046abdf7f25eafe7a36409eb0a2003e0"
	frozenM5Bytes       = 3205
	frozenM5SHA256      = "63ea71ac4da91d3c69cc4e8ac57897af8b469da12e3bbecdddf93c5542d0e077"
	frozenM31Bytes      = 17335
	frozenM31SHA256     = "6b8609dd65a11c609f0900f88b68a8d3a2e526d0355a91831329d315f9ee1e55"
	frozenM35Bytes      = 6688
	frozenM35SHA256     = "671b352fc28c3cbb63c23a6f2b136549e7a95f67d5df5ff39dacd1c85c9e4306"
	frozenM37Bytes      = 17476
	frozenM37SHA256     = "3a89650a0c73a30cbfeea775554607ac25a020c8743649b983dc7fd1fc3cbcfd"
	frozenReportBytes   = 26137
	frozenReportSHA256  = "37dd10768bfc4305bf8095621a29d4bc36442a9bda242f8ebe105775d631aeb2"

	expectedSections       = 8
	expectedTotalChecks    = 108
	expectedConfigCases    = 16
	expectedManifestCases  = 13
	expectedMatrixEntries  = 5
	expectedMatrixTotal    = 7
	expectedCompatCases    = 16
	expectedExecutionCases = 25
	expectedEPSessions     = 4
	expectedEPCases        = 14
	expectedEPTotal        = 19
	expectedGraphCases     = 6
	expectedAPITotal       = 6
	expectedLifecycleCases = 5

	maxFrozenFileBytes = 64 << 20
)

type validationStats struct {
	Sections       int
	TotalChecks    int
	PassedChecks   int
	ConfigCases    int
	ManifestCases  int
	MatrixEntries  int
	CompatCases    int
	ExecutionCases int
	EPSessions     int
	EPCases        int
	GraphCases     int
	LifecycleCases int
	ReportSHA256   string
}

type frozenFileSpec struct {
	rel   string
	bytes int64
	sha   string
}

func validateRepo(repoRoot string) (validationStats, error) {
	specs := []frozenFileSpec{
		{manifestFixtureRel, frozenFixtureBytes, frozenFixtureSHA256},
		{m5MatrixRel, frozenM5Bytes, frozenM5SHA256},
		{m31ProfileRel, frozenM31Bytes, frozenM31SHA256},
		{m35L5ReportRel, frozenM35Bytes, frozenM35SHA256},
		{m37BenchmarkRel, frozenM37Bytes, frozenM37SHA256},
	}
	for _, spec := range specs {
		if _, _, err := readFrozenFile(repoRoot, spec.rel, spec.bytes, spec.sha); err != nil {
			return validationStats{}, err
		}
	}
	repRaw, _, err := readFrozenFile(repoRoot, reportRelPath, frozenReportBytes, frozenReportSHA256)
	if err != nil {
		return validationStats{}, err
	}
	return validateEvidence(repoRoot, repRaw)
}

func expectedSources() []gate.FileRef {
	return []gate.FileRef{
		{Path: manifestFixtureRel, Bytes: frozenFixtureBytes, SHA256: frozenFixtureSHA256},
		{Path: m5MatrixRel, Bytes: frozenM5Bytes, SHA256: frozenM5SHA256},
		{Path: m31ProfileRel, Bytes: frozenM31Bytes, SHA256: frozenM31SHA256},
		{Path: m35L5ReportRel, Bytes: frozenM35Bytes, SHA256: frozenM35SHA256},
		{Path: m37BenchmarkRel, Bytes: frozenM37Bytes, SHA256: frozenM37SHA256},
	}
}

func validateShape(rep gate.Report) error {
	if rep.Summary.Sections != expectedSections ||
		rep.Summary.TotalChecks != expectedTotalChecks ||
		rep.Summary.PassedChecks != expectedTotalChecks ||
		!rep.Summary.AllPassed {
		return fmt.Errorf("summary mismatch: %+v", rep.Summary)
	}
	checks := []struct {
		name      string
		total     int
		passed    int
		length    int
		lengthKey string
	}{
		{"config_validation", rep.ConfigValidation.Total, rep.ConfigValidation.Passed, len(rep.ConfigValidation.Cases), "cases"},
		{"manifest_checks", rep.ManifestChecks.Total, rep.ManifestChecks.Passed, len(rep.ManifestChecks.Cases) + 1, "baseline+cases"},
		{"ort_compat_matrix", rep.ORTCompatMatrix.Total, rep.ORTCompatMatrix.Passed, len(rep.ORTCompatMatrix.Entries) + 2, "entries+flags"},
		{"runtime_compat", rep.RuntimeCompat.Total, rep.RuntimeCompat.Passed, len(rep.RuntimeCompat.Cases), "cases"},
		{"execution_policy", rep.ExecutionPolicy.Total, rep.ExecutionPolicy.Passed, len(rep.ExecutionPolicy.Cases), "cases"},
		{"ep_assignment", rep.EPAssignment.Total, rep.EPAssignment.Passed, len(rep.EPAssignment.Sessions) + len(rep.EPAssignment.Cases) + 1, "sessions+cases+flag"},
		{"graph_contract", rep.GraphContract.Total, rep.GraphContract.Passed, len(rep.GraphContract.Cases), "cases"},
		{"api_contract", rep.APIContract.Total, rep.APIContract.Passed, len(rep.APIContract.Lifecycle) + 1, "lifecycle+constants"},
	}
	for _, c := range checks {
		if c.total != c.passed {
			return fmt.Errorf("%s passed=%d/%d", c.name, c.passed, c.total)
		}
		if c.length != c.total {
			return fmt.Errorf("%s %s=%d total=%d", c.name, c.lengthKey, c.length, c.total)
		}
	}
	if rep.ConfigValidation.Total != expectedConfigCases {
		return fmt.Errorf("config cases=%d want %d", rep.ConfigValidation.Total, expectedConfigCases)
	}
	if rep.ManifestChecks.Total != expectedManifestCases {
		return fmt.Errorf("manifest cases=%d want %d", rep.ManifestChecks.Total, expectedManifestCases)
	}
	if rep.ORTCompatMatrix.Total != expectedMatrixTotal || len(rep.ORTCompatMatrix.Entries) != expectedMatrixEntries {
		return fmt.Errorf("matrix total=%d entries=%d want %d/%d",
			rep.ORTCompatMatrix.Total, len(rep.ORTCompatMatrix.Entries), expectedMatrixTotal, expectedMatrixEntries)
	}
	if !rep.ORTCompatMatrix.SummaryConsistent || !rep.ORTCompatMatrix.EntryOutcomesAllConsistent {
		return fmt.Errorf("matrix consistency flags summary=%t outcomes=%t",
			rep.ORTCompatMatrix.SummaryConsistent, rep.ORTCompatMatrix.EntryOutcomesAllConsistent)
	}
	if rep.RuntimeCompat.Total != expectedCompatCases {
		return fmt.Errorf("runtime compat cases=%d want %d", rep.RuntimeCompat.Total, expectedCompatCases)
	}
	if rep.ExecutionPolicy.Total != expectedExecutionCases {
		return fmt.Errorf("execution cases=%d want %d", rep.ExecutionPolicy.Total, expectedExecutionCases)
	}
	if rep.EPAssignment.Total != expectedEPTotal || len(rep.EPAssignment.Sessions) != expectedEPSessions ||
		len(rep.EPAssignment.Cases) != expectedEPCases || !rep.EPAssignment.Consistency {
		return fmt.Errorf("ep assignment total=%d sessions=%d cases=%d consistent=%t",
			rep.EPAssignment.Total, len(rep.EPAssignment.Sessions), len(rep.EPAssignment.Cases), rep.EPAssignment.Consistency)
	}
	if rep.GraphContract.Total != expectedGraphCases {
		return fmt.Errorf("graph contract cases=%d want %d", rep.GraphContract.Total, expectedGraphCases)
	}
	if rep.APIContract.Total != expectedAPITotal || len(rep.APIContract.Lifecycle) != expectedLifecycleCases ||
		!rep.APIContract.ConstantsPassed {
		return fmt.Errorf("api contract total=%d lifecycle=%d constants_passed=%t",
			rep.APIContract.Total, len(rep.APIContract.Lifecycle), rep.APIContract.ConstantsPassed)
	}
	return nil
}

func validateEvidence(repoRoot string, reportRaw []byte) (validationStats, error) {
	rep, err := decodeReport(reportRaw)
	if err != nil {
		return validationStats{}, fmt.Errorf("report: %w", err)
	}
	if rep.SchemaVersion != gate.ReportSchema {
		return validationStats{}, fmt.Errorf("report schema_version=%q want %q", rep.SchemaVersion, gate.ReportSchema)
	}
	if rep.Tool != gate.ReportTool {
		return validationStats{}, fmt.Errorf("report tool=%q want %q", rep.Tool, gate.ReportTool)
	}
	if _, err := time.Parse(time.RFC3339, rep.GeneratedAt); err != nil {
		return validationStats{}, fmt.Errorf("report generated_at %q is not RFC3339: %w", rep.GeneratedAt, err)
	}
	if want := expectedSources(); !reflect.DeepEqual(rep.Sources, want) {
		return validationStats{}, fmt.Errorf("report sources mismatch: %+v", rep.Sources)
	}
	if err := validateShape(rep); err != nil {
		return validationStats{}, err
	}
	recomputed, err := gate.BuildReport(repoRoot, rep.GeneratedAt)
	if err != nil {
		return validationStats{}, fmt.Errorf("recompute runtime contract gate: %w", err)
	}
	if !reflect.DeepEqual(rep, *recomputed) {
		return validationStats{}, fmt.Errorf("frozen report disagrees with recomputed pure-Go runtime contract gate")
	}
	stats := validationStats{
		Sections:       rep.Summary.Sections,
		TotalChecks:    rep.Summary.TotalChecks,
		PassedChecks:   rep.Summary.PassedChecks,
		ConfigCases:    rep.ConfigValidation.Total,
		ManifestCases:  rep.ManifestChecks.Total,
		MatrixEntries:  len(rep.ORTCompatMatrix.Entries),
		CompatCases:    rep.RuntimeCompat.Total,
		ExecutionCases: rep.ExecutionPolicy.Total,
		EPSessions:     len(rep.EPAssignment.Sessions),
		EPCases:        len(rep.EPAssignment.Cases),
		GraphCases:     rep.GraphContract.Total,
		LifecycleCases: len(rep.APIContract.Lifecycle),
		ReportSHA256:   sha256Hex(reportRaw),
	}
	return stats, nil
}

func readFrozenFile(repoRoot, rel string, wantBytes int64, wantSHA string) ([]byte, string, error) {
	path := filepath.Join(repoRoot, filepath.FromSlash(rel))
	info, err := os.Stat(path)
	if err != nil {
		return nil, "", fmt.Errorf("stat frozen file %s: %w", rel, err)
	}
	if info.Size() > maxFrozenFileBytes {
		return nil, "", fmt.Errorf("frozen file %s size %d exceeds limit %d", rel, info.Size(), maxFrozenFileBytes)
	}
	if info.Size() != wantBytes {
		return nil, "", fmt.Errorf("frozen file %s size=%d want=%d", rel, info.Size(), wantBytes)
	}
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, "", fmt.Errorf("read frozen file %s: %w", rel, err)
	}
	got := sha256Hex(raw)
	if int64(len(raw)) != wantBytes {
		return nil, "", fmt.Errorf("frozen file %s bytes=%d want=%d", rel, len(raw), wantBytes)
	}
	if got != wantSHA {
		return nil, "", fmt.Errorf("frozen file %s sha256=%s want=%s", rel, got, wantSHA)
	}
	return raw, got, nil
}

func decodeReport(raw []byte) (gate.Report, error) {
	var rep gate.Report
	if err := decodeStrict(raw, &rep); err != nil {
		return rep, err
	}
	return rep, nil
}

func decodeStrict(raw []byte, out any) error {
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.DisallowUnknownFields()
	if err := dec.Decode(out); err != nil {
		return err
	}
	if err := dec.Decode(&struct{}{}); !errors.Is(err, io.EOF) {
		return errors.New("trailing data after JSON object")
	}
	return nil
}

func sha256Hex(raw []byte) string {
	sum := sha256.Sum256(raw)
	return hex.EncodeToString(sum[:])
}
