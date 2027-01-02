package gate

import (
	"path/filepath"
	"testing"

	"github.com/DavidSche/raven-onnxruntime/vision/vlm"
)

func repoRootForTest(t *testing.T) string {
	t.Helper()
	root, err := filepath.Abs(filepath.Join("..", "..", "..", ".."))
	if err != nil {
		t.Fatalf("resolve repo root: %v", err)
	}
	return root
}

func TestBuildReportAllChecksPass(t *testing.T) {
	root := repoRootForTest(t)
	rep, err := BuildReport(root, "2027-01-02T00:00:00Z")
	if err != nil {
		t.Fatalf("BuildReport: %v", err)
	}
	if rep.SchemaVersion != ReportSchema || rep.Tool != ReportTool {
		t.Fatalf("report identity = %q/%q", rep.SchemaVersion, rep.Tool)
	}
	if len(rep.Sources) != 5 {
		t.Fatalf("sources len = %d, want 5", len(rep.Sources))
	}
	if rep.Summary.Sections != 8 {
		t.Fatalf("summary sections = %d, want 8", rep.Summary.Sections)
	}
	if rep.Summary.TotalChecks != 108 {
		t.Fatalf("summary total checks = %d, want 108", rep.Summary.TotalChecks)
	}
	if !rep.Summary.AllPassed || rep.Summary.PassedChecks != rep.Summary.TotalChecks {
		t.Fatalf("summary = %+v", rep.Summary)
	}
	sectionTotals := []struct {
		name     string
		total    int
		passed   int
		expected int
	}{
		{"config_validation", rep.ConfigValidation.Total, rep.ConfigValidation.Passed, 16},
		{"manifest_checks", rep.ManifestChecks.Total, rep.ManifestChecks.Passed, 13},
		{"ort_compat_matrix", rep.ORTCompatMatrix.Total, rep.ORTCompatMatrix.Passed, 7},
		{"runtime_compat", rep.RuntimeCompat.Total, rep.RuntimeCompat.Passed, 16},
		{"execution_policy", rep.ExecutionPolicy.Total, rep.ExecutionPolicy.Passed, 25},
		{"ep_assignment", rep.EPAssignment.Total, rep.EPAssignment.Passed, 19},
		{"graph_contract", rep.GraphContract.Total, rep.GraphContract.Passed, 6},
		{"api_contract", rep.APIContract.Total, rep.APIContract.Passed, 6},
	}
	totalSum := 0
	passedSum := 0
	for _, s := range sectionTotals {
		if s.total != s.expected {
			t.Errorf("%s total = %d, want %d", s.name, s.total, s.expected)
		}
		if s.passed != s.total {
			t.Errorf("%s passed = %d/%d", s.name, s.passed, s.total)
		}
		totalSum += s.total
		passedSum += s.passed
	}
	if totalSum != rep.Summary.TotalChecks || passedSum != rep.Summary.PassedChecks {
		t.Fatalf("summary sum mismatch: %d/%d vs %+v", passedSum, totalSum, rep.Summary)
	}
	if !rep.ORTCompatMatrix.SummaryConsistent || !rep.ORTCompatMatrix.EntryOutcomesAllConsistent {
		t.Fatalf("ort compat matrix consistency flags: %+v", rep.ORTCompatMatrix)
	}
	if !rep.EPAssignment.Consistency {
		t.Fatalf("ep assignment snapshot consistent = false")
	}
	if !rep.APIContract.ConstantsPassed {
		t.Fatalf("runtime constants mismatch: %+v", rep.APIContract.Constants)
	}
	if rep.ManifestChecks.Baseline.GotOutcome != outcomeManifestPassed {
		t.Fatalf("manifest baseline outcome = %q", rep.ManifestChecks.Baseline.GotOutcome)
	}
	if rep.ConfigValidation.Cases[0].Name != "default_config_valid" {
		t.Fatalf("config first case = %q", rep.ConfigValidation.Cases[0].Name)
	}
}

func TestEvaluateVersionAndAPIOutcomes(t *testing.T) {
	allow, err := EvaluateVersionAndAPI("1.32.0", 32, "1.32.0", 32)
	if err != nil || allow != compatAllow {
		t.Fatalf("allow = %q err=%v", allow, err)
	}
	below, err := EvaluateVersionAndAPI("1.32.0", 32, "1.31.1", 31)
	if err != nil || below != compatRejectBelowMin {
		t.Fatalf("below = %q err=%v", below, err)
	}
	apiBelow, err := EvaluateVersionAndAPI("1.32.0", 32, "1.32.0", 31)
	if err != nil || apiBelow != compatRejectAPIBelow {
		t.Fatalf("api below = %q err=%v", apiBelow, err)
	}
	if _, err := EvaluateVersionAndAPI("1.2.x", 32, "1.32.0", 32); err == nil {
		t.Fatalf("expected invalid min version error")
	}
	if _, err := EvaluateVersionAndAPI("1.32.0", 33, "1.32.0", 33); err == nil {
		t.Fatalf("expected unsupported API version error")
	}
}

func TestEvaluateRuntimeCompatRejectsBelowMinimum(t *testing.T) {
	err := EvaluateRuntimeCompat(baseCompatSpec(), RuntimeDescriptor{
		ORTVersion:    "1.31.1",
		ORTApiVersion: 31,
		Platform:      "windows-x64",
	})
	if err == nil {
		t.Fatalf("expected version rejection")
	}
}

func TestValidateExecutionRejectsCPUFallbackUnderRequireGPU(t *testing.T) {
	info := baseExecutionInfo()
	info.Provider = "cpu"
	info.CUDAInitialized = false
	info.StrictEP = false
	info.VisionProvider = "cpu"
	info.DecoderProvider = "cpu"
	info.MaskProvider = ""
	if err := ValidateExecution(info); err == nil {
		t.Fatalf("expected require_gpu provider rejection")
	}
	if err := ValidateExecution(baseExecutionInfo()); err != nil {
		t.Fatalf("baseline execution info rejected: %v", err)
	}
	if vlm.ExecutionAuto != "auto" {
		t.Fatalf("unexpected ExecutionAuto=%q", vlm.ExecutionAuto)
	}
}

func TestBuildReportRejectsMissingSources(t *testing.T) {
	if _, err := BuildReport(t.TempDir(), "2027-01-02T00:00:00Z"); err == nil {
		t.Fatalf("expected missing source error")
	}
}
