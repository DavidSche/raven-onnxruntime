// Command ortmatrixcheck validates the ONNX Runtime multi-DLL compatibility
// matrix report (tools/vlm_m5/11_ort_dll_matrix.py) in pure Go. It checks
// schema/provenance invariants, verifies that each entry's expected VLM
// compatibility outcome follows from manifest min_ort_version, enforces
// pass=true for every ORT and VLM run, recomputes summary counts from entries,
// and optionally binds the report to a local manifest.json file.
package main

import (
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"regexp"
	"strconv"
	"strings"
	"time"
)

const (
	expectedSchema            = "m5-ort-dll-matrix-v1"
	expectedTool              = "tools/vlm_m5/11_ort_dll_matrix.py"
	expectedProbe             = "tools/vlm_m5/ortprobe"
	rejectTestName            = "TestRealModelRuntimeCompatRejectBelowMinORT"
	allowTestName             = "TestRealModelExecutionPolicies/cpu_only_never_loads_cuda_provider"
	expectedORTTestPackage    = "./ort"
	expectedOutcomeAllow      = "allow"
	expectedOutcomeReject     = "reject_below_min"
	maxSupportedAPIVersion    = 32
	ortMatrixCheckUsageString = "usage: ortmatrixcheck [-manifest PATH] REPORT..."
)

var (
	sha256Pattern  = regexp.MustCompile(`^[0-9a-f]{64}$`)
	variantPattern = regexp.MustCompile(`^[A-Za-z0-9._-]+$`)
)

type report struct {
	Schema      string        `json:"schema"`
	Tool        string        `json:"tool"`
	Probe       string        `json:"probe"`
	GeneratedAt string        `json:"generated_at"`
	GoVersion   string        `json:"go_version"`
	GoOS        string        `json:"goos"`
	GoArch      string        `json:"goarch"`
	Manifest    manifestInfo  `json:"manifest"`
	VLMVariant  string        `json:"vlm_variant"`
	Entries     []entry       `json:"entries"`
	Summary     summaryCounts `json:"summary"`
}

type manifestInfo struct {
	Path                 string `json:"path"`
	SHA256               string `json:"sha256"`
	GraphContractVersion *int   `json:"graph_contract_version"`
	MinORTVersion        string `json:"min_ort_version"`
	ORTApiVersion        *int   `json:"ort_api_version"`
}

type entry struct {
	DLL                string    `json:"dll"`
	SHA256             string    `json:"sha256"`
	ReportedVersion    string    `json:"reported_version"`
	ReportedAPIVersion *int      `json:"reported_api_version"`
	ORTTests           ortTests  `json:"ort_tests"`
	VLMCompat          vlmCompat `json:"vlm_compat"`
}

type ortTests struct {
	Package     string   `json:"package"`
	Passed      *bool    `json:"passed"`
	FailedTests []string `json:"failed_tests"`
	Error       string   `json:"error,omitempty"`
}

type vlmCompat struct {
	Expected string `json:"expected"`
	Test     string `json:"test"`
	Passed   *bool  `json:"passed"`
	Error    string `json:"error,omitempty"`
}

type summaryCounts struct {
	Total          *int `json:"total"`
	Passed         *int `json:"passed"`
	Allow          *int `json:"allow"`
	RejectBelowMin *int `json:"reject_below_min"`
}

type manifestFile struct {
	VLM struct {
		GraphContractVersion int `json:"graph_contract_version"`
		RuntimeCompat        struct {
			MinORTVersion string `json:"min_ort_version"`
			ORTApiVersion int    `json:"ort_api_version"`
		} `json:"runtime_compat"`
	} `json:"vlm"`
}

type manifestBinding struct {
	SHA256               string
	GraphContractVersion int
	MinORTVersion        string
	ORTApiVersion        int
}

func parseSemver(text string) ([3]int, error) {
	var out [3]int
	parts := strings.Split(strings.TrimSpace(text), ".")
	if len(parts) != 3 {
		return out, fmt.Errorf("invalid semantic version %q", text)
	}
	for i, part := range parts {
		if part == "" || (len(part) > 1 && part[0] == '0') {
			return out, fmt.Errorf("invalid semantic version %q", text)
		}
		for _, r := range part {
			if r < '0' || r > '9' {
				return out, fmt.Errorf("invalid semantic version %q", text)
			}
		}
		n, err := strconv.Atoi(part)
		if err != nil {
			return out, fmt.Errorf("invalid semantic version %q", text)
		}
		out[i] = n
	}
	return out, nil
}

func compareSemver(a, b [3]int) int {
	for i := 0; i < 3; i++ {
		if a[i] < b[i] {
			return -1
		}
		if a[i] > b[i] {
			return 1
		}
	}
	return 0
}

func validateRelativePath(path string, requireLibDLL bool) error {
	if path == "" {
		return errors.New("path is empty")
	}
	if strings.HasPrefix(path, "/") || strings.Contains(path, "\\") {
		return fmt.Errorf("path %q must be a relative POSIX path", path)
	}
	parts := strings.Split(path, "/")
	for _, part := range parts {
		if part == "" || part == "." || part == ".." {
			return fmt.Errorf("path %q contains invalid segment %q", path, part)
		}
	}
	if requireLibDLL {
		if len(parts) < 3 || parts[len(parts)-2] != "lib" || parts[len(parts)-1] != "onnxruntime.dll" {
			return fmt.Errorf("dll path %q must end with /lib/onnxruntime.dll", path)
		}
	} else if !strings.HasSuffix(path, "/manifest.json") {
		return fmt.Errorf("manifest path %q must end with /manifest.json", path)
	}
	return nil
}

func validateManifest(report *report, binding *manifestBinding) error {
	if err := validateRelativePath(report.Manifest.Path, false); err != nil {
		return fmt.Errorf("manifest.path: %w", err)
	}
	if !sha256Pattern.MatchString(report.Manifest.SHA256) {
		return fmt.Errorf("manifest.sha256=%q must be 64 lowercase hex characters", report.Manifest.SHA256)
	}
	if _, err := parseSemver(report.Manifest.MinORTVersion); err != nil {
		return fmt.Errorf("manifest.min_ort_version: %w", err)
	}
	if report.Manifest.ORTApiVersion == nil || *report.Manifest.ORTApiVersion <= 0 || *report.Manifest.ORTApiVersion > maxSupportedAPIVersion {
		return fmt.Errorf("manifest.ort_api_version must be in 1..%d, got %v", maxSupportedAPIVersion, report.Manifest.ORTApiVersion)
	}
	if report.Manifest.GraphContractVersion == nil || *report.Manifest.GraphContractVersion <= 0 {
		return fmt.Errorf("manifest.graph_contract_version must be > 0, got %v", report.Manifest.GraphContractVersion)
	}
	if binding != nil {
		if report.Manifest.SHA256 != binding.SHA256 {
			return fmt.Errorf("manifest.sha256=%q does not match manifest file sha256=%q", report.Manifest.SHA256, binding.SHA256)
		}
		if report.Manifest.MinORTVersion != binding.MinORTVersion {
			return fmt.Errorf("manifest.min_ort_version=%q does not match manifest file %q", report.Manifest.MinORTVersion, binding.MinORTVersion)
		}
		if *report.Manifest.ORTApiVersion != binding.ORTApiVersion {
			return fmt.Errorf("manifest.ort_api_version=%d does not match manifest file %d", *report.Manifest.ORTApiVersion, binding.ORTApiVersion)
		}
		if *report.Manifest.GraphContractVersion != binding.GraphContractVersion {
			return fmt.Errorf("manifest.graph_contract_version=%d does not match manifest file %d", *report.Manifest.GraphContractVersion, binding.GraphContractVersion)
		}
	}
	return nil
}

func validateReport(report *report, binding *manifestBinding) error {
	if report.Schema != expectedSchema {
		return fmt.Errorf("schema=%q want %q", report.Schema, expectedSchema)
	}
	if report.Tool != expectedTool {
		return fmt.Errorf("tool=%q want %q", report.Tool, expectedTool)
	}
	if report.Probe != expectedProbe {
		return fmt.Errorf("probe=%q want %q", report.Probe, expectedProbe)
	}
	if report.GeneratedAt == "" {
		return errors.New("generated_at is empty")
	}
	if _, err := time.Parse(time.RFC3339, report.GeneratedAt); err != nil {
		return fmt.Errorf("generated_at=%q is not RFC3339: %w", report.GeneratedAt, err)
	}
	if !strings.HasPrefix(report.GoVersion, "go version go") {
		return fmt.Errorf("go_version=%q is not a go version string", report.GoVersion)
	}
	if report.GoOS == "" {
		return errors.New("goos is empty")
	}
	if report.GoArch == "" {
		return errors.New("goarch is empty")
	}
	if !variantPattern.MatchString(report.VLMVariant) {
		return fmt.Errorf("vlm_variant=%q is invalid", report.VLMVariant)
	}
	if err := validateManifest(report, binding); err != nil {
		return err
	}
	minVersion, _ := parseSemver(report.Manifest.MinORTVersion)
	if len(report.Entries) == 0 {
		return errors.New("entries is empty")
	}
	seenDLL := make(map[string]bool, len(report.Entries))
	var prevVersion [3]int
	prevDLL := ""
	for i := range report.Entries {
		e := &report.Entries[i]
		prefix := fmt.Sprintf("entries[%d]", i)
		if err := validateRelativePath(e.DLL, true); err != nil {
			return fmt.Errorf("%s.dll: %w", prefix, err)
		}
		if seenDLL[e.DLL] {
			return fmt.Errorf("%s.dll=%q is duplicated", prefix, e.DLL)
		}
		seenDLL[e.DLL] = true
		if !sha256Pattern.MatchString(e.SHA256) {
			return fmt.Errorf("%s.sha256=%q must be 64 lowercase hex characters", prefix, e.SHA256)
		}
		ver, err := parseSemver(e.ReportedVersion)
		if err != nil {
			return fmt.Errorf("%s.reported_version: %w", prefix, err)
		}
		if i > 0 {
			cmp := compareSemver(ver, prevVersion)
			if cmp < 0 || (cmp == 0 && e.DLL <= prevDLL) {
				return fmt.Errorf("%s entries must be sorted by (reported_version, dll), got %s/%s after %s/%s", prefix, e.ReportedVersion, e.DLL, formatSemver(prevVersion), prevDLL)
			}
		}
		prevVersion, prevDLL = ver, e.DLL
		if e.ReportedAPIVersion == nil || *e.ReportedAPIVersion <= 0 || *e.ReportedAPIVersion > maxSupportedAPIVersion {
			return fmt.Errorf("%s.reported_api_version must be in 1..%d, got %v", prefix, maxSupportedAPIVersion, e.ReportedAPIVersion)
		}
		if ver[0] == 1 {
			wantAPI := ver[1]
			if wantAPI > maxSupportedAPIVersion {
				wantAPI = maxSupportedAPIVersion
			}
			if *e.ReportedAPIVersion != wantAPI {
				return fmt.Errorf("%s.reported_api_version=%d is inconsistent with reported_version=%s (want %d)", prefix, *e.ReportedAPIVersion, e.ReportedVersion, wantAPI)
			}
		}
		if e.ORTTests.Package != expectedORTTestPackage {
			return fmt.Errorf("%s.ort_tests.package=%q want %q", prefix, e.ORTTests.Package, expectedORTTestPackage)
		}
		if e.ORTTests.Passed == nil || !*e.ORTTests.Passed {
			return fmt.Errorf("%s.ort_tests.passed must be true", prefix)
		}
		if e.ORTTests.FailedTests == nil {
			return fmt.Errorf("%s.ort_tests.failed_tests is required (use [] when empty)", prefix)
		}
		if len(e.ORTTests.FailedTests) != 0 {
			return fmt.Errorf("%s.ort_tests.failed_tests must be empty, got %v", prefix, e.ORTTests.FailedTests)
		}
		if e.ORTTests.Error != "" {
			return fmt.Errorf("%s.ort_tests.error must be empty, got %q", prefix, e.ORTTests.Error)
		}
		wantOutcome := expectedOutcomeAllow
		wantTest := allowTestName
		if compareSemver(ver, minVersion) < 0 {
			wantOutcome = expectedOutcomeReject
			wantTest = rejectTestName
		}
		if e.VLMCompat.Expected != wantOutcome {
			return fmt.Errorf("%s.vlm_compat.expected=%q want %q for reported_version=%s min_ort_version=%s", prefix, e.VLMCompat.Expected, wantOutcome, e.ReportedVersion, report.Manifest.MinORTVersion)
		}
		if e.VLMCompat.Test != wantTest {
			return fmt.Errorf("%s.vlm_compat.test=%q want %q for expected=%s", prefix, e.VLMCompat.Test, wantTest, wantOutcome)
		}
		if e.VLMCompat.Passed == nil || !*e.VLMCompat.Passed {
			return fmt.Errorf("%s.vlm_compat.passed must be true", prefix)
		}
		if e.VLMCompat.Error != "" {
			return fmt.Errorf("%s.vlm_compat.error must be empty, got %q", prefix, e.VLMCompat.Error)
		}
		if wantOutcome == expectedOutcomeAllow && *e.ReportedAPIVersion < *report.Manifest.ORTApiVersion {
			return fmt.Errorf("%s.reported_api_version=%d is below manifest ort_api_version=%d for allowed entry", prefix, *e.ReportedAPIVersion, *report.Manifest.ORTApiVersion)
		}
	}
	computed := struct {
		total, passed, allow, reject int
	}{
		total: len(report.Entries),
	}
	for i := range report.Entries {
		e := &report.Entries[i]
		if e.ORTTests.Passed != nil && *e.ORTTests.Passed && e.VLMCompat.Passed != nil && *e.VLMCompat.Passed {
			computed.passed++
		}
		switch e.VLMCompat.Expected {
		case expectedOutcomeAllow:
			computed.allow++
		case expectedOutcomeReject:
			computed.reject++
		}
	}
	if report.Summary.Total == nil || report.Summary.Passed == nil || report.Summary.Allow == nil || report.Summary.RejectBelowMin == nil {
		return errors.New("summary fields total/passed/allow/reject_below_min are required")
	}
	if *report.Summary.Total != computed.total {
		return fmt.Errorf("summary.total=%d does not match entries length %d", *report.Summary.Total, computed.total)
	}
	if *report.Summary.Passed != computed.passed {
		return fmt.Errorf("summary.passed=%d does not match passed entries %d", *report.Summary.Passed, computed.passed)
	}
	if *report.Summary.Allow != computed.allow {
		return fmt.Errorf("summary.allow=%d does not match allow entries %d", *report.Summary.Allow, computed.allow)
	}
	if *report.Summary.RejectBelowMin != computed.reject {
		return fmt.Errorf("summary.reject_below_min=%d does not match reject entries %d", *report.Summary.RejectBelowMin, computed.reject)
	}
	return nil
}

func formatSemver(v [3]int) string {
	return fmt.Sprintf("%d.%d.%d", v[0], v[1], v[2])
}

func readBinding(path string) (*manifestBinding, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var mf manifestFile
	if err := json.Unmarshal(data, &mf); err != nil {
		return nil, fmt.Errorf("parse manifest: %w", err)
	}
	if _, err := parseSemver(mf.VLM.RuntimeCompat.MinORTVersion); err != nil {
		return nil, fmt.Errorf("manifest min_ort_version: %w", err)
	}
	if mf.VLM.RuntimeCompat.ORTApiVersion <= 0 {
		return nil, fmt.Errorf("manifest ort_api_version must be > 0, got %d", mf.VLM.RuntimeCompat.ORTApiVersion)
	}
	if mf.VLM.GraphContractVersion <= 0 {
		return nil, fmt.Errorf("manifest graph_contract_version must be > 0, got %d", mf.VLM.GraphContractVersion)
	}
	return &manifestBinding{
		SHA256:               sha256Bytes(data),
		GraphContractVersion: mf.VLM.GraphContractVersion,
		MinORTVersion:        mf.VLM.RuntimeCompat.MinORTVersion,
		ORTApiVersion:        mf.VLM.RuntimeCompat.ORTApiVersion,
	}, nil
}

func validateFile(path string, binding *manifestBinding) (*report, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var rep report
	if err := json.Unmarshal(data, &rep); err != nil {
		return nil, fmt.Errorf("parse report: %w", err)
	}
	if err := validateReport(&rep, binding); err != nil {
		return nil, err
	}
	return &rep, nil
}

func run(args []string, stdout, stderr io.Writer) int {
	fs := flag.NewFlagSet("ortmatrixcheck", flag.ContinueOnError)
	fs.SetOutput(stderr)
	manifestPath := fs.String("manifest", "", "optional manifest.json path to bind report provenance against")
	if err := fs.Parse(args); err != nil {
		if !errors.Is(err, flag.ErrHelp) {
			fmt.Fprintln(stderr, ortMatrixCheckUsageString)
		}
		return 2
	}
	paths := fs.Args()
	if len(paths) == 0 {
		fmt.Fprintln(stderr, ortMatrixCheckUsageString)
		return 2
	}
	var binding *manifestBinding
	if *manifestPath != "" {
		var err error
		binding, err = readBinding(*manifestPath)
		if err != nil {
			fmt.Fprintf(stderr, "ortmatrixcheck: read manifest %s: %v\n", *manifestPath, err)
			return 2
		}
	}
	passed, failed := 0, 0
	for _, path := range paths {
		rep, err := validateFile(path, binding)
		if err != nil {
			failed++
			fmt.Fprintf(stderr, "FAIL %s: %v\n", path, err)
			continue
		}
		passed++
		fmt.Fprintf(stdout, "OK   %s schema=%s entries=%d allow=%d reject_below_min=%d manifest_sha256=%s\n",
			path, rep.Schema, *rep.Summary.Total, *rep.Summary.Allow, *rep.Summary.RejectBelowMin, rep.Manifest.SHA256)
	}
	fmt.Fprintf(stdout, "ortmatrixcheck: validated %d report(s): passed=%d failed=%d\n", len(paths), passed, failed)
	if failed > 0 {
		return 1
	}
	return 0
}

func main() {
	os.Exit(run(os.Args[1:], os.Stdout, os.Stderr))
}
