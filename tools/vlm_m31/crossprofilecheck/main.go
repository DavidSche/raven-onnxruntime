// Command crossprofilecheck validates the frozen m31-cross-task-profile-v1
// report in pure Go: closed schema decode, frozen manifest/graph pins,
// runtime placement, EP assignment node splits, per-record unified timing
// invariants, and exact deterministic summary recomputation.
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

	"github.com/DavidSche/raven-onnxruntime/tools/vlm_m31/internal/crossprofile"
)

const defaultReportPath = "tools/vlm_m31/out/cross_task_profile.json"

func main() {
	reportPath := flag.String("report", defaultReportPath, "frozen cross-task profile report path")
	manifestPath := flag.String("manifest", "", "optional manifest.json to bind report manifest_sha256")
	expectedManifest := flag.String("expected-manifest-sha256", "", "optional expected manifest SHA-256 override")
	flag.Parse()

	if err := run(*reportPath, *manifestPath, *expectedManifest); err != nil {
		fmt.Fprintf(os.Stderr, "crossprofilecheck: %v\n", err)
		os.Exit(1)
	}
}

func run(reportPath, manifestPath, expectedManifest string) error {
	report, raw, err := loadReport(reportPath)
	if err != nil {
		return err
	}
	if err := validateReport(report); err != nil {
		return fmt.Errorf("%s: %w", reportPath, err)
	}
	if manifestPath != "" {
		data, err := os.ReadFile(manifestPath)
		if err != nil {
			return fmt.Errorf("read manifest: %w", err)
		}
		got := sha256Hex(data)
		if got != report.ManifestSHA256 {
			return fmt.Errorf("manifest sha256=%s report manifest_sha256=%s", got, report.ManifestSHA256)
		}
	}
	if expectedManifest != "" && expectedManifest != report.ManifestSHA256 {
		return fmt.Errorf("expected manifest sha256=%s report manifest_sha256=%s", expectedManifest, report.ManifestSHA256)
	}
	fmt.Printf("OK %s schema=%s tool=%s method=%s images=%d records=%d tasks=%d manifest=%s sha256=%s\n",
		reportPath, report.SchemaVersion, report.Tool, report.Method, len(report.Dataset.Images), len(report.Records), len(report.Protocol.Tasks),
		report.ManifestSHA256, sha256Hex(raw))
	for i := range report.Summary {
		s := report.Summary[i]
		fmt.Printf("  task=%s runs=%d errors=%d generate_ms_total=%.3f mask_decode_ms_total=%.3f total_ms_total=%.3f parsed_boxes=%d parsed_points=%d masks=%d\n",
			s.Task, s.Runs, s.Errors, s.GenerateMSTotal, s.MaskDecodeMSTotal, s.TotalMSTotal, s.ParsedBoxesTotal, s.ParsedPointsTotal, s.MasksTotal)
	}
	if d, ok := report.EPAssignment.Sessions["decoder"]; ok {
		fmt.Printf("  ep_snapshot=%s decoder_total_nodes=%d decoder_providers=%d vision_total_nodes=%d embed_total_nodes=%d mask_recorded=%t mask_provider=%s\n",
			report.EPAssignment.Snapshot, d.TotalNodes, len(d.Providers),
			report.EPAssignment.Sessions["vision"].TotalNodes, report.EPAssignment.Sessions["embed"].TotalNodes,
			report.EPAssignment.Sessions["mask_decoder"].Recorded, report.RuntimeFingerprint.MaskProvider)
	}
	return nil
}

func loadReport(path string) (*crossprofile.Report, []byte, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, nil, fmt.Errorf("read report: %w", err)
	}
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.DisallowUnknownFields()
	var report crossprofile.Report
	if err := dec.Decode(&report); err != nil {
		return nil, raw, fmt.Errorf("decode report: %w", err)
	}
	var extra any
	if err := dec.Decode(&extra); err != io.EOF {
		if err == nil {
			return nil, raw, fmt.Errorf("decode report: trailing JSON value")
		}
		return nil, raw, fmt.Errorf("decode report trailing: %w", err)
	}
	return &report, raw, nil
}

func validateReport(report *crossprofile.Report) error {
	return crossprofile.ValidateBasic(report)
}

func sha256Hex(data []byte) string {
	sum := sha256.Sum256(data)
	return hex.EncodeToString(sum[:])
}
