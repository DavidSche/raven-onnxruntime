// Command reportcheck validates serialized VLM evaluation reports against the
// shared report envelope and per-tool schema contract in vision/vlm/eval, and
// validates artifact validation reports (vlm_m1_validation and
// vlm_m6_mask_decoder_validation) against the design §4.5.2 provenance contract.
// It is intended for CI archival checks over historical and new reports; with
// -archive-dir it copies validated reports and writes an archive manifest with
// SHA-256 fingerprints after all reports pass validation.
package main

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"time"

	"github.com/DavidSche/raven-onnxruntime/vision/vlm/eval"
)

const (
	reportcheckTool                 = "tools/vlm_m5/reportcheck"
	reportArchiveManifestSchema     = "vlm-report-archive-v1"
	reportArchiveManifestName       = "archive_manifest.json"
	reportCheckUsage                = "usage: reportcheck [-require-envelope[=BOOL]] [-allow-legacy] [-archive-dir DIR] REPORT_OR_DIR..."
	reportCheckArchiveSuffixLogNote = "archive manifest records SHA-256 fingerprints of validated reports"
)

type checkResult struct {
	Path           string   `json:"path"`
	SchemaVersion  string   `json:"schema_version,omitempty"`
	Tool           string   `json:"tool,omitempty"`
	ReportType     string   `json:"report_type,omitempty"`
	HasEnvelope    bool     `json:"has_envelope"`
	Levels         []string `json:"levels,omitempty"`
	Precision      string   `json:"precision,omitempty"`
	Samples        int      `json:"samples,omitempty"`
	Pass           bool     `json:"pass,omitempty"`
	Datasets       int      `json:"datasets,omitempty"`
	Cases          int      `json:"cases,omitempty"`
	Records        int      `json:"records,omitempty"`
	FailureSamples int      `json:"failure_samples,omitempty"`
	OK             bool     `json:"ok"`
	Error          string   `json:"error,omitempty"`
}

type archiveEntry struct {
	Source         string   `json:"source"`
	Archived       string   `json:"archived"`
	SHA256         string   `json:"sha256"`
	Bytes          int64    `json:"bytes"`
	SchemaVersion  string   `json:"schema_version"`
	Tool           string   `json:"tool"`
	ReportType     string   `json:"report_type,omitempty"`
	HasEnvelope    bool     `json:"has_envelope"`
	Levels         []string `json:"levels,omitempty"`
	Precision      string   `json:"precision,omitempty"`
	Samples        int      `json:"samples,omitempty"`
	Pass           bool     `json:"pass,omitempty"`
	Datasets       int      `json:"datasets,omitempty"`
	Cases          int      `json:"cases,omitempty"`
	Records        int      `json:"records,omitempty"`
	FailureSamples int      `json:"failure_samples,omitempty"`
}

type archiveManifest struct {
	SchemaVersion   string         `json:"schema_version"`
	Tool            string         `json:"tool"`
	GeneratedAt     string         `json:"generated_at"`
	RequireEnvelope bool           `json:"require_envelope"`
	Notes           []string       `json:"notes"`
	Reports         []archiveEntry `json:"reports"`
}

func main() {
	os.Exit(run(os.Args[1:], os.Stdout, os.Stderr))
}

func run(args []string, stdout, stderr io.Writer) int {
	fs := flag.NewFlagSet("reportcheck", flag.ContinueOnError)
	fs.SetOutput(stderr)
	requireEnvelopeFlag := fs.Bool("require-envelope", true, "require the vlm-eval-report-v1 envelope (set=false to allow pre-envelope historical reports)")
	allowLegacy := fs.Bool("allow-legacy", false, "alias for -require-envelope=false (allow pre-envelope historical reports)")
	archiveDir := fs.String("archive-dir", "", "optional directory to copy validated reports and write archive_manifest.json")
	fs.Usage = func() {
		fmt.Fprintln(stderr, reportCheckUsage)
		fs.PrintDefaults()
	}
	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return 0
		}
		return 2
	}
	requireEnvelopeExplicit := false
	fs.Visit(func(f *flag.Flag) {
		if f.Name == "require-envelope" {
			requireEnvelopeExplicit = true
		}
	})
	if *allowLegacy && requireEnvelopeExplicit && *requireEnvelopeFlag {
		fmt.Fprintln(stderr, "reportcheck: -allow-legacy conflicts with -require-envelope=true")
		return 2
	}
	if fs.NArg() == 0 {
		fs.Usage()
		return 2
	}
	paths, err := collectReportPaths(fs.Args())
	if err != nil {
		fmt.Fprintf(stderr, "reportcheck: %v\n", err)
		return 1
	}
	if len(paths) == 0 {
		fmt.Fprintln(stderr, "reportcheck: no report files found")
		return 1
	}
	requireEnvelope := *requireEnvelopeFlag && !*allowLegacy
	opts := eval.ReportValidationOptions{RequireEnvelope: requireEnvelope}
	results := make([]checkResult, 0, len(paths))
	rawByPath := make(map[string][]byte, len(paths))
	failed := 0
	legacy := 0
	artifactReports := 0
	for _, path := range paths {
		raw, readErr := os.ReadFile(path)
		var res checkResult
		res.Path = path
		if readErr != nil {
			res.Error = fmt.Sprintf("read report: %v", readErr)
		} else {
			rawByPath[path] = raw
			validation, valErr := eval.ValidateReport(raw, opts)
			if valErr != nil {
				res.Error = valErr.Error()
			} else {
				res.OK = true
				res.SchemaVersion = validation.SchemaVersion
				res.Tool = validation.Tool
				res.ReportType = validation.ReportType
				res.HasEnvelope = validation.HasEnvelope
				res.Levels = validation.Levels
				res.Precision = validation.Precision
				res.Samples = validation.Samples
				res.Pass = validation.Pass
				res.Datasets = validation.Datasets
				res.Cases = validation.Cases
				res.Records = validation.Records
				res.FailureSamples = validation.FailureSamples
				if res.ReportType != "" {
					artifactReports++
				} else if !res.HasEnvelope {
					legacy++
				}
			}
		}
		results = append(results, res)
		if res.OK {
			if res.ReportType != "" {
				fmt.Fprintf(stdout, "OK   %s schema=%s tool=%s envelope=%t datasets=%d cases=%d records=%d failure_samples=%d type=%s levels=%s precision=%s samples=%d pass=%t\n",
					res.Path, res.SchemaVersion, res.Tool, res.HasEnvelope, res.Datasets, res.Cases, res.Records, res.FailureSamples,
					res.ReportType, strings.Join(res.Levels, ","), res.Precision, res.Samples, res.Pass)
			} else {
				fmt.Fprintf(stdout, "OK   %s schema=%s tool=%s envelope=%t datasets=%d cases=%d records=%d failure_samples=%d\n",
					res.Path, res.SchemaVersion, res.Tool, res.HasEnvelope, res.Datasets, res.Cases, res.Records, res.FailureSamples)
			}
		} else {
			failed++
			fmt.Fprintf(stdout, "FAIL %s: %s\n", res.Path, res.Error)
		}
	}
	fmt.Fprintf(stderr, "reportcheck: validated %d report(s): passed=%d failed=%d legacy_without_envelope=%d artifact_validation_reports=%d require_envelope=%t\n",
		len(results), len(results)-failed, failed, legacy, artifactReports, requireEnvelope)
	if failed > 0 {
		if *archiveDir != "" {
			fmt.Fprintf(stderr, "reportcheck: archive skipped because %d report(s) failed validation\n", failed)
		}
		return 1
	}
	if *archiveDir != "" {
		if err := writeArchive(*archiveDir, results, rawByPath, requireEnvelope); err != nil {
			fmt.Fprintf(stderr, "reportcheck: archive: %v\n", err)
			return 1
		}
		fmt.Fprintf(stderr, "reportcheck: archived %d report(s) to %s (%s)\n", len(results), *archiveDir, reportArchiveManifestName)
	}
	return 0
}

func collectReportPaths(args []string) ([]string, error) {
	var paths []string
	for _, arg := range args {
		info, err := os.Stat(arg)
		if err != nil {
			return nil, fmt.Errorf("stat %s: %w", arg, err)
		}
		if !info.IsDir() {
			paths = append(paths, filepath.Clean(arg))
			continue
		}
		entries, err := os.ReadDir(arg)
		if err != nil {
			return nil, fmt.Errorf("read directory %s: %w", arg, err)
		}
		var found []string
		for _, entry := range entries {
			if entry.IsDir() || !strings.EqualFold(filepath.Ext(entry.Name()), ".json") {
				continue
			}
			found = append(found, filepath.Join(arg, entry.Name()))
		}
		sort.Strings(found)
		paths = append(paths, found...)
	}
	return paths, nil
}

func writeArchive(dir string, results []checkResult, rawByPath map[string][]byte, requireEnvelope bool) error {
	entries := make([]archiveEntry, 0, len(results))
	usedNames := map[string]bool{reportArchiveManifestName: true}
	byName := make(map[string]string, len(results))
	for _, res := range results {
		base := filepath.Base(res.Path)
		if usedNames[base] {
			if prev, ok := byName[base]; ok {
				return fmt.Errorf("archive filename collision: %s and %s both map to %s", prev, res.Path, base)
			}
			return fmt.Errorf("archive filename %q is reserved", base)
		}
		usedNames[base] = true
		byName[base] = res.Path
		raw := rawByPath[res.Path]
		sum := sha256.Sum256(raw)
		entries = append(entries, archiveEntry{
			Source:         filepath.ToSlash(res.Path),
			Archived:       base,
			SHA256:         hex.EncodeToString(sum[:]),
			Bytes:          int64(len(raw)),
			SchemaVersion:  res.SchemaVersion,
			Tool:           res.Tool,
			ReportType:     res.ReportType,
			HasEnvelope:    res.HasEnvelope,
			Levels:         res.Levels,
			Precision:      res.Precision,
			Samples:        res.Samples,
			Pass:           res.Pass,
			Datasets:       res.Datasets,
			Cases:          res.Cases,
			Records:        res.Records,
			FailureSamples: res.FailureSamples,
		})
	}
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return fmt.Errorf("mkdir %s: %w", dir, err)
	}
	for i, res := range results {
		dest := filepath.Join(dir, entries[i].Archived)
		if err := os.WriteFile(dest, rawByPath[res.Path], 0o644); err != nil {
			return fmt.Errorf("write %s: %w", dest, err)
		}
	}
	manifest := archiveManifest{
		SchemaVersion:   reportArchiveManifestSchema,
		Tool:            reportcheckTool,
		GeneratedAt:     time.Now().UTC().Format(time.RFC3339),
		RequireEnvelope: requireEnvelope,
		Notes: []string{
			reportCheckArchiveSuffixLogNote,
			"Only reports that passed ValidateReport are archived; any validation failure skips the archive.",
		},
		Reports: entries,
	}
	data, err := json.MarshalIndent(manifest, "", " ")
	if err != nil {
		return fmt.Errorf("marshal archive manifest: %w", err)
	}
	manifestPath := filepath.Join(dir, reportArchiveManifestName)
	if err := os.WriteFile(manifestPath, append(data, '\n'), 0o644); err != nil {
		return fmt.Errorf("write %s: %w", manifestPath, err)
	}
	return nil
}
