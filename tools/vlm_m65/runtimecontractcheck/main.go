// Command vlm65runtimecontractcheck validates the frozen phase65 pure-Go
// runtime contract gate report without ONNX Runtime, Python, GPU or model
// weights. It verifies every frozen input and report hash, recomputes all
// sections through the gate library and rejects any semantic drift.
package main

import (
	"flag"
	"fmt"
	"io"
	"os"
)

func main() {
	os.Exit(run(os.Args[1:], os.Stdout, os.Stderr))
}

func run(args []string, stdout, stderr io.Writer) int {
	fs := flag.NewFlagSet("vlm65runtimecontractcheck", flag.ContinueOnError)
	fs.SetOutput(stderr)
	repoRoot := fs.String("repo-root", ".", "repository root")
	if err := fs.Parse(args); err != nil {
		return 2
	}
	if fs.NArg() != 0 {
		fmt.Fprintln(stderr, "usage: vlm65runtimecontractcheck [-repo-root PATH]")
		return 2
	}
	stats, err := validateRepo(*repoRoot)
	if err != nil {
		fmt.Fprintf(stderr, "vlm65runtimecontractcheck: %v\n", err)
		return 1
	}
	fmt.Fprintf(stdout,
		"vlm65runtimecontractcheck: OK sections=%d checks=%d/%d config=%d manifest=%d matrix_entries=%d compat=%d execution=%d ep_sessions=%d ep_cases=%d graph=%d lifecycle=%d report_sha256=%s\n",
		stats.Sections, stats.PassedChecks, stats.TotalChecks, stats.ConfigCases,
		stats.ManifestCases, stats.MatrixEntries, stats.CompatCases, stats.ExecutionCases,
		stats.EPSessions, stats.EPCases, stats.GraphCases, stats.LifecycleCases, stats.ReportSHA256)
	return 0
}
